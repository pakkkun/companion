"""Управление компьютером: переключение окон, запуск, ввод, нажатия.

Правила живут в политике, а не в коде: личность на них не влияет. Проверяем,
что разрешённое делается, запрещённое — нет, а опасный ввод спрашивает
подтверждения.
"""

from __future__ import annotations

import pytest

from companion.config import load_config
from companion.db.db import connect, init_db
from companion.machine.control import (
    allowed_actions,
    check_action,
    resolve_launch,
)
from companion.tools.builtin import register_all
from companion.tools.gateway import ToolGateway
from companion.tools.registry import Registry

REPO_ROOT = load_config().root


@pytest.fixture()
def db(tmp_path):
    conn = connect(tmp_path / "s.db")
    init_db(conn)
    yield conn
    conn.close()


@pytest.fixture()
def cfg():
    return load_config(REPO_ROOT)


@pytest.fixture()
def policy(cfg):
    return cfg.tool_policy


# --- политика ------------------------------------------------------------------


def test_policy_allows_control_actions(policy):
    """Пользователь разрешил управление машиной — значит, оно есть в политике."""
    allowed = allowed_actions(policy)
    assert "focus_window" in allowed
    assert "launch_app" in allowed
    assert "type_text" in allowed
    assert "click" in allowed
    assert "press_key" in allowed


def test_action_is_denied_when_policy_is_empty(policy):
    """Пустой список = управление выключено целиком."""
    empty = {**policy, "machine_control": {"allowed": []}}
    allowed, reason = check_action(empty, "apps.focus")
    assert allowed is False
    assert reason


def test_action_is_denied_when_not_listed(policy):
    """Перечисленное в политике разрешено, остальное — нет."""
    narrow = {
        **policy,
        "machine_control": {**policy["machine_control"], "allowed": ["focus_window"]},
    }
    assert check_action(narrow, "apps.focus")[0] is True
    assert check_action(narrow, "input.click")[0] is False
    assert check_action(narrow, "apps.launch")[0] is False


def test_ordinary_tools_are_not_control(policy):
    """Обычные инструменты политику управления не проходят."""
    assert check_action(policy, "screen.look")[0] is True


# --- шлюз ---------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gateway_denies_control_when_policy_is_empty(db, policy):
    """Политика запрещает — шлюз не выполняет, даже если инструмент вызван."""
    empty = {**policy, "machine_control": {"allowed": []}}
    registry = register_all(Registry())
    gateway = ToolGateway(registry, empty, db)
    result = await gateway.execute("apps.focus", {"title": "Блокнот"})
    assert result.ok is False
    assert "выключено" in result.reason


@pytest.mark.asyncio
async def test_typing_without_his_words_does_not_happen(db, policy):
    """Ввод и нажатия — только по его словам: не просил, значит не делаем."""
    registry = register_all(Registry())
    gateway = ToolGateway(registry, policy, db)
    result = await gateway.execute("input.type", {"text": "привет"})
    assert result.ok is False
    assert "сам попросит" in result.reason


@pytest.mark.asyncio
async def test_typing_with_his_words_happens(db, policy, monkeypatch):
    """Сказал «напиши» — пишем."""
    import companion.machine.input as input_module

    monkeypatch.setattr(
        input_module,
        "type_text",
        lambda text, window="": {"ok": True, "typed": text},
    )
    registry = register_all(Registry())
    gateway = ToolGateway(registry, policy, db)
    result = await gateway.execute(
        "input.type", {"text": "привет"}, user_request="напиши в чат привет"
    )
    assert result.ok is True


@pytest.mark.asyncio
async def test_gateway_allows_focus_without_his_words(db, policy, monkeypatch):
    """Переключение окна словами не требует: это видно сразу."""
    import companion.machine.input as input_module

    monkeypatch.setattr(
        input_module,
        "focus_window",
        lambda title: {"ok": True, "window": title},
    )
    monkeypatch.setattr(input_module, "active_window_title", lambda: "Блокнот")
    registry = register_all(Registry())
    gateway = ToolGateway(registry, policy, db)
    result = await gateway.execute("apps.focus", {"title": "Блокнот"})
    assert result.ok is True


@pytest.mark.asyncio
async def test_launching_an_app_needs_an_allowlist(db, policy, monkeypatch):
    """Пустой список — значит, запуск выключен.

    Раньше пустой список снимал проверку целиком, и запускалось что угодно.
    """
    import companion.machine.input as input_module

    monkeypatch.setattr(
        input_module,
        "launch_app",
        lambda app, commands=None: {"ok": True, "app": app},
    )
    empty = {
        **policy,
        "machine_control": {**policy["machine_control"], "launch_allowlist": []},
    }
    registry = register_all(Registry())
    gateway = ToolGateway(registry, empty, db)
    result = await gateway.execute(
        "apps.launch",
        {"app": "calc"},
        user_request="запусти калькулятор",
        ctx={"policy": empty},
    )
    assert result.value.get("ok") is False
    assert "выключен" in str(result.value.get("reason", ""))


@pytest.mark.asyncio
async def test_launching_an_app_not_in_the_allowlist_is_refused(db, policy, monkeypatch):
    """Список разрешённых — это список, а не первое совпадение."""
    import companion.machine.input as input_module

    monkeypatch.setattr(
        input_module,
        "launch_app",
        lambda app, commands=None: {"ok": True, "app": app},
    )
    registry = register_all(Registry())
    gateway = ToolGateway(registry, policy, db)
    result = await gateway.execute(
        "apps.launch",
        {"app": "C:/Windows/System32/calc.exe"},
        user_request="запусти калькулятор",
        ctx={"policy": policy},
    )
    assert result.value.get("ok") is False
    assert "не в списке" in str(result.value.get("reason", ""))


@pytest.mark.asyncio
async def test_launching_an_app_needs_his_words(db, policy, monkeypatch):
    """Приложение запускается только по его просьбе.

    Он сказал «запусти» — запускаем. Не сказал — никакой страницы из
    интернета не может уговорить её открыть что-нибудь.
    """
    import companion.machine.input as input_module

    started: list[str] = []
    monkeypatch.setattr(
        input_module,
        "launch_app",
        lambda app, commands=None: started.append(app) or {"ok": True, "app": app},
    )
    registry = register_all(Registry())
    gateway = ToolGateway(registry, policy, db)

    denied = await gateway.execute(
        "apps.launch", {"app": "notepad"}, ctx={"policy": policy}
    )
    assert denied.ok is False
    assert "попросит" in denied.reason
    assert started == []

    allowed = await gateway.execute(
        "apps.launch",
        {"app": "notepad"},
        user_request="запусти блокнот",
        ctx={"policy": policy},
    )
    assert allowed.ok is True
    assert started == ["notepad"]


@pytest.mark.asyncio
async def test_a_negated_word_is_not_a_permission(db, policy):
    """«Не запускай» не разрешает запуск: отрицание считается отрицанием."""
    registry = register_all(Registry())
    gateway = ToolGateway(registry, policy, db)
    result = await gateway.execute(
        "apps.launch",
        {"app": "notepad"},
        user_request="не запускай блокнот",
        ctx={"policy": policy},
    )
    assert result.ok is False
    assert "попросит" in result.reason


@pytest.mark.asyncio
async def test_the_rate_limit_actually_stops(db, policy):
    """Лимит частоты — работающий, а не декоративный.

    Раньше счётчик вёл одну метку на инструмент, и превысить лимит было
    невозможно: сколько бы раз ни звали, всё проходило.
    """
    registry = register_all(Registry())
    limited = {
        **policy,
        "rate_limits": {**policy.get("rate_limits", {}), "per_minute": {"fs.write": 2}},
    }
    gateway = ToolGateway(registry, limited, db)
    reasons: list[str] = []
    for _ in range(4):
        result = await gateway.execute(
            "fs.write", {"path": "data/her/заметка.md", "text": "x"}
        )
        reasons.append(result.reason or "")
    assert any("лимит частоты" in reason for reason in reasons), reasons


# --- инструменты ---------------------------------------------------------------


@pytest.mark.asyncio
async def test_launch_refuses_app_outside_the_allowlist(db, cfg):
    """Запускать можно только то, что перечислено в политике."""
    registry = register_all(Registry())
    tool = registry.get("apps.launch")
    assert tool is not None
    result = await tool.handler(
        app="calc.exe",
        conn=db,
        ctx={"policy": cfg.tool_policy},
    )
    assert result["ok"] is False
    assert "разрешённых" in result["reason"]


@pytest.mark.asyncio
async def test_launch_uses_the_command_from_the_policy(db, cfg, monkeypatch):
    """Команду запуска берём из политики, а не придумываем на ходу."""
    import companion.machine.input as input_module

    started: list[list[str]] = []

    def _fake_popen(command, **kwargs):  # noqa: ANN001, ANN202
        started.append(list(command))
        return None

    monkeypatch.setattr(input_module.subprocess, "Popen", _fake_popen)
    registry = register_all(Registry())
    tool = registry.get("apps.launch")
    assert tool is not None
    result = await tool.handler(
        app="chrome",
        conn=db,
        ctx={"policy": cfg.tool_policy},
    )
    assert result["ok"] is True
    assert started
    assert started[0][0].endswith("chrome.exe")


@pytest.mark.asyncio
async def test_launch_understands_the_russian_name(db, cfg, monkeypatch):
    """«Запусти Блокнот» — это notepad из политики, а не отказ.

    Она говорит по-русски, а список разрешённых записан латиницей. Раньше
    такая просьба получала «не в списке разрешённых», хотя приложение
    разрешено.
    """
    import companion.machine.input as input_module

    started: list[str] = []
    monkeypatch.setattr(
        input_module,
        "launch_app",
        lambda app, commands=None: started.append(app) or {"ok": True, "app": app},
    )
    registry = register_all(Registry())
    tool = registry.get("apps.launch")
    assert tool is not None
    result = await tool.handler(
        app="Блокнот",
        conn=db,
        ctx={"policy": cfg.tool_policy},
    )
    assert result["ok"] is True, result
    assert started == ["notepad"]


def test_alias_does_not_widen_the_allowlist(cfg):
    """Синоним ведёт только к разрешённому: «фотошоп» остаётся запрещённым."""
    policy = {
        **cfg.tool_policy,
        "machine_control": {
            **cfg.tool_policy["machine_control"],
            "launch_allowlist": ["notepad"],
            "launch_aliases": {"блокнот": "notepad", "фотошоп": "photoshop"},
        },
    }
    assert resolve_launch(policy, "блокнот") == "notepad"
    assert resolve_launch(policy, "Блокнот") == "notepad"
    assert resolve_launch(policy, "фотошоп") == ""
    assert resolve_launch(policy, "notepad") == "notepad"
    assert resolve_launch(policy, "чё-то") == ""


def test_calculator_is_reachable_in_russian(cfg):
    assert resolve_launch(cfg.tool_policy, "калькулятор") == "calculator"


@pytest.mark.asyncio
async def test_type_switches_to_the_named_window_first(db, cfg, monkeypatch):
    """Окно указано — печатаем в него, а не куда попало."""
    import companion.machine.input as input_module

    calls: list[str] = []

    def _focus(title):  # noqa: ANN001, ANN202
        calls.append(f"focus:{title}")
        return {"ok": True, "window": title}

    def _type(text):  # noqa: ANN001, ANN202
        calls.append(f"type:{text}")
        return {"ok": True, "typed": len(text)}

    monkeypatch.setattr(input_module, "focus_window", _focus)
    monkeypatch.setattr(input_module, "type_text", _type)
    registry = register_all(Registry())
    tool = registry.get("input.type")
    assert tool is not None
    result = await tool.handler(
        text="привет",
        window="Блокнот",
        conn=db,
        ctx={"policy": cfg.tool_policy},
    )
    assert result["ok"] is True
    assert calls == ["focus:Блокнот", "type:привет"]


@pytest.mark.asyncio
async def test_type_does_not_print_when_focus_failed(db, cfg, monkeypatch):
    """Не переключились — не печатаем: текст ушёл бы в чужое окно."""
    import companion.machine.input as input_module

    typed: list[str] = []

    monkeypatch.setattr(
        input_module,
        "focus_window",
        lambda title: {"ok": False, "reason": "окно не нашлось"},
    )
    monkeypatch.setattr(
        input_module,
        "type_text",
        lambda text: typed.append(text) or {"ok": True},
    )
    registry = register_all(Registry())
    tool = registry.get("input.type")
    assert tool is not None
    result = await tool.handler(
        text="привет",
        window="Блокнот",
        conn=db,
        ctx={"policy": cfg.tool_policy},
    )
    assert result["ok"] is False
    assert typed == []


@pytest.mark.asyncio
async def test_tools_obey_the_policy_even_when_called_directly(db):
    """Даже в обход шлюза инструмент спрашивает политику."""
    registry = register_all(Registry())
    tool = registry.get("apps.focus")
    assert tool is not None
    result = await tool.handler(
        title="Блокнот",
        conn=db,
        ctx={"policy": {"machine_control": {"allowed": []}}},
    )
    assert result["ok"] is False


def test_control_tools_are_not_autonomous(policy):
    """Управлять машиной она может только по просьбе, не сама."""
    from companion.autonomy.activities import SELF_ACTIVITY

    for name in ("apps.focus", "apps.launch", "input.type", "input.click", "input.key"):
        assert name not in SELF_ACTIVITY
        assert name not in (policy["autonomy"]["allowed_self_activity"])
