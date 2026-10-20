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
    needs_confirmation,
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


def test_input_asks_for_confirmation(policy):
    """Ввод и нажатия идут вслепую — их подтверждают."""
    assert needs_confirmation(policy, "input.type") is True
    assert needs_confirmation(policy, "input.click") is True
    assert needs_confirmation(policy, "input.key") is True
    # Переключение окна и запуск — видно сразу, их не спрашивают.
    assert needs_confirmation(policy, "apps.focus") is False
    assert needs_confirmation(policy, "apps.launch") is False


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
async def test_gateway_requires_confirmation_for_typing(db, policy):
    """Ввод без подтверждения не выполняется."""
    registry = register_all(Registry())
    gateway = ToolGateway(registry, policy, db)
    result = await gateway.execute("input.type", {"text": "привет"})
    assert result.ok is False
    assert result.needs_approval is True


@pytest.mark.asyncio
async def test_gateway_allows_focus_without_confirmation(db, policy, monkeypatch):
    """Переключение окна подтверждения не спрашивает."""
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
    assert result.needs_approval is False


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
