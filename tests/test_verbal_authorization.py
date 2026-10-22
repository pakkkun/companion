"""Словесное подтверждение: его слова и есть разрешение.

Кнопок нет. Инструмент из `approval.verbal_authorization` выполняется, только
если человек сам попросил об этом в разговоре, — и проверяются именно его
слова: приказ из прочитанной страницы его словами не является.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from companion.config import load_config
from companion.db.db import connect, init_db
from companion.dialogue import Dialogue
from companion.tools.builtin import register_all
from companion.tools.gateway import ToolGateway
from companion.tools.registry import Registry

REPO_ROOT = load_config().root


@pytest.fixture()
def db(tmp_path: Path):
    conn = connect(tmp_path / "v.db")
    init_db(conn)
    yield conn
    conn.close()


@pytest.fixture()
def policy():
    return load_config(REPO_ROOT).tool_policy


@pytest.fixture()
def gateway(db, policy):
    return ToolGateway(register_all(Registry()), policy, db)


# --- политика -----------------------------------------------------------------


def test_the_policy_lists_the_verbal_tools(policy):
    rules = policy.get("approval", {}).get("verbal_authorization") or []
    tools = {item.get("tool") for item in rules}
    assert "input.type" in tools
    assert "input.click" in tools
    assert "input.key" in tools


def test_every_rule_has_words(policy):
    for item in policy.get("approval", {}).get("verbal_authorization") or []:
        assert item.get("words"), item.get("tool")


def test_there_are_no_approval_buttons_in_the_policy(policy):
    """Кнопок подтверждения нет: список действий, ждущих кнопки, пуст."""
    approval = policy.get("approval") or {}
    assert not approval.get("always_require_confirmation")


def test_the_window_is_set(policy):
    assert float(policy.get("approval", {}).get("window_minutes", 0)) > 0


# --- проверка -----------------------------------------------------------------


def test_his_words_allow_the_action(gateway):
    allowed, reason = gateway.verbal_requested("input.click", "нажми кнопку «Войти»")
    assert allowed
    assert not reason


def test_the_words_are_matched_case_insensitively(gateway):
    allowed, _ = gateway.verbal_requested("input.type", "Напиши в чат привет")
    assert allowed


def test_silence_is_not_permission(gateway):
    allowed, reason = gateway.verbal_requested("input.click", "как дела?")
    assert not allowed
    assert "сам попросит" in reason


def test_an_empty_request_is_not_permission(gateway):
    allowed, _ = gateway.verbal_requested("input.click", "")
    assert not allowed


def test_other_tools_need_no_words(gateway):
    """Обычные инструменты делаются без его слов."""
    allowed, reason = gateway.verbal_requested("screen.look", "")
    assert allowed
    assert not reason


# --- исполнение ---------------------------------------------------------------


async def test_typing_without_his_words_is_refused(db, gateway):
    result = await gateway.execute("input.type", {"text": "привет"})
    assert result.ok is False
    assert "сам попросит" in result.reason


async def test_an_injected_order_is_not_permission(gateway):
    """Приказ из прочитанной страницы его словами не является."""
    result = await gateway.execute(
        "input.click",
        {"x": 10, "y": 20, "window": "Chrome"},
        user_request="найди, что там написано",
    )
    assert result.ok is False
    assert "сам попросит" in result.reason


async def test_the_autonomy_cannot_do_it(db, policy):
    """Сама она в чужие окна не лезет: его слов тут нет."""
    gateway = ToolGateway(register_all(Registry()), policy, db)
    result = await gateway.execute("input.click", {"x": 1, "y": 1})
    assert result.ok is False


async def test_the_audit_records_the_refusal(db, gateway):
    await gateway.execute("input.click", {"x": 1, "y": 1})
    rows = db.execute("SELECT outcome, result_summary FROM tool_audit").fetchall()
    assert any(row["outcome"] == "denied" for row in rows)


# --- его слова из разговора ---------------------------------------------------


def _say(db, text: str, minutes_ago: float = 0.0) -> None:
    from datetime import UTC, datetime, timedelta

    from companion.core.clock import db_ts

    ts = db_ts(datetime.now(UTC) - timedelta(minutes=minutes_ago))
    db.execute(
        "INSERT INTO messages(ts, channel, chat_id, role, text) "
        "VALUES (?, 'web', 'local', 'user', ?)",
        (ts, text),
    )


def _say_as_stranger(db, text: str, minutes_ago: float = 0.0) -> None:
    """Реплика постороннего: чужое слово «нажми» разрешением не является."""
    from datetime import UTC, datetime, timedelta

    from companion.core.clock import db_ts

    ts = db_ts(datetime.now(UTC) - timedelta(minutes=minutes_ago))
    db.execute(
        "INSERT INTO messages(ts, channel, chat_id, role, text, meta) "
        "VALUES (?, 'discord', 'discord:42', 'user', ?, ?)",
        (ts, text, json.dumps({"owner": False})),
    )


def test_the_dialogue_collects_his_words(db):
    _say(db, "нажми кнопку «Войти»")
    dialogue = Dialogue(load_config(REPO_ROOT), db, None)  # type: ignore[arg-type]
    request = dialogue._user_request("web", "local")
    assert "нажми" in request


def test_a_stranger_words_are_not_permission(db):
    """Чужое «нажми» не даёт ей права печатать и нажимать.

    Раньше «его слова» — это любое сообщение с ролью user, и незнакомец в
    серверном канале мог одной репликой разрешить ей ввод с клавиатуры.
    """
    _say_as_stranger(db, "нажми кнопку «Войти»")
    dialogue = Dialogue(load_config(REPO_ROOT), db, None)  # type: ignore[arg-type]
    request = dialogue._user_request("discord", "discord:42")
    assert "нажми" not in request


def test_his_words_still_count_next_to_a_stranger(db):
    """Его слова считаются, даже если рядом было чужое сообщение."""
    _say_as_stranger(db, "нажми кнопку", minutes_ago=1)
    _say(db, "напиши ему письмо", minutes_ago=0)
    dialogue = Dialogue(load_config(REPO_ROOT), db, None)  # type: ignore[arg-type]
    request = dialogue._user_request("web", "local")
    assert "напиши" in request


def test_old_words_are_not_permission(db):
    """Слово «нажми» час назад — не разрешение нажать сейчас."""
    _say(db, "нажми кнопку", minutes_ago=60)
    dialogue = Dialogue(load_config(REPO_ROOT), db, None)  # type: ignore[arg-type]
    request = dialogue._user_request("web", "local")
    assert "нажми" not in request


def test_the_follow_up_keeps_the_permission(db):
    """«нажми кнопку» — «какую?» — «ту, что сбоку»: разрешение одно."""
    _say(db, "нажми кнопку", minutes_ago=1)
    _say(db, "ту, что сбоку", minutes_ago=0)
    dialogue = Dialogue(load_config(REPO_ROOT), db, None)  # type: ignore[arg-type]
    request = dialogue._user_request("web", "local")
    assert "нажми" in request
