"""Разговор не рвётся на каналы, пустой инструмент не молчит."""

from __future__ import annotations

from pathlib import Path

import pytest

from companion.config import load_config
from companion.db.db import connect, init_db
from companion.memory.store import recent_messages_anywhere

REPO_ROOT = load_config().root


@pytest.fixture()
def db(tmp_path):
    conn = connect(tmp_path / "n.db")
    init_db(conn)
    yield conn
    conn.close()


def _message(conn, role: str, channel: str, chat_id: str, text: str, ts: str) -> None:
    conn.execute(
        "INSERT INTO messages(ts, role, channel, chat_id, text) VALUES (?, ?, ?, ?, ?)",
        (ts, role, channel, chat_id, text),
    )
    conn.commit()


def _message_now(conn, role: str, channel: str, chat_id: str, text: str) -> None:
    """Сообщение только что — чтобы тест не зависел от часов."""
    conn.execute(
        "INSERT INTO messages(ts, role, channel, chat_id, text) "
        "VALUES (datetime('now', '-2 minutes'), ?, ?, ?, ?)",
        (role, channel, chat_id, text),
    )
    conn.commit()


def test_the_later_channels_are_visible(tmp_path: Path):
    """Что было сказано в других беседах — тоже видно: разговор один."""
    from companion.dialogue import Dialogue

    conn = connect(tmp_path / "n.db")
    init_db(conn)
    _message(conn, "user", "discord", "42", "в личке", "2026-10-21 05:00:00")
    _message(conn, "her", "web", "local", "в панели", "2026-10-21 05:01:00")

    dialogue = Dialogue.__new__(Dialogue)
    dialogue.conn = conn
    lines = dialogue._elsewhere_lines("discord", "42")
    assert "в панели" in lines
    assert "в личке" not in lines
    conn.close()


def test_a_silence_in_the_channel_is_named(tmp_path: Path):
    """Пауза в канале — это новое сообщение, а не продолжение старого."""
    from companion.dialogue import Dialogue

    conn = connect(tmp_path / "n.db")
    init_db(conn)
    _message(conn, "user", "discord", "42", "давно", "2026-10-19 20:00:00")
    _message(conn, "her", "discord", "42", "ответ", "2026-10-19 20:01:00")

    dialogue = Dialogue.__new__(Dialogue)
    dialogue.conn = conn
    gap = dialogue._channel_gap("discord", "42", hours=1.0)
    assert "не писал" in gap
    assert "новое сообщение" in gap
    conn.close()


def test_a_fresh_channel_has_no_gap(tmp_path: Path):
    """Если он писал недавно — паузы нет и лишней строки быть не должно."""
    from companion.dialogue import Dialogue

    conn = connect(tmp_path / "n.db")
    init_db(conn)
    _message_now(conn, "user", "discord", "42", "только что")
    dialogue = Dialogue.__new__(Dialogue)
    dialogue.conn = conn
    assert dialogue._channel_gap("discord", "42", hours=1.0) == ""
    conn.close()


async def test_an_empty_read_says_so():
    """Пустой результат чтения — это «не вышло прочитать», а не «прочитала»."""
    from companion.tools.builtin import register_all
    from companion.tools.registry import Registry

    class Tabs:
        available = True

        async def read(self, tab=0, selector="", limit=10, **kwargs):
            return {"ok": True, "title": "Discord", "cards": [], "text": ""}

    registry = Registry()
    register_all(registry)
    result = await registry.get("browser.read").handler(
        tab=1, selector="message", ctx={"tabs": Tabs()}
    )
    assert result["ok"] is False
    assert "не вышло" in result["reason"]
    # И подсказка, какой селектор сработал бы.
    assert "data-list-item-id" in result["hint"]


async def test_a_page_without_cards_still_reads():
    """Карточек нет, но текст есть — это прочитанная страница, а не пустота.

    Раньше ключи не совпадали (cards против items), и чтение не работало
    вовсе: страницу она «прочитать не смогла» и сдавалась.
    """
    from companion.tools.builtin import register_all
    from companion.tools.registry import Registry

    class Tabs:
        available = True

        async def read(self, tab=0, selector="", limit=10, **kwargs):
            return {"ok": True, "title": "Статья", "cards": [], "text": "текст статьи"}

    registry = Registry()
    register_all(registry)
    result = await registry.get("browser.read").handler(tab=1, ctx={"tabs": Tabs()})
    assert result["ok"] is True
    assert "текст статьи" in result["text"]
    # Подсказка по селектору остаётся: карточек не нашлось.
    assert "data-list-item-id" in result["hint"]


def test_the_rumination_topic_lets_go():
    """Тема, которой три часа, больше не «не отпускает»."""
    cfg = load_config(REPO_ROOT)
    assert cfg.emotions.rumination_ttl_minutes <= 180


def test_the_recent_messages_cover_all_channels(tmp_path: Path):
    """История «из всех мест» — общая, а не по одному каналу."""
    conn = connect(tmp_path / "n.db")
    init_db(conn)
    _message(conn, "user", "discord", "42", "раз", "2026-10-21 05:00:00")
    _message(conn, "her", "web", "local", "два", "2026-10-21 05:01:00")
    rows = recent_messages_anywhere(conn, limit=10)
    assert len(rows) == 2
    conn.close()
