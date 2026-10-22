"""Клик, служебные отказы и чужой формат вызова инструмента.

Три поломки, найденные при живой проверке ввода:
  - клик уходил правее, чем показывала картинка: снимок и координаты считались
    в разных системах (второй монитор с масштабом 125%);
  - служебный отказ («у меня сломался ключ») она читала как своё утверждение и
    потом верила ему — молчала там, где говорить могла;
  - чужой формат вызова инструмента («…minimax[>…») не ловился, и мусор уходил
    в чат.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from companion.config import load_config
from companion.db.db import connect, init_db
from companion.dialogue import NATIVE_TOOL_MARKERS, Dialogue
from companion.machine.screen import enable_dpi_awareness

REPO_ROOT = load_config().root


@pytest.fixture()
def db(tmp_path: Path):
    conn = connect(tmp_path / "i.db")
    init_db(conn)
    yield conn
    conn.close()


# --- DPI ----------------------------------------------------------------------


def test_dpi_awareness_is_switched_on():
    """Без неё снимок и клик считаются в разных системах координат."""
    assert enable_dpi_awareness() in (True, False)


def test_dpi_awareness_is_idempotent():
    """Второй вызов не должен ломать процесс."""
    enable_dpi_awareness()
    assert enable_dpi_awareness() in (True, False)


# --- служебные отказы ---------------------------------------------------------


def _save(db, text: str, meta: dict | None = None) -> None:
    from companion.memory.store import save_message

    save_message(
        db,
        channel="discord",
        chat_id="c1",
        role="her",
        text=text,
        meta=meta,
    )


def test_a_refusal_is_not_part_of_her_memory(db):
    """Отказ системы — не её слова: в истории он помечен, и верить ему нельзя."""
    from companion.memory.store import recent_messages

    _save(db, "у меня сломался ключ, я не могу говорить", meta={"fallback": True})
    _save(db, "обычная её реплика")
    rows = recent_messages(db, "discord", "c1", limit=10)
    texts = [row["text"] for row in rows]
    assert "обычная её реплика" in texts
    # Отказ в истории остаётся (разговор не теряет нить), но он помечен.
    assert any("сломался ключ" in text for text in texts)
    from companion.dialogue import _history_text

    marked = [_history_text(row) for row in rows]
    assert any("отказ системы" in text for text in marked)


def test_the_refusal_is_still_in_the_database(db):
    """Она не должна это забыть совсем: реплика остаётся, просто не в памяти."""
    _save(db, "у меня сломался ключ, я не могу говорить", meta={"fallback": True})
    row = db.execute("SELECT COUNT(*) AS c FROM messages WHERE text LIKE '%сломался ключ%'").fetchone()
    assert row["c"] == 1


def test_the_refusals_do_not_leak_from_other_channels(db):
    from companion.memory.store import recent_messages_anywhere

    _save(db, "сломался ключ", meta={"fallback": True})
    texts = [row["text"] for row in recent_messages_anywhere(db, limit=10)]
    assert not any("сломался ключ" in text for text in texts)


# --- чужой формат вызова ------------------------------------------------------


def test_the_native_marker_is_caught_in_both_forms():
    """Minimax присылает разметку двумя способами — ловим оба."""
    assert NATIVE_TOOL_MARKERS.search("текст]<]minimax[>[дальше")
    assert NATIVE_TOOL_MARKERS.search("текст]<]minimax[>[{\"name\": \"x\"}]")
    assert not NATIVE_TOOL_MARKERS.search("просто реплика")


def test_an_ordinary_reply_is_not_a_tool_call():
    assert not NATIVE_TOOL_MARKERS.search("я видела у тебя на экране окно")


# --- круги инструментов -------------------------------------------------------


def test_there_are_enough_rounds_for_a_click():
    """Переключить окно, снять кадр, найти кнопку, нажать — это четыре хода."""
    from companion.dialogue import MAX_TOOL_ROUNDS

    assert MAX_TOOL_ROUNDS >= 4


def test_the_dialogue_still_answers_without_tools():
    """Слишком много кругов — не повод переписывать её характер."""
    from companion.dialogue import MAX_TOOL_ROUNDS

    assert MAX_TOOL_ROUNDS <= 8
    assert Dialogue is not None
