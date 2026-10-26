"""Она чистит базу сама — значит, у неё must be чем."""

from __future__ import annotations

from pathlib import Path

import pytest

from companion.config import load_config
from companion.db.db import connect, init_db
from companion.tools.builtin import register_all
from companion.tools.registry import Registry

REPO_ROOT = load_config().root


@pytest.fixture()
def db(tmp_path: Path):
    conn = connect(tmp_path / "d.db")
    init_db(conn)
    yield conn
    conn.close()


def _tool(name: str):
    registry = register_all(Registry())
    return registry.get(name)


def test_the_delete_branch_needs_no_title():
    """Снос мусора не должен требовать пересказа записи."""
    tool = _tool("knowledge.remember")
    assert tool is not None
    assert "required" not in tool.schema or "title" not in tool.schema.get("required", [])


async def test_she_can_delete_a_record(db):
    """record_id + updated=0 — и запись исчезает."""
    from companion.memory.knowledge import write_record

    write_record(db, title="about:blank", text="Окно браузера с пустой страницей", source="слежение")
    registry = register_all(Registry())
    tool = registry.get("knowledge.remember")
    assert tool is not None
    result = await tool.handler(record_id=1, updated=0, conn=db, ctx={})
    assert result.get("ok") is True
    assert result.get("deleted") == 1
    rows = db.execute("SELECT COUNT(*) AS c FROM knowledge").fetchone()
    assert rows["c"] == 0


async def test_an_empty_write_is_still_refused(db):
    """Пустая запись — не знание, даже если заголовок не обязателен."""
    registry = register_all(Registry())
    tool = registry.get("knowledge.remember")
    assert tool is not None
    result = await tool.handler(conn=db, ctx={})
    assert result.get("ok") is False
    assert "пусто" in str(result.get("reason"))


def test_the_organize_tool_is_registered():
    """Разбор базы — тоже её инструмент."""
    assert _tool("knowledge.organize") is not None


def test_the_panel_button_deletes_through_the_same_door(db):
    """Кнопка в панели убирает знание насовсем, а не прячет его.

    Факты можно «перекрыть» — они остаются в базе как след. Знание так нельзя:
    если заметки нет, она не всплывёт ни в размышлениях, ни в ответе.
    """
    from companion.memory.knowledge import delete_record, write_record

    result = write_record(
        db, title="проверка кнопки", text="лишняя заметка", source="своё"
    )
    assert result["ok"] is True
    assert delete_record(db, int(result["id"])) is True
    assert db.execute("SELECT COUNT(*) AS c FROM knowledge").fetchone()["c"] == 0
    # Второй раз удалять нечего — панель должна честно сказать «нет такой записи».
    assert delete_record(db, int(result["id"])) is False
