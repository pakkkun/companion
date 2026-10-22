"""Уборка базы: она чистит сама — и должна уметь отличать мусор от знания.

Проверяем две вещи:
  - в разборе виден источник записи (слежение или её собственная) — иначе
    мусор из дампов экрана неотличим от её заметок;
  - рубрика говорит ей, что «какое окно было открыто» — это след, а не знание.
"""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest

from companion.config import load_config
from companion.db.db import connect, init_db
from companion.memory.knowledge import digest, organize

REPO_ROOT = load_config().root


@pytest.fixture()
def db(tmp_path: Path):
    conn = connect(tmp_path / "k.db")
    init_db(conn)
    yield conn
    conn.close()


def _add(db, title: str, text: str, source: str = "") -> None:
    from companion.memory.knowledge import write_record

    write_record(db, title=title, text=text, source=source)


def test_the_digest_shows_the_source(db):
    """Слежение и её собственные записи — разные вещи, и это видно."""
    _add(db, "about:blank - Google Chrome", "Окно браузера с пустой страницей", "слежение")
    _add(db, "Радан, фаза 2", "Бой с Раданом, огромный зверь", "")
    text = digest(db)
    assert "слежение" in text
    assert "своё" in text
    assert "about:blank" in text
    assert "Радан" in text


def test_the_rubric_tells_her_what_is_junk():
    """Рубрика уборки — то, чем она решает, что мусор."""
    source = inspect.getsource(organize)
    assert "какое окно или вкладка были открыты" in source
    assert "след," in source


def test_the_rubric_keeps_what_was_in_the_window():
    """Убирать следы — но не то, что в окне было написано."""
    source = inspect.getsource(organize)
    assert "что в окне было написано" in source


def test_the_base_can_be_emptied_by_her(db):
    """Уборка — её действие: база может остаться пустой, и это её выбор."""
    from companion.memory.knowledge import list_records

    _add(db, "запись", "текст")
    assert list_records(db, limit=10)
    from companion.memory.knowledge import delete_record

    row = list_records(db, limit=1)[0]
    assert delete_record(db, int(row["id"]))
    assert not list_records(db, limit=10)
