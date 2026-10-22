"""Её страница: рабочая вкладка браузера не должна выглядеть сломанной."""

from __future__ import annotations

from pathlib import Path

import pytest

from companion.db.db import connect, init_db
from companion.web.server import _her_activity, _her_knowledge, _her_projects


@pytest.fixture()
def db(tmp_path: Path):
    conn = connect(tmp_path / "n.db")
    init_db(conn)
    yield conn
    conn.close()


def test_the_page_shows_what_she_did(db):
    """Вкладка не пустая: видно, чем она занималась."""
    db.execute(
        "INSERT INTO activities(ts, kind, target, result, note) "
        "VALUES (datetime('now'), 'self', 'notes.write', 'записала, что читала', '')"
    )
    html = _her_activity(db)
    assert "читала" in html
    assert "<li>" in html


def test_the_page_shows_her_projects(db):
    from companion.autonomy.projects import create_project

    create_project(db, "разбор его игр", "смотреть и записывать")
    html = _her_projects(db)
    assert "разбор его игр" in html


def test_the_page_shows_knowledge(db):
    db.execute(
        "INSERT INTO knowledge(title, text, source, confidence, ts) "
        "VALUES ('Darkest Dungeon II', 'про босса', 'screen', 0.6, datetime('now'))"
    )
    html = _her_knowledge(db)
    assert "Darkest Dungeon II" in html


def test_an_empty_base_says_so(db):
    """Пустота — это тоже состояние: страница не должна врать."""
    assert "Пока ничего" in _her_activity(db)
    assert "Проектов пока нет" in _her_projects(db)
    assert "Записей пока нет" in _her_knowledge(db)


def test_html_in_the_base_is_escaped(db):
    """Запись из базы — это данные, а не разметка."""
    db.execute(
        "INSERT INTO knowledge(title, text, source, confidence, ts) "
        "VALUES ('<script>alert(1)</script>', 'текст', 'screen', 0.6, datetime('now'))"
    )
    html = _her_knowledge(db)
    assert "<script>" not in html
    assert "&lt;script&gt;" in html
