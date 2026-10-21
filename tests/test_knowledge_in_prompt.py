"""Она должна видеть свою базу знаний и список аккаунтов X.

Обе вещи прятались в описании инструмента — и не до неё доходили: она
спрашивала «где он лежит», а потом проверяла одно и то же второй раз.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from companion.config import load_config
from companion.db.db import connect, init_db
from companion.memory.knowledge import ensure_category, write_record


@pytest.fixture()
def db(tmp_path: Path):
    conn = connect(tmp_path / "n.db")
    init_db(conn)
    yield conn
    conn.close()


def _dialogue(conn):
    from companion.dialogue import Dialogue

    dialogue = Dialogue.__new__(Dialogue)
    dialogue.conn = conn
    dialogue.config = load_config()
    return dialogue


def test_her_notes_are_in_the_prompt(db):
    """Свои заметки она видит прямо в промпте."""
    category = ensure_category(db, "Игры / Elden Ring")
    write_record(
        db,
        title="Пепельное копьё",
        text="в руках огненное копьё",
        category_id=int(category["id"]),
    )
    dialogue = _dialogue(db)
    lines = dialogue._knowledge_lines()
    assert any("Пепельное копьё" in line for line in lines)
    assert any("Игры / Elden Ring" in line for line in lines)


def test_the_notes_reach_the_context_text(db):
    """Заметки попадают в текст контекста, а не только в список."""
    from companion.core.prompt_builder import ContextBundle

    bundle = ContextBundle(knowledge=["[Игры] #1 Копьё"])
    assert "Твои заметки" in bundle.as_text()
    assert "Копьё" in bundle.as_text()


def test_the_x_accounts_are_in_the_prompt(db):
    """Список аккаунтов X виден в промпте, а не только в описании инструмента."""
    dialogue = _dialogue(db)
    accounts = dialogue._x_accounts()
    assert accounts
    assert "," in accounts
