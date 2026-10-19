"""Очистка речи от служебного markdown и проверка памяти."""

from __future__ import annotations

import sqlite3

import pytest

from companion.db.db import connect, init_db
from companion.emotions.expression import clean_chat_text
from companion.memory import store
from companion.memory.retrieve import retrieve


@pytest.fixture()
def db(tmp_path):
    conn = connect(tmp_path / "x.db")
    init_db(conn)
    yield conn
    conn.close()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("```\nX O X\n```", ""),
        ("| a | b |\n|---|---|\n| 1 | 2 |", ""),
        ("# Заголовок\nтекст", "Заголовок\nтекст"),
        ("обычный ответ", "обычный ответ"),
    ],
)
def test_clean_chat_text(raw: str, expected: str):
    assert clean_chat_text(raw) == expected


def test_facts_fallback_when_nothing_found(db: sqlite3.Connection):
    """Если по запросу пусто, она всё равно знает базовый профиль."""
    store.add_fact(db, "он любит крестики-нолики", subject="user", importance=0.8)
    found = retrieve(db, "что ты знаешь про меня", limit=5)
    assert any("крестики" in fragment.text for fragment in found)


def test_pinned_facts_win(db: sqlite3.Connection):
    store.add_fact(db, "обычный факт", importance=0.3)
    store.add_fact(db, "его зовут Саша", importance=0.4, pinned=True)
    found = retrieve(db, "совершенно другой запрос", limit=3)
    assert found[0].kind == "fact"
