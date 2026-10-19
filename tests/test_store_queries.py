"""Проверки хранилища памяти: SQL-запросы должны собираться корректно."""

from __future__ import annotations

import sqlite3

import pytest

from companion.db.db import connect, init_db
from companion.memory import store


@pytest.fixture()
def db(tmp_path):
    conn = connect(tmp_path / "s.db")
    init_db(conn)
    yield conn
    conn.close()


def test_list_facts_without_subject(db: sqlite3.Connection):
    store.add_fact(db, "факт про работу", subject="user")
    store.add_fact(db, "факт про отношения", subject="relationship")
    assert len(store.list_facts(db)) == 2


def test_list_facts_with_subject_filter(db: sqlite3.Connection):
    store.add_fact(db, "факт про работу", subject="user")
    store.add_fact(db, "факт про отношения", subject="relationship")
    found = store.list_facts(db, subject="relationship")
    assert len(found) == 1
    assert found[0]["subject"] == "relationship"


def test_pinned_facts_come_first(db: sqlite3.Connection):
    store.add_fact(db, "обычное", importance=0.2)
    store.add_fact(db, "важное", importance=0.9, pinned=True)
    assert store.list_facts(db)[0]["text"] == "важное"


def test_recent_messages_are_chronological(db: sqlite3.Connection):
    store.save_message(db, channel="web", chat_id="local", role="user", text="первое")
    store.save_message(db, channel="web", chat_id="local", role="her", text="второе")
    rows = store.recent_messages(db, "web", "local", limit=10)
    assert [row["text"] for row in rows] == ["первое", "второе"]


def test_probe_messages_are_hidden_but_kept(db: sqlite3.Connection):
    """Выдумка помечается: её не видно ни в чате, ни в памяти — но она в базе."""
    from companion.memory.retrieve import retrieve

    first = store.save_message(
        db, channel="web", chat_id="local", role="user", text="меня повысили, я счастлив"
    )
    store.save_message(db, channel="web", chat_id="local", role="her", text="поздравляю")

    assert store.mark_probe(db, [first]) == 1

    visible = store.recent_messages(db, "web", "local", limit=10)
    assert [row["text"] for row in visible] == ["поздравляю"]
    kept = db.execute("SELECT COUNT(*) AS c FROM messages WHERE id = ?", (first,)).fetchone()
    assert kept["c"] == 1, "реплика остаётся в базе"

    found = retrieve(db, "повысили счастлив", limit=5)
    assert not any("меня повысили" in fragment.text for fragment in found)
