"""Проверки схемы БД и базовых операций."""

from __future__ import annotations

import sqlite3

import pytest

from companion.db.db import (
    connect,
    get_kv,
    init_db,
    record_message,
    set_kv,
    transaction,
)

EXPECTED_TABLES = {
    "messages",
    "facts",
    "profile",
    "episodes",
    "activities",
    "game_sessions",
    "projects",
    "machine_observations",
    "tool_audit",
    "approvals",
    "kv",
    "model_probe",
    "memory_vectors",
}


@pytest.fixture()
def db(tmp_path):
    conn = connect(tmp_path / "test.db")
    init_db(conn)
    yield conn
    conn.close()


def test_schema_created(db: sqlite3.Connection):
    names = {
        row["name"] for row in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
    }
    assert EXPECTED_TABLES <= names


def test_message_roundtrip_keeps_state(db: sqlite3.Connection):
    mid = record_message(
        db,
        channel="telegram",
        chat_id="42",
        role="her",
        text="ну ладно",
        pad=(0.3, 0.2, -0.1),
        emotion="раздражение",
        mood_intensity=0.4,
    )
    row = db.execute("SELECT * FROM messages WHERE id = ?", (mid,)).fetchone()
    assert row["text"] == "ну ладно"
    assert row["pad_p"] == 0.3
    assert row["emotion"] == "раздражение"


def test_fts_index_follows_messages(db: sqlite3.Connection):
    record_message(db, channel="web", chat_id="local", role="user", text="шахматы вечером")
    found = db.execute(
        "SELECT rowid FROM messages_fts WHERE messages_fts MATCH 'шахматы'"
    ).fetchall()
    assert len(found) == 1


def test_transaction_rolls_back(db: sqlite3.Connection):
    with pytest.raises(RuntimeError):
        with transaction(db):
            db.execute(
                "INSERT INTO messages(ts, channel, chat_id, role, text) "
                "VALUES (datetime('now'), 'web', 'local', 'user', 'не должно сохраниться')"
            )
            raise RuntimeError("boom")
    count = db.execute("SELECT COUNT(*) AS c FROM messages").fetchone()["c"]
    assert count == 0


def test_kv_upsert(db: sqlite3.Connection):
    set_kv(db, "model_probe:space-bunny", '{"ok": true}')
    set_kv(db, "model_probe:space-bunny", '{"ok": false}')
    assert get_kv(db, "model_probe:space-bunny") == '{"ok": false}'
    assert get_kv(db, "нет-такого") is None
