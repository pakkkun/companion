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


def test_system_fallbacks_do_not_enter_history(db: sqlite3.Connection):
    """Провал системы не должен выглядеть репликой в истории."""
    store.save_message(db, channel="web", chat_id="local", role="user", text="ты тут?")
    store.save_message(
        db,
        channel="web",
        chat_id="local",
        role="her",
        text="модель недоступна",
        meta={"fallback": True},
    )
    store.save_message(db, channel="web", chat_id="local", role="her", text="я тут")
    rows = store.recent_messages(db, "web", "local", limit=10)
    assert [row["text"] for row in rows] == ["ты тут?", "я тут"]


def test_failed_activities_do_not_enter_her_day(db: sqlite3.Connection):
    """Провал инструмента — аудит, а не то, чем она занималась."""
    store.record_activity(db, "self", target="self.reflect", result="не вышло: 429")
    store.record_activity(
        db,
        "self",
        target="self.reflect",
        result="Ни одна модель роли 'summary' не ответила",
    )
    store.record_activity(db, "self", target="web.read_news", result="читала новости")
    rows = store.list_activities(db, kind="self")
    assert [row["result"] for row in rows] == ["читала новости"]


def test_last_user_ts_sees_all_channels(db: sqlite3.Connection):
    """Он один и тот же человек: его голос слышен в любом канале."""
    store.save_message(db, channel="discord", chat_id="100", role="user", text="в дискорде")
    store.save_message(db, channel="web", chat_id="local", role="user", text="в панели")
    assert store.last_user_ts(db) is not None

    rows = db.execute(
        "SELECT MAX(ts) AS ts FROM messages WHERE role = 'user'"
    ).fetchone()
    assert store.last_user_ts(db) == rows["ts"]


def test_last_user_ts_ignores_her_voice(db: sqlite3.Connection):
    """Её собственные реплики не выдают его присутствие."""
    store.save_message(db, channel="web", chat_id="local", role="user", text="я тут")
    store.save_message(db, channel="web", chat_id="local", role="her", text="я тоже тут")
    first = db.execute(
        "SELECT MAX(ts) AS ts FROM messages WHERE role = 'user'"
    ).fetchone()["ts"]
    assert store.last_user_ts(db) == first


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
