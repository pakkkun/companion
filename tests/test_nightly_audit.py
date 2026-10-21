"""Ночная уборка памяти: дубли и факты без свидетельств."""

from __future__ import annotations

from pathlib import Path

from companion.db.db import connect, init_db
from companion.memory.audit import nightly_pass
from companion.memory.store import add_fact, list_facts


def _user_message(conn, text: str) -> None:
    conn.execute(
        "INSERT INTO messages(ts, role, channel, chat_id, text) "
        "VALUES (datetime('now'), 'user', 'web', 'local', ?)",
        (text,),
    )
    conn.commit()


def test_a_grounded_fact_survives_the_night(tmp_path: Path):
    """Подтверждённый его словами факт остаётся в памяти."""
    conn = connect(tmp_path / "n.db")
    init_db(conn)
    _user_message(conn, "Я играю в Heroes of Might and Magic V")
    fact_id = add_fact(conn, "Играет в Heroes of Might and Magic V", subject="user")
    report = nightly_pass(conn, list_facts(conn, limit=50))
    assert report["ungrounded"] == 0
    row = conn.execute("SELECT retracted FROM facts WHERE id = ?", (fact_id,)).fetchone()
    assert row["retracted"] == 0
    conn.close()


def test_a_fact_only_from_her_words_leaves_the_memory(tmp_path: Path):
    """Её собственное слово — не свидетельство: такой факт уходит из памяти."""
    conn = connect(tmp_path / "n.db")
    init_db(conn)
    conn.execute(
        "INSERT INTO messages(ts, role, channel, chat_id, text) "
        "VALUES (datetime('now'), 'her', 'web', 'local', 'Он наверняка играет в Heroes')"
    )
    conn.commit()
    fact_id = add_fact(conn, "Играет в Heroes of Might and Magic V", subject="user")
    report = nightly_pass(conn, list_facts(conn, limit=50))
    assert report["ungrounded"] == 1
    assert fact_id in report["ungrounded_ids"]
    row = conn.execute("SELECT retracted FROM facts WHERE id = ?", (fact_id,)).fetchone()
    assert row["retracted"] == 1
    conn.close()


def test_duplicates_are_merged_at_night(tmp_path: Path):
    """Одно и то же, сказанное разными словами, сливается в один факт."""
    conn = connect(tmp_path / "n.db")
    init_db(conn)
    _user_message(conn, "Он рисует в Clip Studio Paint")
    add_fact(conn, "Рисует в Clip Studio Paint", subject="user")
    add_fact(conn, "Он рисует в Clip Studio Paint", subject="user")
    report = nightly_pass(conn, list_facts(conn, limit=50))
    assert report["duplicates"] >= 1
    left = conn.execute("SELECT COUNT(*) AS c FROM facts WHERE retracted = 0").fetchone()["c"]
    assert left == 1
    conn.close()
