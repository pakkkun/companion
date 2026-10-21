"""Свидетельства факта в API: откуда она это взяла."""

from __future__ import annotations

from pathlib import Path

from companion.db.db import connect, init_db
from companion.memory.evidence import collect
from companion.memory.store import add_fact


def test_a_fact_with_his_words_is_grounded(tmp_path: Path):
    """Факт, подтверждённый его словами, — обоснован."""
    conn = connect(tmp_path / "n.db")
    init_db(conn)
    conn.execute(
        "INSERT INTO messages(ts, role, channel, chat_id, text) "
        "VALUES (datetime('now'), 'user', 'web', 'local', 'Я играю в Heroes of Might and Magic V')"
    )
    conn.commit()
    fact_id = add_fact(conn, "Играет в Heroes of Might and Magic V", subject="user")
    evidence = collect(conn, [{"id": fact_id, "text": "Играет в Heroes of Might and Magic V"}])
    item = evidence.get(fact_id)
    assert item is not None
    assert item.grounded is True
    assert any("Heroes" in quote["text"] for quote in item.quotes)
    conn.close()


def test_a_fact_only_from_her_words_is_not_grounded(tmp_path: Path):
    """Её собственные слова — слабое свидетельство: такому факту нельзя верить."""
    conn = connect(tmp_path / "n.db")
    init_db(conn)
    conn.execute(
        "INSERT INTO messages(ts, role, channel, chat_id, text) "
        "VALUES (datetime('now'), 'her', 'web', 'local', 'Он наверняка играет в Heroes')"
    )
    conn.commit()
    fact_id = add_fact(conn, "Играет в Heroes of Might and Magic V", subject="user")
    evidence = collect(conn, [{"id": fact_id, "text": "Играет в Heroes of Might and Magic V"}])
    item = evidence.get(fact_id)
    assert item is not None
    assert item.grounded is False
    assert item.her_words
    conn.close()


def test_a_fact_without_evidence_at_all(tmp_path: Path):
    """Ничего не подтверждает — значит, и свидетельств нет."""
    conn = connect(tmp_path / "n.db")
    init_db(conn)
    fact_id = add_fact(conn, "Непонятно откуда это", subject="user")
    evidence = collect(conn, [{"id": fact_id, "text": "Непонятно откуда это"}])
    item = evidence.get(fact_id)
    assert item is not None
    assert item.has_any is False
    conn.close()
