"""Пин фактов: закреплённый всегда перед глазами."""

from __future__ import annotations

import pytest

from companion.db.db import connect, init_db
from companion.memory.retrieve import retrieve
from companion.memory.store import add_fact, pin_fact


@pytest.fixture()
def db(tmp_path):
    conn = connect(tmp_path / "n.db")
    init_db(conn)
    yield conn
    conn.close()


def test_a_pinned_fact_is_always_in_front(db):
    """Закреплённый факт лежит в промпте, даже если он маловажный и не про запрос."""
    fact_id = add_fact(db, "он рисует в Clip Studio", subject="user", importance=0.35)
    other = retrieve(db, "совсем другое слово", limit=5)
    assert not any(f.source_id == fact_id for f in other)
    assert pin_fact(db, fact_id, True)
    fragments = retrieve(db, "совсем другое слово", limit=5)
    assert any(f.source_id == fact_id for f in fragments)


def test_unpinning_takes_it_back(db):
    """Сняли закрепление — факт снова только по запросу."""
    fact_id = add_fact(db, "он рисует в Clip Studio", subject="user", importance=0.35)
    pin_fact(db, fact_id, True)
    assert pin_fact(db, fact_id, False)
    fragments = retrieve(db, "совсем другое слово", limit=5)
    assert not any(f.source_id == fact_id for f in fragments)


def test_a_minor_fact_is_still_found_by_query(db):
    """Маловажный факт находится по запросу — даже когда не закреплён."""
    fact_id = add_fact(db, "он рисует в Clip Studio", subject="user", importance=0.35)
    fragments = retrieve(db, "рисует", limit=5)
    assert any(f.source_id == fact_id for f in fragments)


def test_a_pinned_fact_is_marked_in_the_memory_block(db):
    """В промпте видно, что факт закреплён."""
    fact_id = add_fact(db, "его зовут Пак", subject="user", importance=0.4)
    pin_fact(db, fact_id, True)
    fragments = retrieve(db, "зовут", limit=5)
    marked = [f for f in fragments if f.source_id == fact_id]
    assert marked and "📌" in marked[0].text
