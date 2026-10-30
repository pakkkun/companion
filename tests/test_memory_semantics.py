"""Смысловой слой памяти: эмбеддинги, индекс и поиск по близости.

Слой нужен, чтобы находить в памяти не по совпадению слов, а по смыслу и по
морфологии: «где он работает» должно находить и «работает в офисе», и «работает
удалённо из дома» — а слова «работает» в вопросе может не быть вовсе.

Тяжёлых моделей здесь нет: эмбеддинги считает лёгкий хеш-провайдер, поэтому
набор не зависит от того, установлен ли torch.
"""

from __future__ import annotations

import sqlite3

import pytest

from companion.db.db import connect, init_db
from companion.memory import semantics
from companion.memory.retrieve import retrieve
from companion.memory.store import add_fact, save_message


@pytest.fixture()
def db(tmp_path):
    conn = connect(tmp_path / "t.db")
    init_db(conn)
    yield conn
    conn.close()


def _add(conn: sqlite3.Connection, text: str) -> int:
    return add_fact(conn, text, subject="user", importance=0.7)


def test_vectors_are_normalized_and_stable():
    provider = semantics.HashEmbeddingProvider(dim=256)
    first = provider.embed(["Он работает в офисе"])[0]
    second = provider.embed(["Он работает в офисе"])[0]
    assert first == second
    norm = sum(value * value for value in first) ** 0.5
    assert norm == pytest.approx(1.0, abs=1e-6)


def test_stemmer_sees_morphology():
    """«работает» и «работе» — одно и то же слово для памяти."""
    assert semantics._stem("работает") == semantics._stem("работе")
    assert semantics._stem("читает") == semantics._stem("читать")


def test_key_does_not_mix_messages_and_facts():
    """У реплики и факта могут совпасть id — ключ обязан их различать."""
    assert semantics.record_key("message", 7) != semantics.record_key("fact", 7)


def test_fact_is_indexed_on_write(db: sqlite3.Connection):
    _add(db, "Он работает в офисе за компьютером")
    row = db.execute("SELECT kind, record_id, dim FROM memory_vectors").fetchone()
    assert row["kind"] == "fact"
    assert row["record_id"] == 1
    assert row["dim"] > 0


def test_search_finds_fact_by_meaning(db: sqlite3.Connection):
    _add(db, "Он работает в офисе за компьютером")
    _add(db, "Дома живёт кот, который спит на подоконнике")
    provider = semantics.HashEmbeddingProvider(dim=1024)
    semantics.ensure_index(db, provider)

    hits = semantics.search(
        db, "чем он занимается на работе", provider=provider, limit=3, min_similarity=0.05
    )
    assert hits
    assert "офисе" in hits[0]["text"]


def test_search_finds_fact_by_morphology(db: sqlite3.Connection):
    """В вопросе может стоять другая форма слова."""
    _add(db, "Он работает в офисе за компьютером")
    provider = semantics.HashEmbeddingProvider(dim=1024)
    semantics.ensure_index(db, provider)

    hits = semantics.search(
        db, "где он работает", provider=provider, limit=3, min_similarity=0.05
    )
    assert hits
    assert "работает" in hits[0]["text"]


def test_search_skips_retracted_facts(db: sqlite3.Connection):
    fact_id = _add(db, "Он работает в офисе за компьютером")
    db.execute("UPDATE facts SET retracted = 1 WHERE id = ?", (fact_id,))
    provider = semantics.HashEmbeddingProvider(dim=1024)
    semantics.ensure_index(db, provider)

    hits = semantics.search(
        db, "где он работает", provider=provider, limit=3, min_similarity=0.05
    )
    assert not [hit for hit in hits if hit["kind"] == "fact"]


def test_search_respects_channel_privacy(db: sqlite3.Connection):
    """Личная переписка не подмешивается в другой канал."""
    save_message(
        db,
        channel="web",
        chat_id="private",
        role="user",
        text="Он работает в офисе за компьютером",
    )
    provider = semantics.HashEmbeddingProvider(dim=1024)
    semantics.ensure_index(db, provider)

    hits = semantics.search(
        db,
        "где он работает",
        provider=provider,
        limit=3,
        min_similarity=0.05,
        channel="discord",
        chat_id="public",
    )
    assert not hits


def test_ensure_index_is_idempotent(db: sqlite3.Connection):
    """Индекс не должен расти от повторных сборов."""
    _add(db, "Он работает в офисе за компьютером")
    provider = semantics.HashEmbeddingProvider(dim=1024)
    first = semantics.ensure_index(db, provider)
    second = semantics.ensure_index(db, provider)
    assert first["indexed"] == 0  # факт уже попал в индекс при записи
    assert second["indexed"] == 0
    count = db.execute("SELECT COUNT(*) AS c FROM memory_vectors").fetchone()["c"]
    assert count == 1


def test_ensure_index_picks_up_facts_written_outside_store(db: sqlite3.Connection):
    """Факт, записанный мимо store, досчитывается при сборке индекса."""
    db.execute(
        "INSERT INTO facts(ts, subject, text, confidence, importance) "
        "VALUES (datetime('now'), 'user', ?, 0.8, 0.7)",
        ("Он играет на гитаре по вечерам",),
    )
    provider = semantics.HashEmbeddingProvider(dim=1024)
    report = semantics.ensure_index(db, provider)
    assert report["indexed"] == 1


def test_ensure_index_rebuilds_when_dimension_changes(db: sqlite3.Connection):
    _add(db, "Он работает в офисе за компьютером")
    semantics.ensure_index(db, semantics.HashEmbeddingProvider(dim=1024))
    report = semantics.ensure_index(db, semantics.HashEmbeddingProvider(dim=512))
    assert report["rebuilt"] is True
    dims = {row["dim"] for row in db.execute("SELECT dim FROM memory_vectors")}
    assert dims == {512}


def test_retrieve_includes_semantic_findings(db: sqlite3.Connection):
    """Смысловая находка доходит до промпта."""
    _add(db, "Он работает в офисе за компьютером")
    provider = semantics.HashEmbeddingProvider(dim=1024)
    semantics.ensure_index(db, provider)

    fragments = retrieve(db, "где он работает", limit=8)
    assert any("работает" in fragment.text for fragment in fragments)


def test_semantic_layer_can_be_switched_off(db: sqlite3.Connection, monkeypatch):
    """Выключенный смысловой слой не должен ничего портить."""
    from companion.config import MemoryConfig

    monkeypatch.setattr(
        semantics,
        "get_provider",
        lambda config=None: None,
    )
    _add(db, "Он работает в офисе за компьютером")
    provider = semantics.HashEmbeddingProvider(dim=1024)
    assert semantics.search(db, "где он работает", provider=provider) == []
    assert MemoryConfig().semantic_enabled is True
