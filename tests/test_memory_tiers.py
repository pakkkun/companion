"""Память по ярусам: что она помнит всегда, что по запросу, а что — мусор.

Три яруса по важности факта: ниже порога забывания — мусор (не хранится вовсе),
между порогами — маловажное (в промпте само не лежит, но находится по запросу),
от always_threshold — помнит всегда.
"""

from __future__ import annotations

import sqlite3
import time

import pytest

from companion.config import MemoryTiers, load_config
from companion.db.db import connect, init_db
from companion.memory import store
from companion.memory.dream import Dreamer
from companion.memory.retrieve import retrieve

REPO_ROOT = load_config().root

TIERS = MemoryTiers(forget=0.3, always=0.6, always_items=8)


@pytest.fixture()
def db(tmp_path):
    conn = connect(tmp_path / "t.db")
    init_db(conn)
    yield conn
    conn.close()


def test_tiers_split_by_importance():
    assert TIERS.tier(0.1) == "low"
    assert TIERS.tier(0.45) == "minor"
    assert TIERS.tier(0.9) == "always"


def test_always_facts_are_present_without_query(db: sqlite3.Connection):
    """То, что она помнит всегда, лежит в памяти независимо от вопроса."""
    store.add_fact(db, "он обещал прислать гайд", subject="user", importance=0.8)
    found = retrieve(db, "что он любит", limit=5, tiers=TIERS)
    assert any("гайд" in fragment.text for fragment in found)


def test_minor_facts_are_not_pushed_into_prompt(db: sqlite3.Connection):
    """Маловажное в промпт само не попадает — только если запрос его нашёл."""
    store.add_fact(db, "он играет в Heroes V", subject="user", importance=0.45)
    found = retrieve(db, "что он любит", limit=5, tiers=TIERS)
    assert not any("Heroes" in fragment.text for fragment in found)


def test_minor_facts_are_found_by_query(db: sqlite3.Connection):
    """Но когда понадобится — она сама спрашивает память и находит."""
    store.add_fact(db, "он играет в Heroes V", subject="user", importance=0.45)
    found = retrieve(db, "Heroes", limit=5, tiers=TIERS)
    assert any("Heroes" in fragment.text for fragment in found)


def test_low_facts_never_reach_memory(db: sqlite3.Connection):
    """Мусор в память не попадает вообще."""
    store.add_fact(db, "на экране открыт Discord", subject="user", importance=0.1)
    found = retrieve(db, "Discord", limit=5, tiers=TIERS)
    assert not any("Discord" in fragment.text for fragment in found)


def test_corrections_do_not_pollute_memory(db: sqlite3.Connection):
    """Пометка о перекрытии — не факт о нём, в промпт она не лезет."""
    store.add_fact(db, "факт «он играет в Heroes V» перекрыт как ложный", subject="correction")
    found = retrieve(db, "перекрыт", limit=5, tiers=TIERS)
    assert not any("перекрыт" in fragment.text for fragment in found)


def test_dream_deletes_low_tier_and_keeps_always(db: sqlite3.Connection):
    """Уборка: мусор удаляется, а «помню всегда» из своего яруса не выходит."""
    config = load_config(REPO_ROOT)
    store.add_fact(db, "мусор про экран", subject="user", importance=0.1)
    store.add_fact(db, "важное обещание", subject="user", importance=0.9)
    dreamer = Dreamer(config, db, router=None)
    dreamer._decay_importance()
    forgotten = dreamer._forget_low()

    assert forgotten == 1
    left = {row["text"]: row["importance"] for row in db.execute("SELECT text, importance FROM facts")}
    assert "мусор про экран" not in left
    # Тускнеет, но остаётся в своём ярусе.
    assert left["важное обещание"] >= config.memory.always_threshold


def test_extractor_drops_junk_facts(db: sqlite3.Connection):
    """Мусор и состояние экрана в память не попадают, даже если модель их назвала."""
    from companion.memory.extract import _is_transient

    assert _is_transient("на экране открыт Discord")
    assert _is_transient("У пользователя на экране запущена игра ELDEN RING")
    assert not _is_transient("он играет в Heroes V и любит RTS")


def test_extract_prompt_carries_the_rubric():
    """Рубрика важности должна быть в промпте извлечения — иначе модель оценивает как попало."""
    from companion.memory.extract import RUBRIC

    assert "0.0–0.3" in RUBRIC
    assert "не записывать совсем" in RUBRIC
    assert "0.6–1.0" in RUBRIC


def test_retrieval_uses_configured_tiers(db: sqlite3.Connection):
    """Пороги ярусов приходят из конфига, а не из кода."""
    config = load_config(REPO_ROOT)
    tiers = config.memory.tiers()
    store.add_fact(db, "он играет в Heroes V", subject="user", importance=0.45)
    store.add_fact(db, "он обещал гайд", subject="user", importance=0.8)
    found = retrieve(db, "что он любит", limit=5, tiers=tiers)
    texts = [fragment.text for fragment in found]
    assert any("гайд" in text for text in texts)
    assert not any("Heroes" in text for text in texts)


def test_unforgettable_fact_does_not_decay(db: sqlite3.Connection):
    """Выше незабываемого порога память не тускнеет даже от времени."""
    config = load_config(REPO_ROOT)
    store.add_fact(db, "он доверил мне самое важное", subject="user", importance=0.9)
    dreamer = Dreamer(config, db, router=None)
    dreamer._decay_importance()
    row = db.execute("SELECT importance FROM facts").fetchone()
    assert float(row["importance"]) == 0.9


def test_fact_survives_the_nightly_cleanup(db: sqlite3.Connection):
    """Маловажный факт не удаляется сразу: он лежит, пока не постареет."""
    config = load_config(REPO_ROOT)
    store.add_fact(db, "он играет в Heroes V", subject="user", importance=0.45)
    dreamer = Dreamer(config, db, router=None)
    dreamer._decay_importance()
    assert dreamer._forget_low() == 0
    assert db.execute("SELECT COUNT(*) FROM facts").fetchone()[0] == 1


def test_timestamps_are_not_broken_by_tiers():
    """Сантименты не должны поехать от новых полей в состоянии."""
    from companion.emotions.core import EmotionState

    state = EmotionState()
    assert state.updated_at == 0.0
    assert time.time() > 0
