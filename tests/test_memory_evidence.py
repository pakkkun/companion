"""Свидетельства для фактов: откуда взято и насколько ему верить.

Проверяем то, на чём держится разбор памяти: его собственные слова, наблюдения
за машиной и её пересказы. Отдельно — что одинаково названные вещи находят
друг друга («Discord» и «дискорд», «переживай» и «переживать»).
"""

from __future__ import annotations

import sqlite3

import pytest

from companion.db.db import connect, init_db
from companion.memory.evidence import collect, content_words


@pytest.fixture()
def db(tmp_path):
    conn = connect(tmp_path / "evidence.db")
    init_db(conn)
    yield conn
    conn.close()


def _say(conn: sqlite3.Connection, role: str, text: str) -> int:
    cursor = conn.execute(
        "INSERT INTO messages (ts, channel, chat_id, role, text) VALUES (?, 'web', 'local', ?, ?)",
        ("2026-10-20 12:00:00", role, text),
    )
    return int(cursor.lastrowid)


def test_same_word_in_two_alphabets_is_one_word():
    """«Discord» и «дискорд» — одно и то же, а не разные слова."""
    assert "discord" in content_words("Пиши лучше в дискорд")
    assert "discord" in content_words("Открыт Discord")
    assert content_words("Открыт Discord") == content_words("Открыт дискорд")


def test_collect_finds_his_own_words(db: sqlite3.Connection):
    """Реплика человека — свидетельство: её и находят по словам."""
    _say(db, "user", "Пиши лучше в дискорд, мне там удобнее")
    _say(db, "user", "Ты думаешь, что мне тяжело?")
    _say(db, "her", "я вроде поняла")

    facts = [
        {"id": 1, "text": "Предпочитает общаться в Discord, а не в чате здесь"},
        {"id": 2, "text": "Спрашивает, не тяжело ли ей"},
        {"id": 3, "text": "Любит собак и кошек"},
    ]
    evidence = collect(db, facts)

    assert [q["text"] for q in evidence[1].quotes] == [
        "Пиши лучше в дискорд, мне там удобнее"
    ]
    assert evidence[2].quotes, "вопрос «не тяжело ли ей» должен находиться по форме слова"
    assert not evidence[3].quotes
    assert evidence[3].grounded is False


def test_his_words_are_stronger_than_her_own(db: sqlite3.Connection):
    """Её пересказ — слабое свидетельство, его слова — надёжное."""
    _say(db, "user", "Он говорит, что любит пиво")
    _say(db, "her", "кажется, он любит пиво")

    facts = [{"id": 1, "text": "Он любит пиво"}]
    evidence = collect(db, facts)

    assert evidence[1].quotes
    assert evidence[1].her_words
    assert evidence[1].grounded is True


def test_machine_observations_are_evidence_too(db: sqlite3.Connection):
    """Окно, которое у него открыто, подтверждает факт об игре."""
    db.execute(
        "INSERT INTO machine_observations (ts, kind, payload) VALUES (?, 'machine', ?)",
        ("2026-10-20 12:00:00", "он открыл Tribes of the East"),
    )
    facts = [{"id": 1, "text": "В полночь играет в Tribes of the East"}]
    evidence = collect(db, facts)

    assert evidence[1].observations
    assert evidence[1].grounded is True


def test_evidence_prompt_marks_weak_source(db: sqlite3.Connection):
    """В подсказке модели видно, что её слова — слабое свидетельство."""
    _say(db, "her", "он любит пиво")
    facts = [{"id": 1, "text": "Он любит пиво"}]
    prompt = collect(db, facts)[1].to_prompt()

    assert "слабое свидетельство" in prompt
    assert "он любит пиво" in prompt
