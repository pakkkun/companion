"""Правка факта руками: человек чинит память, и его решение держится.

Смысл проверок простой: если Зера записала неверный факт, человек должен
иметь возможность его исправить — и исправление не должно снова исчезнуть
в ночной уборке.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from companion.db.db import connect, init_db
from companion.memory.audit import nightly_pass
from companion.memory.store import add_fact, edit_fact, list_facts, retract_fact


@pytest.fixture()
def conn(tmp_path: Path):
    db = connect(tmp_path / "n.db")
    init_db(db)
    yield db
    db.close()


def _fact(conn, text: str = "Он играет в Heroes of Might and Magic V") -> int:
    return add_fact(conn, text, subject="user", importance=0.7)


def test_the_text_is_corrected(conn):
    """Текст факта меняется на то, что написал человек."""
    fact_id = _fact(conn)
    result = edit_fact(conn, fact_id, text="Он играет в Baldur's Gate 3")
    assert result["ok"]
    row = conn.execute("SELECT text FROM facts WHERE id = ?", (fact_id,)).fetchone()
    assert row["text"] == "Он играет в Baldur's Gate 3"


def test_a_corrected_fact_is_protected_from_the_night(conn):
    """Правка человека защищает факт: ночная уборка его не перекрывает.

    Без этой защиты исправленный вечером факт наутро снова исчезал бы из
    памяти — и человек не понимал бы, почему его правка «не прижилась».
    """
    fact_id = _fact(conn)
    edit_fact(conn, fact_id, text="Он играет в Baldur's Gate 3")
    row = conn.execute("SELECT source FROM facts WHERE id = ?", (fact_id,)).fetchone()
    assert row["source"] == "manual"
    report = nightly_pass(conn, list_facts(conn, limit=50))
    assert report["ungrounded"] == 0
    after = conn.execute("SELECT retracted FROM facts WHERE id = ?", (fact_id,)).fetchone()
    assert after["retracted"] == 0


def test_an_empty_text_is_refused(conn):
    """Факт без текста в памяти не нужен: пустоту не принимаем."""
    fact_id = _fact(conn)
    result = edit_fact(conn, fact_id, text="   ")
    assert not result["ok"]
    row = conn.execute("SELECT text FROM facts WHERE id = ?", (fact_id,)).fetchone()
    assert row["text"] == "Он играет в Heroes of Might and Magic V"


def test_a_too_long_text_is_refused(conn):
    """Длина факта ограничена конфигом, а не памятью сервера."""
    from companion.config import load_limits

    limit = load_limits().fact_text_max_chars
    fact_id = _fact(conn)
    result = edit_fact(conn, fact_id, text="я" * (limit + 1))
    assert not result["ok"]
    row = conn.execute("SELECT text FROM facts WHERE id = ?", (fact_id,)).fetchone()
    assert len(row["text"]) <= limit


def test_importance_and_pinning_are_changed(conn):
    """Важность и закрепление правятся так же, как текст."""
    fact_id = _fact(conn)
    result = edit_fact(conn, fact_id, importance=0.95, pinned=True)
    assert result["ok"]
    row = conn.execute(
        "SELECT importance, pinned FROM facts WHERE id = ?", (fact_id,)
    ).fetchone()
    assert float(row["importance"]) == pytest.approx(0.95)
    assert int(row["pinned"]) == 1


def test_importance_is_clamped(conn):
    """Важность всегда в пределах от 0 до 1: иначе ярусы памяти ломаются."""
    fact_id = _fact(conn)
    edit_fact(conn, fact_id, importance=5.0)
    row = conn.execute("SELECT importance FROM facts WHERE id = ?", (fact_id,)).fetchone()
    assert float(row["importance"]) == pytest.approx(1.0)


def test_a_fixed_fact_comes_back_to_the_memory(conn):
    """Перекрытый факт после правки снова в памяти: человек его починил."""
    fact_id = _fact(conn)
    retract_fact(conn, fact_id)
    edit_fact(conn, fact_id, text="Он играет в Baldur's Gate 3")
    row = conn.execute(
        "SELECT retracted, retracted_by FROM facts WHERE id = ?", (fact_id,)
    ).fetchone()
    assert row["retracted"] == 0
    assert row["retracted_by"] == ""


def test_a_missing_fact_is_reported(conn):
    """Правки несуществующего факта — понятная ошибка, а не тишина."""
    result = edit_fact(conn, 4242, text="что-то")
    assert not result["ok"]
    assert "нет" in result["reason"].lower()
