"""Шрамы и история: реакция зависит от того, что было до."""

from __future__ import annotations

from pathlib import Path

import pytest

from companion.config import load_config
from companion.db.db import connect, init_db
from companion.emotions.appraisal import Appraisal
from companion.emotions.scars import (
    HURT_LABELS,
    SCAR_GAIN,
    SCAR_LIMIT,
    SCAR_TOPICS,
    active_scars,
    apply_scars,
    detect_topic,
    remember_scar,
    scar_context,
)

REPO_ROOT = load_config().root


@pytest.fixture()
def db(tmp_path: Path):
    conn = connect(tmp_path / "s.db")
    init_db(conn)
    yield conn
    conn.close()


def _appraisal(label: str = "обида", significance: float = 0.5) -> Appraisal:
    return Appraisal(
        deltas=(-0.3, 0.1, -0.2),
        label=label,
        significance=significance,
        reason="повод",
        source="model",
    )


# --- темы ---------------------------------------------------------------------


def test_the_topic_is_found_by_its_words():
    assert detect_topic("ты меня забыл, молчишь вечно") == "молчание"
    assert detect_topic("это же неправда") == "критика"
    assert detect_topic("ты меня бесишь") == "грубость"
    assert detect_topic("забудь, не надо") == "отмена"


def test_an_ordinary_message_has_no_topic():
    assert detect_topic("найди что-нибудь про Darkest Dungeon") == ""
    assert detect_topic("привет") == ""


def test_every_topic_has_its_own_words():
    for topic, needles in SCAR_TOPICS.items():
        assert needles, topic
        assert all(needle.strip() for needle in needles), topic


# --- шрамы --------------------------------------------------------------------


def test_a_scar_is_remembered(db):
    remember_scar(db, "критика", "обида", 0.7, "он сказал, что я неправа")
    rows = db.execute("SELECT topic, label, strength FROM scars").fetchall()
    assert len(rows) == 1
    assert rows[0]["topic"] == "критика"
    assert rows[0]["strength"] == pytest.approx(0.7)


def test_an_unknown_topic_leaves_no_scar(db):
    remember_scar(db, "погода", "обида", 0.7)
    assert db.execute("SELECT COUNT(*) AS c FROM scars").fetchone()["c"] == 0


def test_a_scar_is_found_by_the_topic_of_a_new_message(db):
    remember_scar(db, "критика", "обида", 0.7)
    found = active_scars(db, "ты опять сказал, что это неправда")
    assert found
    assert found[0]["topic"] == "критика"


def test_a_scar_does_not_fire_on_another_topic(db):
    remember_scar(db, "критика", "обида", 0.7)
    assert not active_scars(db, "найди что-нибудь новое")


def test_old_scars_are_forgotten(db):
    for index in range(SCAR_LIMIT + 5):
        remember_scar(db, "критика", "обида", 0.5, f"раз {index}")
    assert db.execute("SELECT COUNT(*) AS c FROM scars").fetchone()["c"] == SCAR_LIMIT


def test_the_scar_context_is_readable(db):
    remember_scar(db, "молчание", "тревога", 0.8)
    text = scar_context(db)
    assert "молчание" in text
    assert "тревога" in text


def test_no_scars_no_context(db):
    assert scar_context(db) == ""


# --- как шрам меняет реакцию --------------------------------------------------


def test_an_old_wound_hurts_more():
    """Та же тема — и обида острее."""
    hurt = _appraisal("обида", 0.5)
    apply_scars(hurt, [{"topic": "критика", "label": "обида", "strength": 1.0}])
    assert hurt.significance > 0.5
    assert hurt.deltas[0] < -0.3


def test_a_warm_event_after_a_wound_lands_weaker():
    """Хорошее после плохого радует меньше."""
    warm = _appraisal("радость", 0.5)
    apply_scars(warm, [{"topic": "критика", "label": "обида", "strength": 1.0}])
    assert warm.significance < 0.5


def test_without_scars_nothing_changes():
    hurt = _appraisal("обида", 0.5)
    apply_scars(hurt, [])
    assert hurt.significance == 0.5


def test_the_gain_is_bounded():
    """Шрам усиливает, но не переворачивает разговор."""
    hurt = _appraisal("обида", 1.0)
    apply_scars(hurt, [{"topic": "критика", "label": "обида", "strength": 1.0}])
    assert hurt.significance <= 1.0
    assert SCAR_GAIN < 1.0


def test_the_hurt_labels_cover_the_negative_tail():
    """Обида, злость, стыд, раздражение, тревога, грусть — всё, что болит."""
    for label in ("обида", "раздражение", "злость", "стыд", "тревога", "грусть"):
        assert label in HURT_LABELS


# --- оценщик видит историю ----------------------------------------------------


def _dialogue(db):
    from companion.dialogue import Dialogue

    return Dialogue(load_config(REPO_ROOT), db, None)  # type: ignore[arg-type]


def _say(db, role: str, text: str) -> None:
    db.execute(
        "INSERT INTO messages(ts, channel, chat_id, role, text) "
        "VALUES (datetime('now'), 'web', 'local', ?, ?)",
        (role, text),
    )


def test_the_appraiser_sees_what_was_before(db):
    """Оценка без истории — вслепую: «ладно» и «ты меня забыл» выглядят одинаково."""
    _say(db, "user", "ты меня забыл")
    _say(db, "her", "не забыла")
    _say(db, "user", "ладно")
    dialogue = _dialogue(db)
    exchange = dialogue._recent_exchange("web", "local")
    assert "ты меня забыл" in exchange
    assert "она: не забыла" in exchange


def test_the_appraisal_context_mentions_the_scars(db):
    remember_scar(db, "критика", "обида", 0.8)
    dialogue = _dialogue(db)
    context = dialogue._appraisal_context("web", "local")
    assert "критика" in context


def test_the_appraisal_context_is_empty_without_history(db):
    dialogue = _dialogue(db)
    context = dialogue._appraisal_context("web", "local")
    assert "Что было до" not in context
