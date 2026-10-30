"""Состояние выбирает поведение: чем она чувствует, тем и занята."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from companion.autonomy.activities import MOOD_HINTS, activity_weights, weighted_choice
from companion.autonomy.initiative import Initiator
from companion.autonomy.sleep import Phase, SleepController
from companion.config import load_config
from companion.db.db import connect, init_db
from companion.emotions.core import EmotionCore, EmotionState

REPO_ROOT = load_config().root


@pytest.fixture()
def db(tmp_path: Path):
    conn = connect(tmp_path / "b.db")
    init_db(conn)
    yield conn
    conn.close()


@pytest.fixture()
def cfg():
    return load_config(REPO_ROOT)


def _set_mood(db, label: str, intensity: float) -> None:
    core = EmotionCore(load_config(REPO_ROOT).emotions)
    state = EmotionState(label=label, intensity=intensity, reason="повод")
    core.save(db, state)


# --- чем ей хочется заняться --------------------------------------------------


def test_boredom_turns_to_reading():
    """Скуке хочется чтения, а не проекта."""
    plain = activity_weights()
    bored = activity_weights(mood="скука", intensity=0.5)
    assert bored["web.read_news"] > plain["web.read_news"]
    assert bored["web.find_books"] > plain["web.find_books"]


def test_anxiety_turns_to_watching_him():
    """Тревожно — она смотрит, чем он занят."""
    plain = activity_weights()
    anxious = activity_weights(mood="тревога", intensity=0.5)
    assert anxious["screen.watch"] > plain["screen.watch"]


def test_interest_turns_to_her_project():
    plain = activity_weights()
    keen = activity_weights(mood="интерес", intensity=0.5)
    assert keen["projects.progress"] > plain["projects.progress"]


def test_a_faint_feeling_changes_almost_nothing():
    """Едва заметное чувство не должно перестраивать её день."""
    plain = activity_weights()
    faint = activity_weights(mood="скука", intensity=0.05)
    assert faint["web.read_news"] == pytest.approx(plain["web.read_news"], rel=0.3)


def test_an_unknown_mood_changes_nothing():
    plain = activity_weights()
    assert activity_weights(mood="несуществующее", intensity=0.9) == plain


def test_the_choice_still_returns_an_allowed_activity():
    assert weighted_choice(mood="скука", intensity=0.6) in activity_weights()


def test_every_mood_hint_is_a_sentence():
    for mood, hint in MOOD_HINTS.items():
        assert hint, mood
        assert not hint.endswith("."), mood


# --- инициатива ---------------------------------------------------------------


def _initiator(db, cfg) -> Initiator:
    return Initiator(cfg, db, None)


def test_after_a_hurt_she_does_not_write_first(db, cfg):
    """После обиды молчание — её ответ."""
    _set_mood(db, "обида", 0.7)
    allowed, reason = _initiator(db, cfg).may_write(Phase.IDLE.value, around=True)
    assert not allowed
    assert "обида" in reason


def test_a_faint_hurt_does_not_silence_her(db, cfg):
    """Слабая обида — не повод для молчания."""
    _set_mood(db, "обида", 0.2)
    allowed, reason = _initiator(db, cfg).may_write(
        Phase.IDLE.value, around=True, reason="он вернулся за компьютер"
    )
    assert allowed
    assert "обида" not in reason


def test_after_warmth_she_has_a_real_reason_to_write(db, cfg):
    _set_mood(db, "тепло", 0.6)
    initiator = _initiator(db, cfg)
    reason = initiator._reason_to_write(time.time())
    assert "тепло" in reason


def test_her_silence_does_not_outweigh_his_request(db, cfg):
    """Его личная просьба — всегда сильнее её настроения."""
    _set_mood(db, "обида", 0.9)
    allowed, reason = _initiator(db, cfg).may_write(Phase.IDLE.value, force=True, around=True)
    assert allowed
    assert reason


def test_the_sleep_controller_still_guards_the_night(db, cfg):
    """Ночь и разговор отменяют инициативу, что бы она ни чувствовала."""
    _set_mood(db, "радость", 0.9)
    controller = SleepController(cfg, db)
    controller.state.phase = Phase.AWAKE.value
    allowed, reason = _initiator(db, cfg).may_write(Phase.AWAKE.value, around=True)
    assert not allowed
    assert reason == "идёт разговор"
