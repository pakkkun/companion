"""Когнитивное ядро: быстрый путь, личность и отношения."""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

import pytest

from companion.cognition.core import CognitiveCore
from companion.cognition.fast import FastAppraiser
from companion.config import load_config
from companion.db.db import connect, init_db
from companion.emotions.appraisal import Appraiser

REPO_ROOT = load_config().root


@pytest.fixture()
def db(tmp_path: Path):
    conn = connect(tmp_path / "cognition.db")
    init_db(conn)
    yield conn
    conn.close()


class _NoModelRouter:
    async def structured(self, role, messages, schema=None, params=None):
        raise AssertionError("LLM не должен вызываться для явного события")


@pytest.mark.asyncio()
async def test_clear_event_skips_the_model():
    appraisal = await Appraiser(
        _NoModelRouter(), FastAppraiser(min_confidence=0.82)
    ).evaluate("открой файл с заметками")
    assert appraisal.source == "fast"
    assert appraisal.label == "спокойно"
    assert appraisal.significance == pytest.approx(0.15)


def test_ambiguous_text_is_left_to_the_model():
    fast = FastAppraiser(min_confidence=0.82)
    assert fast.evaluate("мне сегодня очень тяжело") is None


def test_negated_affection_is_not_read_as_warmth():
    fast = FastAppraiser(min_confidence=0.82)
    assert fast.evaluate("я не люблю тебя") is None


def test_cognitive_state_survives_a_restart(db):
    core = CognitiveCore(load_config(REPO_ROOT).cognition)
    core.apply_event(
        db,
        label="нежность",
        significance=0.6,
        deltas=(0.6, 0.0, 0.0),
        now=time.time(),
    )
    loaded = CognitiveCore(load_config(REPO_ROOT).cognition).load(db)
    assert loaded.relationship.attachment > 0.35
    assert loaded.affect.oxytocin > 0.5
    assert loaded.personality.values


def test_relationship_learns_from_harm_and_repair(db):
    core = CognitiveCore(load_config(REPO_ROOT).cognition)
    core.apply_event(
        db,
        label="злость",
        significance=0.8,
        deltas=(-0.5, 0.7, 0.3),
        now=time.time(),
    )
    hurt = core.load(db)
    assert hurt.relationship.trust < 0.55
    assert hurt.relationship.resentment > 0.0

    core.apply_event(
        db,
        label="облегчение",
        significance=0.6,
        deltas=(0.4, -0.1, 0.2),
        now=time.time(),
    )
    repaired = core.load(db)
    assert repaired.relationship.resentment < hurt.relationship.resentment


def test_personality_changes_the_strength_of_a_hurt_reaction(db):
    config = load_config(REPO_ROOT).cognition
    sensitive = replace(
        config,
        personality_traits={**config.personality_traits, "emotion_sensitivity": 1.5},
    )
    calm = replace(
        config,
        personality_traits={**config.personality_traits, "emotion_sensitivity": 0.7},
    )
    db.execute("DELETE FROM kv WHERE key = 'cognition:state'")
    strong = CognitiveCore(sensitive).apply_event(
        db,
        label="обида",
        significance=0.6,
        deltas=(-0.4, 0.0, -0.4),
        now=time.time(),
    )
    db.execute("DELETE FROM kv WHERE key = 'cognition:state'")
    weak = CognitiveCore(calm).apply_event(
        db,
        label="обида",
        significance=0.6,
        deltas=(-0.4, 0.0, -0.4),
        now=time.time(),
    )
    assert strong.significance > weak.significance


def test_personality_kernel_comes_from_config(db):
    state = CognitiveCore(load_config(REPO_ROOT).cognition).load(db)
    assert state.personality.trait("warmth") > 0.5
    assert "truthfulness" in state.personality.values
    assert state.personality.boundaries


def test_relationship_state_is_rendered_for_the_model(db):
    core = CognitiveCore(load_config(REPO_ROOT).cognition)
    summary = core.context_summary(db)
    assert "доверие" in summary
    assert "потребность в контакте" in summary


class _ThoughtRouter:
    async def structured(self, role, messages, schema=None, params=None):
        return {"thought": "я подумала о его сообщении", "verdict": "answer", "place": ""}


async def test_adaptive_thinking_skips_a_routine_request(db):
    from companion.dialogue import Dialogue

    config = load_config(REPO_ROOT)
    dialogue = Dialogue(config, db, _ThoughtRouter())
    task = await dialogue._start_thinking("web", "local", "открой файл с заметками")
    assert task is None


async def test_adaptive_thinking_keeps_an_ambiguous_message(db):
    from companion.dialogue import Dialogue

    config = load_config(REPO_ROOT)
    dialogue = Dialogue(config, db, _ThoughtRouter())
    task = await dialogue._start_thinking(
        "web", "local", "мне сегодня очень тяжело"
    )
    assert task is not None
    task.cancel()
