"""Любопытство: её состояние, а не внешний сигнал «пора спросить»."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from companion.cognition.concepts import ConceptConfig, ConceptLearner
from companion.cognition.core import CognitiveCore
from companion.config import load_config
from companion.db.db import connect, init_db


@pytest.fixture()
def db(tmp_path: Path):
    conn = connect(tmp_path / "curiosity.db")
    init_db(conn)
    yield conn
    conn.close()


def _core() -> CognitiveCore:
    return CognitiveCore(load_config().cognition)


def test_curiosity_rises_with_pull_and_calms_when_answered(db):
    core = _core()
    before = core.load(db).affect.curiosity
    core.update_curiosity(db, pull=0.9, now=time.time())
    raised = core.load(db).affect.curiosity
    assert raised > before

    core.update_curiosity(db, pull=0.0, answered=2, now=time.time())
    calmed = core.load(db).affect.curiosity
    assert calmed < raised


def test_curiosity_stays_inside_its_bounds(db):
    core = _core()
    for _ in range(20):
        core.update_curiosity(db, pull=1.0, now=time.time())
    assert 0.0 <= core.load(db).affect.curiosity <= 1.0


def test_open_question_takes_attention_and_shows_in_context(db):
    learner = ConceptLearner(db, ConceptConfig(question_salience=0.4))
    result = learner.observe("Он переехал в Стокгольм", significance=0.9)
    assert result["opened"]

    core = _core()
    for subject in result["opened"]:
        question = next(
            item for item in learner.open_questions() if item["subject"] == subject
        )
        core.add_unresolved(db, question["text"])
    summary = core.context_summary(db)
    assert "Не даёт покоя" in summary
    assert "Стокгольм" in summary


def test_closed_question_releases_attention(db):
    learner = ConceptLearner(db, ConceptConfig(question_salience=0.4))
    learner.observe("Он переехал в Стокгольм", significance=0.9)
    core = _core()
    question_text = "Что такое «Стокгольм»?"
    core.add_unresolved(db, question_text)

    closed = learner.observe("Стокгольм — это город в Швеции", significance=0.5)
    assert closed["closed"]
    for subject in closed["closed"]:
        for item in learner.questions(unanswered_only=False):
            if item["subject"] == subject:
                core.resolve_unresolved(db, question_text)
    assert "Не даёт покоя" not in core.context_summary(db)


def test_attention_to_a_question_fades_on_its_own(db):
    """Внимание угасает само: неинтересное отпускает и больше не тянет."""
    learner = ConceptLearner(db, ConceptConfig(question_salience=0.4))
    learner.observe("Он переехал в Стокгольм", significance=0.9)
    now = time.time()
    fresh = learner.pull(now=now)
    later = learner.pull(now=now + 6 * 3600)
    assert fresh > 0
    assert later < fresh


def test_questions_about_him_and_about_the_world_are_different(db):
    """Про него самого и про мир — разные вопросы, даже если слова похожи."""
    learner = ConceptLearner(db, ConceptConfig(question_salience=0.4))
    learner.observe("Его Стокгольм оказался дорогим", significance=0.9)
    learner.observe("Мы купили Икеа", significance=0.9)
    kinds = {item["subject"]: item["kind"] for item in learner.open_questions()}
    assert kinds.get("стокгольм") == "person"
    assert kinds.get("ике") == "thing"
