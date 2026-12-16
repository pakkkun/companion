"""Внутренняя речь: тема из её состояния и выводы обратно в обучение."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from companion.cognition.concepts import ConceptConfig, ConceptLearner
from companion.cognition.core import CognitiveCore
from companion.cognition.inner_speech import (
    choose_topic,
    digest_thought,
    extract_definitions,
)
from companion.cognition.outcomes import DecisionRecord, log_decision
from companion.config import load_config
from companion.db.db import connect, init_db


@pytest.fixture()
def db(tmp_path: Path):
    conn = connect(tmp_path / "inner.db")
    init_db(conn)
    yield conn
    conn.close()


def _core() -> CognitiveCore:
    return CognitiveCore(load_config().cognition)


def test_open_question_becomes_her_topic(db):
    learner = ConceptLearner(db, ConceptConfig(question_salience=0.4))
    learner.observe("Он переехал в Стокгольм", significance=0.9)
    topic = choose_topic(db, core=_core(), learner=learner)
    assert topic is not None
    assert topic.source == "question"
    assert "Стокгольм" in topic.topic


def test_unnamed_but_frequent_concept_becomes_topic(db):
    learner = ConceptLearner(db, ConceptConfig(question_salience=1.0))
    for _ in range(3):
        learner.observe("он говорит про ипотеку", significance=0.1)
    topic = choose_topic(db, core=_core(), learner=learner)
    assert topic is not None
    assert topic.source == "concept"


def test_bad_outcome_becomes_topic(db):
    learner = ConceptLearner(db)
    decision_id = log_decision(
        db,
        DecisionRecord(
            channel="web",
            chat_id="c1",
            user_text="как ты?",
            action="answer",
            reply="ну как хочешь",
            ts=time.time(),
        ),
    )
    db.execute(
        "INSERT INTO machine_observations(ts, kind, payload) VALUES (datetime('now'), 'outcome', ?)",
        (
            json.dumps(
                {
                    "decision_id": decision_id,
                    "replied": False,
                    "score": -0.5,
                    "ts": time.time(),
                }
            ),
        ),
    )
    topic = choose_topic(db, core=_core(), learner=learner)
    assert topic is not None
    assert topic.source == "outcome"


def test_nothing_to_think_about_means_no_topic(db):
    learner = ConceptLearner(db)
    assert choose_topic(db, core=_core(), learner=learner) is None


def test_thought_definitions_are_her_own_guess(db):
    learner = ConceptLearner(db)
    result = digest_thought(
        db,
        learner,
        "Кажется, Сарказм — это когда говорят обратное тому, что думают.",
    )
    assert result["taught"]
    concept = learner.concepts.get("сарказм")
    assert concept is not None
    assert concept.confidence <= 0.5
    assert concept.sources.get("self", 0) >= 1


def test_plain_thought_does_not_teach_definitions(db):
    learner = ConceptLearner(db)
    result = digest_thought(db, learner, "Мне было интересно это обдумать.")
    assert result["taught"] == []
    assert result["learned"] is True


def test_extract_definitions_finds_both_forms():
    found = extract_definitions("Сарказм — это шутка наоборот. Ирония значит то же самое.")
    subjects = {subject for subject, _ in found}
    assert "Сарказм" in subjects
