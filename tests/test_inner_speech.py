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


def test_rejected_hypothesis_becomes_one_reflection_topic(db):
    from companion.cognition.verification import VerificationLoop

    learner = ConceptLearner(db)
    verification = VerificationLoop(db)
    verification.register_statement(subject="Стокгольм", statement="Это синдром.")
    verification.note_reply("Верно ли, что Стокгольм — это синдром?")
    verification.resolve("нет", learner)
    topic = choose_topic(db, core=_core(), learner=learner)
    assert topic is not None
    assert topic.source == "verification"
    assert topic.reference.casefold() == "стокгольм"
    assert "отклонена" in topic.context
    assert verification.mark_reflected(topic.reference)
    assert choose_topic(db, core=_core(), learner=ConceptLearner(db)) is None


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
        "Кажется, Сарказм — это когда говорят обратное тому, что думают. "
        "Возможно, рядом скрывается выдуманный синдром.",
    )
    assert result["taught"]
    assert set(learner.concepts) == {"сарказм"}
    concept = learner.concepts.get("сарказм")
    assert concept is not None
    assert concept.confidence <= 0.5
    assert concept.sources.get("self", 0) >= 1


def test_plain_thought_waits_for_verification_instead_of_making_concepts(db):
    learner = ConceptLearner(db)
    result = digest_thought(db, learner, "Мне было интересно это обдумать.")
    assert result["taught"] == []
    assert result["learned"] is False
    assert learner.concepts == {}


def test_extract_definitions_finds_both_forms():
    found = extract_definitions("Сарказм — это шутка наоборот. Ирония значит то же самое.")
    subjects = {subject for subject, _ in found}
    assert "Сарказм" in subjects
    assert "Ирония" in subjects
    definitions = dict(found)
    assert definitions["Сарказм"] == "шутка наоборот"


def test_question_about_meaning_is_not_a_definition():
    found = extract_definitions(
        "Я хочу понять, что для него значит Стокгольм, потому что переезд важен."
    )
    assert found == []


def test_learner_also_rejects_question_as_a_concept(db):
    learner = ConceptLearner(db)
    learner.observe("Я хочу понять, что для него значит Стокгольм.")
    assert "что" not in learner.concepts
    assert all(
        concept.key != "него" or not concept.definition
        for concept in learner.concepts.values()
    )
