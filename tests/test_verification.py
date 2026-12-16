"""Проверка собственных догадок: подтверждение, опровержение, поправка."""

from __future__ import annotations

from pathlib import Path

import pytest

from companion.cognition.concepts import ConceptLearner
from companion.cognition.verification import VerificationLoop
from companion.db.db import connect, init_db


@pytest.fixture()
def db(tmp_path: Path):
    conn = connect(tmp_path / "verification.db")
    init_db(conn)
    yield conn
    conn.close()


def _self_concept(learner: ConceptLearner) -> None:
    learner.teach(
        "Сарказм",
        "когда говорят обратное тому, что думают",
        source="self",
        confidence=0.5,
    )


def test_only_own_guesses_become_pending(db):
    learner = ConceptLearner(db)
    _self_concept(learner)
    learner.teach("Квартира", "место, где я живу", source="user", confidence=0.9)
    loop = VerificationLoop(db)
    added = loop.register(learner)
    assert [item["subject"] for item in added] == ["сарказм"]
    assert loop.stats()["pending"] == 1
    assert "сарказм" in loop.summary()


def test_confirmation_turns_guess_into_knowledge(db):
    learner = ConceptLearner(db)
    _self_concept(learner)
    loop = VerificationLoop(db)
    loop.register(learner)
    result = loop.resolve("да, верно", learner)
    assert result["status"] == "confirmed"
    assert learner.concepts["сарказм"].confidence == pytest.approx(0.9)
    assert learner.concepts["сарказм"].sources["user"] == 1
    assert loop.pending() == []


def test_rejection_does_not_leave_a_fact_confident(db):
    learner = ConceptLearner(db)
    _self_concept(learner)
    loop = VerificationLoop(db)
    loop.register(learner)
    result = loop.resolve("нет", learner)
    assert result["status"] == "rejected"
    assert learner.concepts["сарказм"].confidence == pytest.approx(0.2)
    assert learner.concepts["сарказм"].sources["rejected"] == 1


def test_correction_replaces_her_guess(db):
    learner = ConceptLearner(db)
    _self_concept(learner)
    loop = VerificationLoop(db)
    loop.register(learner)
    result = loop.resolve(
        "Нет, Сарказм — это когда хвалят, а имеют в виду наоборот", learner
    )
    assert result["status"] == "corrected"
    concept = learner.concepts["сарказм"]
    assert "хвалят" in concept.definition
    assert concept.confidence == pytest.approx(0.9)
    assert concept.sources["user"] == 1
    assert loop.pending() == []


def test_correction_for_other_topic_does_not_close_pending(db):
    learner = ConceptLearner(db)
    _self_concept(learner)
    loop = VerificationLoop(db)
    loop.register(learner)
    result = loop.resolve("Квартира — это место, где я живу", learner)
    assert result["status"] == "corrected_other"
    assert loop.stats()["pending"] == 1
    assert learner.concepts["сарказм"].confidence == pytest.approx(0.5)


def test_unrelated_message_changes_nothing(db):
    learner = ConceptLearner(db)
    _self_concept(learner)
    loop = VerificationLoop(db)
    loop.register(learner)
    before = learner.concepts["сарказм"].confidence
    result = loop.resolve("сегодня хорошая погода", learner)
    assert result == {"status": "none"}
    assert learner.concepts["сарказм"].confidence == before
    assert loop.stats()["pending"] == 1


def test_verification_survives_reload(db):
    learner = ConceptLearner(db)
    _self_concept(learner)
    loop = VerificationLoop(db)
    loop.register(learner)
    again = VerificationLoop(db)
    assert again.stats()["pending"] == 1
    again.resolve("нет", learner)
    assert VerificationLoop(db).stats()["rejected"] == 1
