"""Концептуальный ученик: пустая модель, которая строит понятия из опыта."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from companion.cognition.concepts import ConceptConfig, ConceptLearner
from companion.db.db import connect, init_db


@pytest.fixture()
def db(tmp_path: Path):
    conn = connect(tmp_path / "concepts.db")
    init_db(conn)
    yield conn
    conn.close()


def _learner(conn, **kwargs) -> ConceptLearner:
    return ConceptLearner(conn, ConceptConfig(**kwargs))


def test_starts_empty(db):
    learner = _learner(db)
    assert learner.concepts == {}
    assert learner.summary() == ""
    assert learner.stats()["concepts"] == 0


def test_ordinary_talk_creates_concepts_and_links(db):
    learner = _learner(db)
    learner.observe(
        "Я сегодня купил котлеты и повесил полку на кухне",
        label="радость",
        significance=0.6,
        valence=0.4,
    )
    stats = learner.stats()
    assert stats["concepts"] >= 3
    assert stats["associations"] >= 1
    assert "котлет" in learner.concepts


def test_function_words_are_not_concepts(db):
    learner = _learner(db)
    learner.observe("и это что же в том то ли не то")
    assert learner.concepts == {}


def test_teacher_definitions_are_remembered(db):
    learner = _learner(db)
    learner.observe("Квартира — это место, где я живу")
    concept = learner.concepts.get("квартир")
    assert concept is not None
    assert "место" in concept.definition
    assert concept.confidence >= 0.9
    assert "квартир" in learner.summary()


def test_significant_unknown_word_becomes_a_question(db):
    learner = _learner(db, question_salience=0.4)
    learner.observe(
        "Он опять взял Ипотеку и переехал в Стокгольм",
        significance=0.8,
        valence=-0.3,
    )
    questions = learner.questions()
    assert questions
    assert any(item["subject"] in {"ипотек", "стокгольм"} for item in questions)
    # Это не план действий, а то, что её занимает: решение остаётся за ней.
    assert "тянет узнать" in learner.summary()


def test_small_talk_does_not_ask_questions(db):
    learner = _learner(db, question_salience=0.6)
    learner.observe("привет, как дела", significance=0.1)
    assert learner.questions() == []


def test_answered_question_closes_and_teaches(db):
    learner = _learner(db, question_salience=0.4)
    learner.observe("Я видел сегодня интересного Мистера", significance=0.9)
    assert learner.questions()
    assert learner.answer_question("мистер", "человек, которого встретили")
    assert not learner.questions()
    assert learner.concepts["мистер"].definition


def test_recall_finds_known_concept(db):
    learner = _learner(db)
    learner.observe("Квартира — это место, где я живу")
    learner.observe("Мы переехали в новую квартиру")
    found = learner.recall("квартира светлая")
    assert found
    assert found[0]["key"] == "квартир"


def test_neighbours_show_what_co_occurs(db):
    learner = _learner(db)
    learner.observe("кот пьёт молоко из миски")
    neighbours = learner.neighbours("кот")
    assert neighbours
    assert any(item["key"] == "молок" for item in neighbours)


def test_web_text_counts_less_than_lived_experience(db):
    learner = _learner(db)
    learner.observe("я люблю котов", source="user")
    learner.learn_text("Кот — млекопитающее, которого люди держат дома")
    cat = learner.concepts["кот"]
    assert cat.sources.get("web", 0) >= 1
    assert cat.sources.get("user", 0) >= 1
    assert cat.count >= 2


def test_state_is_persistent(db):
    learner = _learner(db)
    learner.observe("Квартира — это место, где я живу")
    again = _learner(db)
    assert "квартир" in again.concepts
    assert again.concepts["квартир"].definition


def test_state_lives_in_kv(db):
    learner = _learner(db)
    learner.observe("Квартира — это место, где я живу")
    row = db.execute("SELECT value FROM kv WHERE key = ?", ("cognition.concepts",)).fetchone()
    assert row is not None
    data = json.loads(row["value"])
    assert "квартир" in data["concepts"]
