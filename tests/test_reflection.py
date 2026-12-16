"""Независимая критика мысли перед возвратом в её собственный опыт."""

from __future__ import annotations

from companion.cognition.reflection import critique_thought


def test_question_echo_is_not_new_experience():
    critique = critique_thought(
        "Я хочу понять, что такое Стокгольм, и разобраться в этом вопросе.",
        topic="Что такое Стокгольм?",
        context="Он переехал в Стокгольм.",
        basis=["Он переехал в Стокгольм"],
    )
    assert not critique.learnable
    assert critique.novelty == 0.0
    assert any("без нового вывода" in item for item in critique.problems)


def test_new_words_do_not_turn_an_intention_into_a_conclusion():
    critique = critique_thought(
        "Я хочу понять Стокгольм, потому что переезд может скрывать тайну.",
        topic="Что такое Стокгольм?",
        context="Он переехал в Стокгольм.",
        basis=["Он переехал в Стокгольм"],
    )
    assert critique.novelty > 0.0
    assert not critique.learnable
    assert any("намерение" in item for item in critique.problems)


def test_grounded_inference_can_be_learned_as_a_hypothesis():
    critique = critique_thought(
        "Кажется, Стокгольм — это город, но как ему там живётся, я не знаю.",
        topic="Что такое Стокгольм?",
        context="Он переехал в Стокгольм.",
        basis=["Он переехал в Стокгольм"],
    )
    assert critique.learnable
    assert critique.novelty > 0.0
    assert critique.grounding == 1.0


def test_invented_basis_blocks_learning():
    critique = critique_thought(
        "Значит, он давно живёт у моря и любит корабли.",
        topic="Что он любит?",
        context="Он переехал в Стокгольм.",
        basis=["Он каждый день ходит на корабле"],
    )
    assert not critique.learnable
    assert critique.grounding < 0.34
    assert any("опоры" in item for item in critique.problems)


def test_repeated_thought_is_not_learned_twice():
    thought = "Холст даёт мне спокойное место для новой пробы."
    critique = critique_thought(thought, previous=[thought])
    assert not critique.learnable
    assert critique.repetition == 1.0
    assert any("повторяет" in item for item in critique.problems)


def test_thought_without_external_basis_is_not_automatically_false():
    critique = critique_thought("Мне спокойно, когда он пишет первым.")
    assert critique.learnable
    assert critique.grounding == 1.0
