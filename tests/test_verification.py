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


def _ask(loop: VerificationLoop, subject: str = "Сарказм") -> None:
    asked = loop.note_reply(
        f"Верно ли я понимаю, что такое {subject}?", channel="web", chat_id="c1"
    )
    assert asked


def test_only_own_guesses_become_pending(db):
    learner = ConceptLearner(db)
    _self_concept(learner)
    learner.teach("Квартира", "место, где я живу", source="user", confidence=0.9)
    loop = VerificationLoop(db)
    added = loop.register(learner)
    assert [item["subject"] for item in added] == ["сарказм"]
    assert loop.stats()["pending"] == 1
    assert "сарказм" in loop.summary()


def test_user_mention_does_not_confirm_her_later_definition(db):
    learner = ConceptLearner(db)
    learner.observe("Он переехал в Стокгольм", source="user")
    learner.teach("Стокгольм", "город", source="self", confidence=0.5)
    added = VerificationLoop(db).register(learner, evidence=["Он переехал"])
    assert [item["subject"] for item in added] == ["стокгольм"]
    assert added[0]["status"] == "pending"
    assert added[0]["evidence"] == ["Он переехал"]


def test_dialogue_marks_the_hypothesis_she_actually_asked(db):
    from companion.config import load_config
    from companion.dialogue import Dialogue, _TurnWork

    dialogue = Dialogue(load_config(), db, None)  # type: ignore[arg-type]
    dialogue.concepts.observe("Он рассказал про Сарказм", significance=0.9)
    dialogue.concepts.teach("Сарказм", "шутка наоборот", source="self", confidence=0.5)
    VerificationLoop(db).register(dialogue.concepts)
    work = _TurnWork(
        channel="web",
        chat_id="c1",
        user_text="расскажи",
        text="Верно ли, что сарказм — это шутка наоборот?",
        delivered=True,
    )
    dialogue._log_turn_decision(db, work)
    awaiting = VerificationLoop(db).awaiting()
    assert len(awaiting) == 1
    assert awaiting[0]["channel"] == "web"
    assert awaiting[0]["chat_id"] == "c1"
    decision_id = db.execute(
        "SELECT id FROM machine_observations WHERE kind='decision'"
    ).fetchone()[0]
    assert awaiting[0]["asked_decision_id"] == decision_id
    question = dialogue.concepts.questions(limit=10, unanswered_only=False)[0]
    assert question["attempts"] == 1


def test_undelivered_draft_does_not_ask_a_question_or_create_speech_experience(db):
    import json

    from companion.config import load_config
    from companion.dialogue import Dialogue, _TurnWork

    dialogue = Dialogue(load_config(), db, None)  # type: ignore[arg-type]
    dialogue.concepts.observe("Он рассказал про Сарказм", significance=0.9)
    dialogue.concepts.teach("Сарказм", "шутка наоборот", source="self", confidence=0.5)
    VerificationLoop(db).register(dialogue.concepts)
    text = "Верно ли, что сарказм — это шутка наоборот?"
    work = _TurnWork(
        channel="web",
        chat_id="c1",
        user_text="расскажи",
        text=text,
        speech_plan={"intent": "answer", "focus": "сарказм"},
        speech_candidates=[{"text": text, "source": "retrieval", "quality": 0.8}],
        delivered=False,
    )
    dialogue._log_turn_decision(db, work)
    assert VerificationLoop(db).awaiting() == []
    decision = json.loads(
        db.execute(
            "SELECT payload FROM machine_observations WHERE kind='decision'"
        ).fetchone()["payload"]
    )
    assert decision["reply"] == ""
    candidate = json.loads(
        db.execute(
            "SELECT payload FROM machine_observations WHERE kind='speech_candidate'"
        ).fetchone()["payload"]
    )
    assert "shadow_evaluation" not in candidate
    assert db.execute(
        "SELECT COUNT(*) FROM machine_observations WHERE kind='speech_fidelity'"
    ).fetchone()[0] == 0


def test_confirmation_releases_working_memory_and_curiosity(db):
    from companion.config import load_config
    from companion.dialogue import Dialogue

    dialogue = Dialogue(load_config(), db, None)  # type: ignore[arg-type]
    dialogue.concepts.observe("Он переехал в Стокгольм", significance=0.9)
    dialogue.concepts.teach("Стокгольм", "город", source="self", confidence=0.5)
    verification = VerificationLoop(db)
    verification.register(dialogue.concepts)
    verification.note_reply(
        "Верно ли, что Стокгольм — это город?", channel="web", chat_id="c1"
    )
    question = dialogue.concepts.questions(limit=10, unanswered_only=False)[0]
    dialogue.cognition.add_unresolved(db, question["text"])
    state = dialogue.cognition.load(db)
    state.affect.curiosity = 0.8
    dialogue.cognition.save(db, state)

    result = dialogue._verify_reply(db, "да, верно", channel="web", chat_id="c1")
    assert result["status"] == "confirmed"
    assert dialogue.cognition.load(db).working_memory.unresolved == []
    assert dialogue.cognition.load(db).affect.curiosity < 0.8


def test_closed_question_is_removed_from_working_memory(db):
    from companion.config import load_config
    from companion.dialogue import Dialogue

    dialogue = Dialogue(load_config(), db, None)  # type: ignore[arg-type]
    dialogue.concepts.observe("Он переехал в Стокгольм", significance=0.9)
    question = dialogue.concepts.questions(limit=10)[0]
    dialogue.cognition.add_unresolved(db, question["text"])
    dialogue.concepts.teach("Стокгольм", "город", source="user", confidence=0.9)
    dialogue._questions_to_state(db, {"opened": [], "closed": ["стокгольм"]})
    assert dialogue.cognition.load(db).working_memory.unresolved == []


def test_explanation_on_another_topic_also_releases_its_question(db):
    from companion.config import load_config
    from companion.dialogue import Dialogue

    dialogue = Dialogue(load_config(), db, None)  # type: ignore[arg-type]
    dialogue.concepts.observe("Он переехал в Стокгольм", significance=0.9)
    question = dialogue.concepts.questions(limit=10)[0]
    dialogue.cognition.add_unresolved(db, question["text"])
    state = dialogue.cognition.load(db)
    state.affect.curiosity = 0.8
    dialogue.cognition.save(db, state)
    result = dialogue._verify_reply(db, "Стокгольм — это город")
    assert result["status"] == "corrected_other"
    assert dialogue.cognition.load(db).working_memory.unresolved == []
    assert dialogue.cognition.load(db).affect.curiosity < 0.8


def test_unasked_hypothesis_is_not_confirmed_by_random_yes(db):
    learner = ConceptLearner(db)
    _self_concept(learner)
    loop = VerificationLoop(db)
    loop.register(learner)
    assert loop.resolve("да, верно", learner) == {"status": "none"}
    assert learner.concepts["сарказм"].confidence == pytest.approx(0.5)
    assert loop.awaiting() == []


def test_statement_without_question_does_not_create_expectation(db):
    learner = ConceptLearner(db)
    _self_concept(learner)
    loop = VerificationLoop(db)
    loop.register(learner)
    assert loop.note_reply("Я думаю о сарказме.") == []
    assert loop.resolve("да", learner) == {"status": "none"}


def test_open_question_does_not_authorize_a_boolean_answer(db):
    learner = ConceptLearner(db)
    _self_concept(learner)
    loop = VerificationLoop(db)
    loop.register(learner)
    assert loop.note_reply("Что такое сарказм?") == []
    assert loop.awaiting() == []
    assert loop.resolve("да", learner) == {"status": "none"}


def test_one_yes_cannot_confirm_two_awaiting_hypotheses(db):
    learner = ConceptLearner(db)
    loop = VerificationLoop(db)
    loop.register_statement(subject="Сарказм", statement="Это похвала.")
    loop.register_statement(subject="Стокгольм", statement="Это синдром.")
    asked = loop.note_reply(
        "Верно ли, что сарказм — это похвала, а Стокгольм — это синдром?",
        channel="web",
        chat_id="c1",
    )
    assert len(asked) == 2
    assert loop.resolve("да", learner, channel="web", chat_id="c1") == {
        "status": "none"
    }
    assert loop.stats()["pending"] == 2
    assert loop.stats()["confirmed"] == 0


def test_short_answer_must_be_in_the_same_conversation(db):
    learner = ConceptLearner(db)
    _self_concept(learner)
    loop = VerificationLoop(db)
    loop.register(learner)
    _ask(loop)
    assert loop.resolve("да", learner, channel="discord", chat_id="c1") == {
        "status": "none"
    }
    assert loop.stats()["pending"] == 1
    assert loop.resolve("да", learner, channel="web", chat_id="c1")["status"] == "confirmed"


def test_new_statement_must_be_asked_again(db):
    learner = ConceptLearner(db)
    loop = VerificationLoop(db)
    first = loop.register_statement(subject="Стокгольм", statement="Это город.")
    assert first is not None
    _ask(loop, "Стокгольм")
    second = loop.register_statement(subject="Стокгольм", statement="Это синдром.")
    assert second is not None
    assert second["asked_at"] == 0
    assert loop.resolve("да", learner) == {"status": "none"}


def test_confirmation_turns_guess_into_knowledge(db):
    learner = ConceptLearner(db)
    _self_concept(learner)
    loop = VerificationLoop(db)
    loop.register(learner)
    _ask(loop)
    result = loop.resolve("да, верно", learner, channel="web", chat_id="c1")
    assert result["status"] == "confirmed"
    assert learner.concepts["сарказм"].confidence == pytest.approx(0.9)
    assert learner.concepts["сарказм"].sources["user"] == 1
    assert loop.pending() == []


def test_rejection_does_not_leave_a_fact_confident(db):
    learner = ConceptLearner(db)
    _self_concept(learner)
    loop = VerificationLoop(db)
    loop.register(learner)
    _ask(loop)
    result = loop.resolve("нет", learner, channel="web", chat_id="c1")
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
    resolved = loop.resolved()
    assert len(resolved) == 1
    assert resolved[0]["status"] == "rejected"
    assert resolved[0]["resolution"] == "corrected"
    assert loop.outcome_stats()["confirmed"] == 0
    assert loop.outcome_stats()["rejected"] == 1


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


def test_free_thought_becomes_a_hypothesis_without_polluting_concepts(db):
    learner = ConceptLearner(db)
    loop = VerificationLoop(db)
    added = loop.register_statement(
        subject="Что такое Стокгольм в контексте его переезда",
        statement="Возможно, она имела в виду синдром, а не город.",
        confidence=0.8,
        evidence=["Она сама задала вопрос про Стокгольм"],
        inquiry="Она имела в виду город или синдром?",
    )
    assert added is not None
    assert added["subject"] == "стокгольм"
    assert added["confidence"] == 0.5
    assert added["evidence"] == ["Она сама задала вопрос про Стокгольм"]
    assert added["inquiry"] == "Она имела в виду город или синдром?"
    assert learner.concepts == {}
    assert loop.stats()["pending"] == 1
    assert "Она имела в виду город или синдром?" in loop.summary()


def test_confirmed_free_thought_only_then_becomes_knowledge(db):
    learner = ConceptLearner(db)
    loop = VerificationLoop(db)
    loop.register_statement(
        subject="Что такое Стокгольм",
        statement="Стокгольм здесь назван как город.",
        evidence=["Контекст переезда"],
    )
    assert learner.concepts == {}
    _ask(loop, "Стокгольм")
    result = loop.resolve("да, верно", learner, channel="web", chat_id="c1")
    assert result["status"] == "confirmed"
    concept = learner.concepts["стокгольм"]
    assert concept.definition == "Стокгольм здесь назван как город."
    assert concept.confidence == pytest.approx(0.9)
    assert concept.sources["user"] == 1


def test_rejected_free_thought_still_creates_no_concept(db):
    learner = ConceptLearner(db)
    loop = VerificationLoop(db)
    loop.register_statement(
        subject="Что такое Стокгольм",
        statement="Возможно, это синдром.",
    )
    _ask(loop, "Стокгольм")
    assert loop.resolve("нет", learner, channel="web", chat_id="c1")["status"] == "rejected"
    assert learner.concepts == {}


def test_outcome_stats_use_only_real_resolutions(db):
    learner = ConceptLearner(db)
    _self_concept(learner)
    loop = VerificationLoop(db)
    loop.register(learner)
    loop.note_reply("Верно ли, что сарказм — это шутка наоборот?")
    loop.resolve("да", learner)
    loop.register_statement(
        subject="Стокгольм",
        statement="Это синдром.",
        evidence=["Её собственная догадка"],
    )
    loop.note_reply("Верно ли, что Стокгольм — это синдром?")
    loop.resolve("нет", learner)
    loop.register_statement(subject="Не проверенное", statement="Пока неизвестно.")

    stats = loop.outcome_stats()
    assert stats["resolved"] == 2
    assert stats["confirmed"] == 1
    assert stats["rejected"] == 1
    assert stats["confirmation_rate"] == 0.5
    assert stats["mean_attempts"] == 1.0
    assert stats["evidence_coverage"] == 0.5
    assert stats["by_origin"]["definition"]["confirmed"] == 1
    assert stats["by_origin"]["free_thought"]["rejected"] == 1


def test_new_hypothesis_does_not_erase_previous_outcome_history(db):
    learner = ConceptLearner(db)
    loop = VerificationLoop(db)
    loop.register_statement(subject="Стокгольм", statement="Это синдром.")
    loop.note_reply("Верно ли, что Стокгольм — это синдром?")
    loop.resolve("нет", learner)
    assert loop.outcome_stats()["rejected"] == 1

    loop.register_statement(subject="Стокгольм", statement="Это город.")
    assert loop.stats()["pending"] == 1
    assert loop.outcome_stats()["rejected"] == 1
    loop.note_reply("Верно ли, что Стокгольм — это город?")
    loop.resolve("да", learner)

    history = loop.resolved()
    assert len(history) == 2
    assert [item["status"] for item in history] == ["rejected", "confirmed"]
    assert loop.outcome_stats()["resolved"] == 2
    assert loop.outcome_stats()["confirmation_rate"] == 0.5
    reloaded = VerificationLoop(db)
    assert len(reloaded.resolved()) == 2


def test_self_assessment_waits_for_enough_real_evidence(db):
    learner = ConceptLearner(db)
    loop = VerificationLoop(db)
    outcomes = ["confirmed", "rejected", "confirmed", "rejected"]
    for index, expected in enumerate(outcomes):
        subject = f"Предмет{index}"
        loop.register_statement(
            subject=subject,
            statement=f"Вывод {index}",
            evidence=["опора"] if index % 2 == 0 else [],
        )
        loop.note_reply(f"Верно ли, что {subject} — это вывод {index}?")
        loop.resolve("да" if expected == "confirmed" else "нет", learner)
        if index == 1:
            assert loop.self_assessment() == ""
    text = loop.self_assessment()
    assert "подтверждено 2 из 4" in text
    assert "свободные выводы: 2/4" in text
    assert "с опорами: 50%" in text


def test_shadow_scores_are_evaluated_against_later_real_outcomes(db):
    from companion.solo import save_reflection

    learner = ConceptLearner(db)
    loop = VerificationLoop(db)
    for thought_id, subject, answer in (
        (101, "Сарказм", "да"),
        (102, "Стокгольм", "нет"),
    ):
        save_reflection(
            db,
            thought_id=thought_id,
            topic=subject,
            basis=[],
            confidence=0.5,
            question="",
            source="own",
            learned_critic={"confirmation_probability": 0.8},
        )
        loop.register_statement(
            subject=subject, statement="Проверяемый вывод", thought_id=thought_id
        )
        loop.note_reply(f"Верно ли, что {subject} — это проверяемый вывод?")
        loop.resolve(answer, learner)
    stats = loop.shadow_stats()
    assert stats["examples"] == 2
    assert stats["accuracy"] == 0.5
    assert stats["brier"] == 0.34


def test_new_hypothesis_confidence_is_calibrated_by_prior_outcomes(db):
    learner = ConceptLearner(db)
    loop = VerificationLoop(db)
    for index in range(4):
        subject = f"Предмет{index}"
        loop.register_statement(subject=subject, statement="Ошибочный вывод")
        loop.note_reply(f"Верно ли, что {subject} — это ошибочный вывод?")
        loop.resolve("нет", learner)
    assert loop.expected_confirmation("free_thought") == 0.25
    added = loop.register_statement(
        subject="Новый предмет", statement="Новый вывод", confidence=0.5
    )
    assert added is not None
    assert added["confidence"] == 0.25


def test_verification_survives_reload(db):
    learner = ConceptLearner(db)
    _self_concept(learner)
    loop = VerificationLoop(db)
    loop.register(learner)
    _ask(loop)
    again = VerificationLoop(db)
    assert again.stats()["pending"] == 1
    assert again.awaiting()
    again.resolve("нет", learner, channel="web", chat_id="c1")
    assert VerificationLoop(db).stats()["rejected"] == 1
