"""Базовый генератор речи: retrieval, адаптация, fallback, shadow-журнал."""

from __future__ import annotations

import json
from pathlib import Path

from companion.cognition.concepts import ConceptLearner
from companion.cognition.outcomes import DecisionRecord, log_decision
from companion.cognition.speech import SpeechPlan, evaluate, log_fidelity
from companion.cognition.speech_generator import (
    BasicSpeechGenerator,
    SpeechCandidate,
    log_generation,
    shadow_metrics,
    verified_shadow_metrics,
)
from companion.cognition.verification import VerificationLoop
from companion.db.db import connect, init_db


def test_generator_uses_own_successful_reply(tmp_path: Path):
    conn = connect(tmp_path / "generator.db")
    init_db(conn)
    try:
        log_fidelity(
            conn,
            plan=SpeechPlan(intent="answer", focus="обида", uncertainty=0.5),
            reply="Кажется, обида есть, но я хочу понять тебя.",
        )
        generator = BasicSpeechGenerator(conn)
        candidates = generator.generate(
            SpeechPlan(intent="answer", focus="обида", uncertainty=0.5)
        )
        assert candidates
        assert candidates[0].source == "retrieval"
        assert "хочу понять" in candidates[0].text
    finally:
        conn.close()


def test_generator_adds_hedge_to_borrowed_reply(tmp_path: Path):
    conn = connect(tmp_path / "generator.db")
    init_db(conn)
    try:
        log_fidelity(
            conn,
            plan=SpeechPlan(intent="answer", focus="обида", uncertainty=0.1),
            reply="Обида есть, но я хочу понять тебя.",
        )
        candidates = BasicSpeechGenerator(conn).generate(
            SpeechPlan(intent="answer", focus="обида", uncertainty=0.6)
        )
        assert any(item.text.startswith("Кажется,") for item in candidates)
    finally:
        conn.close()


def test_generator_falls_back_honestly_without_experience(tmp_path: Path):
    conn = connect(tmp_path / "generator.db")
    init_db(conn)
    try:
        candidates = BasicSpeechGenerator(conn).generate(
            SpeechPlan(intent="answer", focus="", uncertainty=0.7)
        )
        assert len(candidates) == 1
        assert candidates[0].source == "fallback"
        assert "не уверена" in candidates[0].text
    finally:
        conn.close()


def test_generator_does_not_speak_for_silent_action(tmp_path: Path):
    conn = connect(tmp_path / "generator.db")
    init_db(conn)
    try:
        assert BasicSpeechGenerator(conn).generate(SpeechPlan(intent="silent", focus="")) == []
    finally:
        conn.close()


def test_human_outcome_applies_only_to_the_exact_delivered_candidate(tmp_path: Path):
    conn = connect(tmp_path / "generator.db")
    init_db(conn)
    try:
        learner = ConceptLearner(conn)
        learner.teach("Сарказм", "шутка наоборот", source="self", confidence=0.5)
        verification = VerificationLoop(conn)
        verification.register(learner)
        question = "Верно ли, что сарказм — это шутка наоборот?"
        plan = SpeechPlan(intent="answer", focus="сарказм")
        candidates = [SpeechCandidate(question, "retrieval", 0.8)]
        decision_id = log_decision(
            conn,
            DecisionRecord(
                channel="web",
                chat_id="c1",
                user_text="расскажи",
                action="answer",
                reply=question,
            ),
        )
        log_generation(
            conn,
            plan=plan,
            candidates=candidates,
            channel="web",
            chat_id="c1",
            actual_reply=question,
            decision_id=decision_id,
        )
        verification.note_reply(
            question, channel="web", chat_id="c1", decision_id=decision_id
        )
        assert verification.resolve("да", learner, channel="web", chat_id="c1")[
            "status"
        ] == "confirmed"

        # Другой фактический ответ не наследует реакцию на вопрос: это была бы
        # контрфактическая метка невысказанному кандидату.
        other_decision = log_decision(
            conn,
            DecisionRecord(
                channel="web",
                chat_id="c1",
                user_text="расскажи ещё",
                action="answer",
                reply="Другой ответ.",
            ),
        )
        log_generation(
            conn,
            plan=plan,
            candidates=candidates,
            channel="web",
            chat_id="c1",
            actual_reply="Другой ответ.",
            decision_id=other_decision,
        )
        metrics = verified_shadow_metrics(conn)
        assert metrics["shadow_turns"] == 2
        assert metrics["exact_delivered"] == 1
        assert metrics["verified"] == 1
        assert metrics["confirmed"] == 1
        assert metrics["rejected"] == 0
        assert metrics["coverage"] == 1.0
        assert metrics["confirmed_fidelity"] == 1.0
        assert metrics["promotion_allowed"] is False
    finally:
        conn.close()


def test_learned_score_cannot_override_unsupported_activity_guard(tmp_path: Path):
    conn = connect(tmp_path / "generator.db")
    init_db(conn)
    try:
        class OverconfidentModel:
            def predict(self, plan, text):
                return 1.0, 0.0

        generator = BasicSpeechGenerator(conn)
        generator._quality = OverconfidentModel()
        generator._quality_loaded = True
        plan = SpeechPlan(intent="answer", focus="рисование")
        reply = "Я рисовала весь день."
        assert generator._score(plan, reply) <= evaluate(plan, reply).score
    finally:
        conn.close()


def test_generation_is_written_as_shadow_candidates(tmp_path: Path):
    conn = connect(tmp_path / "generator.db")
    init_db(conn)
    try:
        plan = SpeechPlan(intent="answer", focus="обида", uncertainty=0.6)
        candidates = BasicSpeechGenerator(conn).generate(plan)
        actual = "Кажется, я понимаю твою обиду и хочу разобраться."
        log_generation(conn, plan=plan, candidates=candidates, actual_reply=actual)
        payload = json.loads(
            conn.execute(
                "SELECT payload FROM machine_observations WHERE kind = 'speech_candidate'"
            ).fetchone()["payload"]
        )
        assert payload["mode"] == "shadow"
        assert payload["candidates"]
        assert payload["plan"]["focus"] == "обида"
        evaluation = payload["shadow_evaluation"]
        assert evaluation["basis"] == "same_plan_fidelity"
        assert evaluation["actual_fidelity"] > evaluation["candidate_fidelity"]
        assert evaluation["promotion_allowed"] is False
        metrics = shadow_metrics(conn)
        assert metrics["comparisons"] == 1
        assert metrics["candidate_losses"] == 1
        assert metrics["mean_delta"] < 0.0
        assert metrics["diagnostic_only"] is True
    finally:
        conn.close()
