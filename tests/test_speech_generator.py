"""Базовый генератор речи: retrieval, адаптация, fallback, shadow-журнал."""

from __future__ import annotations

import json
from pathlib import Path

from companion.cognition.speech import SpeechPlan, evaluate, log_fidelity
from companion.cognition.speech_generator import (
    BasicSpeechGenerator,
    log_generation,
    shadow_metrics,
)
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
