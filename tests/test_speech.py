"""План речи и диагностика соответствия состояния и реплики."""

from __future__ import annotations

from pathlib import Path

from companion.cognition.models import CognitiveState
from companion.cognition.speech import (
    SpeechPlan,
    build_plan,
    evaluate,
    log_fidelity,
    recent_reports,
)
from companion.db.db import connect, init_db


class _Appraisal:
    reason = "он задел важное"
    label = "обида"
    source = "heuristic"
    significance = 0.8


def test_plan_preserves_uncertainty_and_questions():
    state = CognitiveState()
    state.working_memory.unresolved = ["Что такое «Стокгольм»?"]
    plan = build_plan(
        user_text="Ты опять не пришла",
        appraisal=_Appraisal(),
        cognitive_state=state,
        action="answer",
    )
    assert plan.uncertainty > 0.0
    assert plan.questions
    rendered = plan.render()
    assert "не выдавай догадку за факт" in rendered
    assert "по частям" in rendered
    assert SpeechPlan.from_dict(plan.to_dict()).focus == plan.focus


def test_uncertain_reply_without_hedge_is_flagged():
    plan = SpeechPlan(intent="answer", focus="сложная мысль", uncertainty=0.6)
    report = evaluate(plan, "Я точно всё понимаю и всё знаю.")
    assert report.hedge_missing
    assert report.score < 1.0


def test_hedged_reply_is_not_flagged():
    plan = SpeechPlan(intent="answer", focus="сложная мысль", uncertainty=0.6)
    report = evaluate(plan, "Кажется, я понимаю, но не уверена.")
    assert not report.hedge_missing


def test_complex_input_compressed_to_generic_reply_is_flagged():
    plan = SpeechPlan(
        intent="answer",
        focus="он задел важное",
        evidence=("очень длинное сообщение " * 20,),
        uncertainty=0.1,
    )
    report = evaluate(plan, "Понятно.")
    assert report.compression
    assert report.score < 1.0


def test_empty_reply_has_zero_fidelity():
    plan = SpeechPlan(intent="answer", focus="что-то")
    report = evaluate(plan, "")
    assert report.empty
    assert report.score == 0.0


def test_natural_greeting_can_match_evidence_without_repeating_inner_focus():
    plan = SpeechPlan(
        intent="answer",
        focus="он заглянул",
        evidence=("Привет! Как ты себя чувствуешь сегодня?",),
    )
    report = evaluate(plan, "Привет. Сегодня спокойно. Что делаешь?")
    assert report.evidence_overlap >= 0.2
    assert report.topic_overlap == report.evidence_overlap
    assert not report.warnings


def test_unrelated_reply_does_not_pass_through_user_evidence():
    plan = SpeechPlan(
        intent="answer",
        focus="он заглянул",
        evidence=("Привет! Как ты себя чувствуешь сегодня?",),
    )
    report = evaluate(plan, "Совершенно посторонняя фраза.")
    assert report.topic_overlap == 0.0
    assert report.warnings


def test_unconfirmed_autobiographical_activities_are_flagged():
    plan = SpeechPlan(intent="answer", focus="приветствие")
    report = evaluate(
        plan,
        "День был занят. Читаю новости, листала видео и рисовала на холсте.",
    )
    assert report.unsupported_activity
    assert any("читаю" in warning for warning in report.warnings)
    assert any("рисовала" in warning for warning in report.warnings)
    assert report.score <= 0.5


def test_activity_journal_can_confirm_claims():
    plan = SpeechPlan(
        intent="answer",
        focus="новости",
        activities=("рисовала на холсте; читала новости",),
    )
    report = evaluate(plan, "Читала новости и рисовала на холсте.")
    assert not report.unsupported_activity
    assert not report.warnings


def test_ordinary_feeling_is_not_an_activity_claim():
    plan = SpeechPlan(intent="answer", focus="приветствие")
    report = evaluate(plan, "Я рада тебя видеть и хочу побольше узнать о твоём дне.")
    assert not report.unsupported_activity


def test_fidelity_is_logged(tmp_path: Path):
    conn = connect(tmp_path / "speech.db")
    init_db(conn)
    try:
        plan = SpeechPlan(intent="answer", focus="обида", uncertainty=0.5)
        report = log_fidelity(
            conn,
            plan=plan,
            reply="Кажется, я понимаю твою обиду.",
            channel="web",
            chat_id="c1",
        )
        assert report.score > 0.0
        items = recent_reports(conn)
        assert len(items) == 1
        assert items[0]["plan"]["focus"] == "обида"
        assert items[0]["report"]["score"] == report.score
    finally:
        conn.close()
