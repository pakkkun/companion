"""Исполнительный контроль: типизированное поведение без LLM."""

from __future__ import annotations

import pytest

from companion.cognition.executive import (
    ACTION_ACT,
    ACTION_ANSWER,
    ACTION_ASK,
    ACTION_DEFER,
    ACTION_REMEMBER,
    ACTION_SILENT,
    ExecutiveController,
)
from companion.cognition.models import CognitiveState
from companion.config import load_config
from companion.emotions.appraisal import Appraisal

REPO_ROOT = load_config().root


def _appraisal(source: str = "fast", significance: float = 0.2) -> Appraisal:
    return Appraisal(
        deltas=(0.0, 0.0, 0.0),
        label="спокойно",
        significance=significance,
        reason="обычное сообщение",
        source=source,
    )


def _controller() -> ExecutiveController:
    return ExecutiveController(load_config(REPO_ROOT).cognition)


def _state(**traits: float) -> CognitiveState:
    state = CognitiveState()
    state.personality.traits.update(traits)
    return state


def test_private_message_is_always_answered():
    decision = _controller().decide(
        "привет",
        appraisal=_appraisal(),
        cognitive_state=_state(),
        may_silence=False,
    )
    assert decision.action == ACTION_ANSWER
    assert decision.uses_llm


def test_explicit_request_becomes_an_action():
    decision = _controller().decide(
        "открой файл с заметками",
        appraisal=_appraisal(),
        cognitive_state=_state(),
        may_silence=False,
    )
    assert decision.action == ACTION_ACT
    assert decision.confidence >= 0.7


def test_vague_request_becomes_a_clarifying_question():
    decision = _controller().decide(
        "сделай это",
        appraisal=_appraisal(),
        cognitive_state=_state(),
        may_silence=False,
    )
    assert decision.action == ACTION_ASK


def test_direct_memory_request_is_remembered():
    decision = _controller().decide(
        "запомни, что я люблю крепкий кофе",
        appraisal=_appraisal(),
        cognitive_state=_state(),
        may_silence=False,
    )
    assert decision.action == ACTION_REMEMBER
    assert not decision.uses_llm


def test_group_chatter_can_be_ignored_without_the_model():
    decision = _controller().decide(
        "ага",
        appraisal=_appraisal(),
        cognitive_state=_state(),
        may_silence=True,
    )
    assert decision.action == ACTION_SILENT
    assert not decision.uses_llm


def test_being_addressed_means_answering():
    decision = _controller().decide(
        "привет",
        appraisal=_appraisal(),
        cognitive_state=_state(),
        may_silence=True,
        addressed=True,
    )
    assert decision.action == ACTION_ANSWER


def test_ambiguous_message_is_deferred_to_the_model():
    decision = _controller().decide(
        "мне сегодня очень тяжело",
        appraisal=_appraisal(source="model", significance=0.6),
        cognitive_state=_state(),
        may_silence=False,
    )
    assert decision.action == ACTION_DEFER


def test_personality_changes_whether_she_enters_group_chatter():
    config = load_config(REPO_ROOT).cognition
    controller = ExecutiveController(config)
    anxious = _state(warmth=0.9, attachment_anxiety=0.9, autonomy=0.1)
    assert (
        controller.decide(
            "ага",
            appraisal=_appraisal(),
            cognitive_state=anxious,
            may_silence=True,
        ).action
        != ACTION_SILENT
    )


def test_low_energy_lowers_confidence_in_an_action():
    config = load_config(REPO_ROOT).cognition
    controller = ExecutiveController(config)
    state = _state(assertiveness=0.5)
    state.affect.energy = 0.05
    tired = controller.decide(
        "открой файл",
        appraisal=_appraisal(),
        cognitive_state=state,
        may_silence=False,
    )
    assert tired.action == ACTION_ACT
    assert tired.confidence < 0.9


class _NoCallRouter:
    """Ни одна роль не должна быть вызвана: решение уже принято."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def role_timeout_seconds(self, role: str) -> float:
        return 5.0

    def supports_vision(self, role: str, *, personal: bool = True) -> bool:
        return True

    def in_slow_lane(self, threshold_ms: int) -> bool:
        return False

    def last_call(self, role: str):
        return None

    def chain(self, *args, **kwargs):
        return []

    async def structured(self, role: str, *args, **kwargs):
        self.calls.append(role)
        raise AssertionError("модель не должна вызываться")

    async def stream(self, role: str, *args, **kwargs):
        self.calls.append(role)
        raise AssertionError("модель не должна вызываться")
        yield  # pragma: no cover


@pytest.mark.asyncio()
async def test_group_noise_does_not_reach_the_model(tmp_path):
    from dataclasses import replace

    from companion.core.bus import DialogueStream
    from companion.db.db import connect, init_db
    from companion.dialogue import Dialogue

    conn = connect(tmp_path / "executive.db")
    init_db(conn)
    try:
        base = load_config(REPO_ROOT)
        config = replace(base, solo=replace(base.solo, think_before_reply=False))
        router = _NoCallRouter()
        dialogue = Dialogue(config, conn, router)
        stream = DialogueStream()
        await dialogue.handle(
            "discord",
            "group",
            "ага",
            stream,
            author_id="someone",
            may_silence=True,
        )
        assert router.calls == []
        assert stream.final_text == ""
    finally:
        conn.close()
