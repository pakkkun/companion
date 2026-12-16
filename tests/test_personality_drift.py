"""Shadow-дрейф личности: устойчивость, границы и отсутствие самоприменения."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from companion.cognition.core import CognitiveCore
from companion.cognition.outcomes import DecisionRecord, log_decision
from companion.cognition.personality_drift import (
    DriftProposal,
    apply_canary,
    from_journal,
    latest,
    log_proposal,
    propose,
    review_canary,
)
from companion.config import load_config
from companion.db.db import connect, init_db


def _items(count: int = 16, *, late_reversal: bool = False) -> list[dict]:
    items: list[dict] = []
    for index in range(count):
        high = index % 2 == 0
        positive = high if not late_reversal or index < count // 2 else not high
        items.append(
            {
                "decision": {
                    "curiosity": 0.8 if high else 0.2,
                    "ts": float(index + 1),
                },
                "outcome": {"score": 0.6 if positive else -0.2},
            }
        )
    return items


def test_stable_effect_only_suggests_small_shadow_drift():
    proposal = propose(_items(), current=0.8, baseline=0.8)
    assert proposal is not None
    assert proposal.trait == "curiosity"
    assert proposal.delta == pytest.approx(0.025)
    assert proposal.delta > 0
    assert proposal.suggested <= 0.9
    assert proposal.evidence["early"]["effect"] > 0
    assert proposal.evidence["late"]["effect"] > 0
    assert proposal.to_dict()["mode"] == "shadow"


def test_not_enough_evidence_means_no_drift():
    assert propose(_items(6), current=0.8, baseline=0.8) is None


def test_effect_must_repeat_in_both_periods():
    assert propose(_items(late_reversal=True), current=0.8, baseline=0.8) is None


def test_drift_never_crosses_baseline_bounds():
    proposal = propose(_items(), current=0.89, baseline=0.8)
    assert proposal is not None
    assert proposal.suggested == 0.9
    assert propose(_items(), current=0.9, baseline=0.8) is None


def test_logging_proposal_does_not_change_personality(tmp_path: Path):
    conn = connect(tmp_path / "drift.db")
    init_db(conn)
    try:
        core = CognitiveCore(load_config().cognition)
        before = core.load(conn).personality.trait("curiosity")
        proposal = propose(_items(), current=before, baseline=before)
        assert proposal is not None
        log_proposal(conn, proposal)
        assert core.load(conn).personality.trait("curiosity") == before
        assert latest(conn)["mode"] == "shadow"
    finally:
        conn.close()


def test_evidence_independence_uses_full_journal_not_analysis_window(tmp_path: Path):
    conn = connect(tmp_path / "long_drift.db")
    init_db(conn)
    try:
        for index in range(201):
            high = index % 2 == 0
            recent = index >= 185
            curiosity = (0.8 if high else 0.2) if recent else 0.5
            score = (0.6 if high else -0.2) if recent else 0.0
            decision_id = log_decision(
                conn,
                DecisionRecord(
                    channel="web",
                    chat_id="c1",
                    user_text="опыт",
                    action="answer",
                    curiosity=curiosity,
                    ts=float(index + 1),
                ),
            )
            conn.execute(
                "INSERT INTO machine_observations(ts, kind, payload) "
                "VALUES (datetime('now'), 'outcome', ?)",
                (
                    json.dumps(
                        {"decision_id": decision_id, "score": score, "ts": index + 1}
                    ),
                ),
            )
        proposal = from_journal(conn, current=0.82, baseline=0.82, limit=16)
        assert proposal is not None
        assert proposal.evidence["decision_count"] == 201
    finally:
        conn.close()


def _three_proposals(conn, *, independent: bool = True) -> None:
    counts = (16, 20, 24) if independent else (16, 16, 16)
    for count in counts:
        log_proposal(
            conn,
            DriftProposal(
                trait="curiosity",
                current=0.8,
                suggested=0.825,
                confidence=0.75,
                reason="устойчивый эффект",
                evidence={"decision_count": count},
            ),
        )


def _outcomes(conn, scores: list[float]) -> None:
    for score in scores:
        decision_id = log_decision(
            conn,
            DecisionRecord(
                channel="web",
                chat_id="c1",
                user_text="опыт",
                action="answer",
                ts=time.time(),
            ),
        )
        conn.execute(
            "INSERT INTO machine_observations(ts, kind, payload) "
            "VALUES (datetime('now'), 'outcome', ?)",
            (json.dumps({"decision_id": decision_id, "score": score, "ts": time.time()}),),
        )


def test_canary_requires_explicit_permission(tmp_path: Path):
    conn = connect(tmp_path / "canary.db")
    init_db(conn)
    try:
        core = CognitiveCore(load_config().cognition)
        before = core.load(conn).personality.trait("curiosity")
        _three_proposals(conn)
        result = apply_canary(conn, core, baseline=before, enabled=False)
        assert not result["applied"]
        assert core.load(conn).personality.trait("curiosity") == before
    finally:
        conn.close()


def test_canary_rejects_repeated_evidence(tmp_path: Path):
    conn = connect(tmp_path / "canary.db")
    init_db(conn)
    try:
        core = CognitiveCore(load_config().cognition)
        before = core.load(conn).personality.trait("curiosity")
        _three_proposals(conn, independent=False)
        result = apply_canary(conn, core, baseline=before, enabled=True)
        assert not result["applied"]
        assert core.load(conn).personality.trait("curiosity") == before
    finally:
        conn.close()


def test_canary_applies_half_step_and_rolls_back_on_worse_outcomes(tmp_path: Path):
    conn = connect(tmp_path / "canary.db")
    init_db(conn)
    try:
        core = CognitiveCore(load_config().cognition)
        before = core.load(conn).personality.trait("curiosity")
        _three_proposals(conn)
        result = apply_canary(conn, core, baseline=before, enabled=True)
        assert result["applied"]
        assert core.load(conn).personality.trait("curiosity") == pytest.approx(before + 0.0125)
        assert not apply_canary(conn, core, baseline=before, enabled=True)["applied"]
        _outcomes(conn, [-0.5] * 8)
        reviewed = review_canary(conn, core)
        assert reviewed["degraded"]
        assert reviewed["canary"]["status"] == "rolled_back"
        assert core.load(conn).personality.trait("curiosity") == before
    finally:
        conn.close()


def test_canary_completes_without_rollback_when_outcomes_do_not_degrade(tmp_path: Path):
    conn = connect(tmp_path / "canary.db")
    init_db(conn)
    try:
        core = CognitiveCore(load_config().cognition)
        before = core.load(conn).personality.trait("curiosity")
        _three_proposals(conn)
        apply_canary(conn, core, baseline=before, enabled=True)
        _outcomes(conn, [0.2] * 8)
        reviewed = review_canary(conn, core)
        assert reviewed["reviewed"]
        assert not reviewed["degraded"]
        assert reviewed["canary"]["status"] == "completed"
        assert core.load(conn).personality.trait("curiosity") == pytest.approx(before + 0.0125)
    finally:
        conn.close()


def _loop(conn):
    from companion.autonomy.loop import AutonomyLoop

    loop = AutonomyLoop.__new__(AutonomyLoop)
    loop.conn = conn
    loop.config = load_config()
    return loop


async def test_autonomy_reviews_drift_only_after_new_outcomes(tmp_path: Path):
    conn = connect(tmp_path / "drift_tick.db")
    init_db(conn)
    try:
        loop = _loop(conn)
        assert not (await loop._maybe_personality_drift())["checked"]
        _outcomes(conn, [0.1] * 4)
        assert (await loop._maybe_personality_drift())["checked"]
        assert not (await loop._maybe_personality_drift())["checked"]
    finally:
        conn.close()


async def test_autonomy_rolls_back_canary_without_cli(tmp_path: Path):
    conn = connect(tmp_path / "drift_tick.db")
    init_db(conn)
    try:
        core = CognitiveCore(load_config().cognition)
        before = core.load(conn).personality.trait("curiosity")
        _three_proposals(conn)
        apply_canary(conn, core, baseline=before, enabled=True)
        _outcomes(conn, [-0.5] * 8)
        result = await _loop(conn)._maybe_personality_drift()
        assert result["checked"]
        assert result["reviewed"]["degraded"]
        assert core.load(conn).personality.trait("curiosity") == before
    finally:
        conn.close()
