"""Shadow-дрейф личности: устойчивость, границы и отсутствие самоприменения."""

from __future__ import annotations

from pathlib import Path

import pytest

from companion.cognition.core import CognitiveCore
from companion.cognition.personality_drift import (
    latest,
    log_proposal,
    propose,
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
