"""Shadow-советник политики: оценка вариантов без смены поведения."""

from __future__ import annotations

import json
from pathlib import Path

from companion.cognition.consequences import ConsequenceModel, metrics_path
from companion.cognition.outcomes import DecisionRecord, log_decision
from companion.cognition.policy import PolicyAdvisor
from companion.db.db import connect, init_db


def _artifact(path: Path, *, improved: bool = True) -> None:
    model = ConsequenceModel()
    decisions = [
        {"action": "answer", "trust": 0.6},
        {"action": "silent", "trust": 0.6},
    ]
    model.fit(decisions * 12, [0.7, -0.4] * 12)
    model.save(path)
    metrics_path(path).write_text(
        json.dumps({"improved": improved}, ensure_ascii=False), encoding="utf-8"
    )


def test_advisor_recommends_better_action_without_overriding_current(tmp_path: Path):
    path = tmp_path / "consequences.json"
    _artifact(path)
    advisor = PolicyAdvisor(path)
    features = {"trust": 0.6, "curiosity": 0.5, "energy": 0.7}
    original = dict(features)
    advice = advisor.advise(features, current_action="silent")
    assert advice is not None
    assert advice.current_action == "silent"
    assert advice.recommended_action == "answer"
    assert advice.mode == "shadow"
    assert features == original
    assert {item.action for item in advice.candidates} == {"answer", "ask", "silent"}
    payload = advice.to_dict()
    assert payload["candidates"]
    assert payload["recommended_action"] == "answer"


def test_advisor_is_silent_without_artifact(tmp_path: Path):
    advisor = PolicyAdvisor(tmp_path / "missing.json")
    assert advisor.advise({"action": "answer"}) is None


def test_advisor_rejects_model_that_did_not_improve(tmp_path: Path):
    path = tmp_path / "consequences.json"
    _artifact(path, improved=False)
    advisor = PolicyAdvisor(path)
    assert advisor.advise({"trust": 0.6}) is None


def test_policy_counterfactuals_are_saved_with_decision(tmp_path: Path):
    conn = connect(tmp_path / "policy.db")
    init_db(conn)
    try:
        advice = {
            "mode": "shadow",
            "current_action": "silent",
            "recommended_action": "answer",
            "candidates": [{"action": "answer", "expected": 0.7}],
        }
        decision_id = log_decision(
            conn,
            DecisionRecord(
                channel="web",
                chat_id="c1",
                user_text="как ты?",
                action="silent",
                policy=advice,
            ),
        )
        payload = json.loads(
            conn.execute(
                "SELECT payload FROM machine_observations WHERE id = ?",
                (decision_id,),
            ).fetchone()["payload"]
        )
        assert payload["policy"]["mode"] == "shadow"
        assert payload["policy"]["recommended_action"] == "answer"
    finally:
        conn.close()
