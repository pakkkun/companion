"""Post-live оценка shadow world model на новых физических исходах."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from companion.cognition.core import CognitiveCore
from companion.config import load_config
from companion.db.db import connect, init_db
from companion.embodiment import BodyAction, SimpleWorld
from companion.embodiment.learning import SHADOW_KIND
from companion.embodiment.policy import PolicyDecision
from companion.embodiment.runtime import SimulationRuntime
from companion.embodiment.world_model import (
    PREDICTION_KIND,
    SchemaWorldModel,
    prediction_metrics,
)


@pytest.fixture()
def conn(tmp_path: Path):
    connection = connect(tmp_path / "world_model.db")
    init_db(connection)
    yield connection
    connection.close()


def _schema(conn, key="consume|cyan_prism|energy=high", expected=0.3) -> int:
    payload = {
        "mode": "shadow",
        "promotion_allowed": False,
        "accepted": [
            {
                "key": key,
                "action": "consume",
                "label": "cyan_prism",
                "bucket_name": "energy",
                "bucket_value": "high",
                "expected": expected,
                "support": 9,
                "evidence": [],
            }
        ],
    }
    cursor = conn.execute(
        "INSERT INTO machine_observations(ts, kind, payload) "
        "VALUES (datetime('now'), ?, ?)",
        (SHADOW_KIND, json.dumps(payload, ensure_ascii=False)),
    )
    return int(cursor.lastrowid or 0)


def test_prediction_requires_exact_observed_context(conn):
    shadow_id = _schema(conn)
    model = SchemaWorldModel(conn)
    frame = SimpleWorld().observe()
    prediction = model.predict(frame, BodyAction("consume", entity_id="entity-a"))
    assert prediction["expected"] == 0.3
    assert prediction["shadow_id"] == shadow_id
    assert prediction["uncertainty"] > 0.0
    assert model.predict(frame, BodyAction("consume", entity_id="entity-b")) == {}


def test_post_live_error_is_logged_without_changing_command(conn):
    _schema(conn)
    model = SchemaWorldModel(conn)

    class ConsumePolicy:
        def decide(self, frame, cognitive, recalled):
            return PolicyDecision(
                command=BodyAction("consume", entity_id="entity-a"),
                baseline_scores={"consume": 1.0},
                reason_codes=("test_need",),
                confidence=1.0,
            )

    runtime = SimulationRuntime(
        conn,
        SimpleWorld(),
        ConsumePolicy(),
        CognitiveCore(load_config().cognition),
        shadow_advisor=model.advise,
    )
    step = runtime.step()
    assert step.decision.command.verb == "consume"
    assert not step.result.accepted
    assert step.prediction_id > 0
    payload = json.loads(
        conn.execute(
            "SELECT payload FROM machine_observations WHERE id = ? AND kind = ?",
            (step.prediction_id, PREDICTION_KIND),
        ).fetchone()["payload"]
    )
    assert payload["raw_outcome_id"] == step.raw_outcome_id
    assert payload["expected"] == 0.3
    assert payload["actual"] < 0.0
    assert payload["absolute_error"] > 0.3
    assert payload["post_live"] is True
    assert payload["promotion_allowed"] is False
    metrics = prediction_metrics(conn)
    assert metrics["examples"] == 1
    assert metrics["improved"] is False
    assert prediction_metrics(conn, after_raw_id=step.raw_outcome_id)["examples"] == 0


def test_unknown_context_abstains_instead_of_guessing(conn):
    _schema(conn, key="lift|violet_prism|energy=low")
    model = SchemaWorldModel(conn)

    class ConsumePolicy:
        def decide(self, frame, cognitive, recalled):
            return PolicyDecision(BodyAction("rest"), {"rest": 1.0}, ("test",), 1.0)

    step = SimulationRuntime(
        conn,
        SimpleWorld(),
        ConsumePolicy(),
        CognitiveCore(load_config().cognition),
        shadow_advisor=model.advise,
    ).step()
    assert step.prediction_id == 0
    assert prediction_metrics(conn)["examples"] == 0
