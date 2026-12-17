"""Shadow world model: прогноз по проверенным схемам без права управлять."""

from __future__ import annotations

import json
import math
import sqlite3
from typing import Any

from ..cognition.consolidation import _bucket
from .contracts import BodyAction, Observation
from .learning import SHADOW_KIND
from .policy import PolicyDecision

PREDICTION_KIND = "sim.learning.prediction"


class SchemaWorldModel:
    """Только последняя принятая shadow-версия; активная политика её не видит."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn

    def _latest(self) -> tuple[int, dict[str, dict[str, Any]]]:
        row = self.conn.execute(
            "SELECT id, payload FROM machine_observations WHERE kind = ? "
            "ORDER BY id DESC LIMIT 1",
            (SHADOW_KIND,),
        ).fetchone()
        if row is None:
            return 0, {}
        try:
            payload = json.loads(row["payload"])
            schemas = {
                str(item["key"]): item for item in payload.get("accepted") or []
            }
        except (KeyError, TypeError, json.JSONDecodeError):
            return 0, {}
        return int(row["id"]), schemas

    def predict(self, frame: Observation, command: BodyAction) -> dict[str, Any]:
        shadow_id, schemas = self._latest()
        signature = next(
            (item.kind for item in frame.visible if item.entity_id == command.entity_id),
            "",
        )
        key = f"{command.verb}|{signature}|energy={_bucket(frame.energy)}"
        schema = schemas.get(key)
        if schema is None:
            return {}
        support = max(1, int(schema.get("support") or 1))
        return {
            "key": key,
            "expected": float(schema["expected"]),
            "uncertainty": round(1.0 / math.sqrt(support), 4),
            "shadow_id": shadow_id,
        }

    def advise(
        self, frame: Observation, decision: PolicyDecision
    ) -> dict[str, Any]:
        prediction = self.predict(frame, decision.command)
        result: dict[str, Any] = {"mode": "shadow"}
        if prediction:
            result["prediction"] = prediction
        return result


def prediction_metrics(
    conn: sqlite3.Connection, *, after_raw_id: int = 0
) -> dict[str, Any]:
    rows = conn.execute(
        "SELECT payload FROM machine_observations WHERE kind = ? "
        "AND json_extract(payload, '$.raw_outcome_id') > ? ORDER BY id",
        (PREDICTION_KIND, max(0, int(after_raw_id))),
    ).fetchall()
    errors: list[float] = []
    signed: list[float] = []
    actuals: list[float] = []
    for row in rows:
        try:
            payload = json.loads(row["payload"])
            errors.append(float(payload["absolute_error"]))
            signed.append(float(payload["error"]))
            actuals.append(float(payload["actual"]))
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            continue
    if not errors:
        return {"examples": 0, "mae": 0.0, "baseline_mae": 0.0, "improved": False}
    baseline = sum(actuals) / len(actuals)
    baseline_mae = sum(abs(actual - baseline) for actual in actuals) / len(actuals)
    mae = sum(errors) / len(errors)
    return {
        "examples": len(errors),
        "mae": round(mae, 6),
        "baseline_mae": round(baseline_mae, 6),
        "mean_error": round(sum(signed) / len(signed), 6),
        "improved": mae < baseline_mae,
        "promotion_allowed": False,
    }


__all__ = ["PREDICTION_KIND", "SchemaWorldModel", "prediction_metrics"]
