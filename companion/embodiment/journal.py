"""Append-only опыт симуляции: сырьё отдельно от его интерпретации."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict, dataclass
from typing import Any

from ..cognition.outcomes import DecisionRecord, log_decision
from .contracts import BodyAction, Observation, StepResult
from .policy import PolicyDecision

SENSOR_KIND = "sim.sensor.raw"
OUTCOME_KIND = "sim.outcome.raw"
APPRAISAL_KIND = "sim.outcome.appraisal"


@dataclass(frozen=True)
class Appraisal:
    raw_outcome_id: int
    algorithm_version: str
    homeostatic_score: float
    significance: float
    valence: float
    arousal: float
    label: str
    pad_deltas: tuple[float, float, float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ExperienceJournal:
    """Единственный источник истины; Markdown позже будет лишь проекцией."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn

    def _insert(self, kind: str, payload: dict[str, Any]) -> int:
        cursor = self.conn.execute(
            "INSERT INTO machine_observations(ts, kind, payload) "
            "VALUES (datetime('now'), ?, ?)",
            (kind, json.dumps(payload, ensure_ascii=False)),
        )
        return int(cursor.lastrowid or 0)

    def append_sensor(self, frame: Observation) -> int:
        return self._insert(SENSOR_KIND, {"frame": frame.to_dict()})

    def append_decision(
        self,
        *,
        sensor_id: int,
        frame: Observation,
        decision: PolicyDecision,
        shadow: dict[str, Any] | None,
    ) -> int:
        policy = {
            "command": decision.command.to_dict(),
            "baseline_scores": decision.baseline_scores,
            "policy_version": decision.policy_version,
            "control_mode": decision.control_mode,
            "shadow": shadow or {},
        }
        signature = next(
            (
                item.kind
                for item in frame.visible
                if item.entity_id == decision.command.entity_id
            ),
            "",
        )
        return log_decision(
            self.conn,
            DecisionRecord(
                channel="simulation",
                chat_id=f"{frame.world_id}:{frame.episode_id}",
                user_text=f"sensor:{sensor_id}",
                action=decision.command.verb,
                reason=";".join(decision.reason_codes),
                confidence=decision.confidence,
                label=signature,
                energy=frame.energy,
                curiosity=0.0,
                ts=frame.sim_time,
                policy=policy,
            ),
        )

    def append_raw(
        self,
        *,
        sensor_id: int,
        decision_id: int,
        before: Observation,
        action: BodyAction,
        result: StepResult,
    ) -> int:
        # Здесь нет score, эмоции и оценки «хорошо/плохо»: только физический исход.
        payload = {
            "sensor_id": sensor_id,
            "decision_id": decision_id,
            "before": before.to_dict(),
            "action": action.to_dict(),
            "after": result.observation.to_dict(),
            "accepted": result.accepted,
            "reason": result.reason,
            "events": [event.to_dict() for event in result.events],
        }
        return self._insert(OUTCOME_KIND, payload)

    def append_appraisal(self, appraisal: Appraisal) -> int:
        return self._insert(APPRAISAL_KIND, appraisal.to_dict())

    def append_prediction(
        self,
        *,
        raw_outcome_id: int,
        shadow: dict[str, Any] | None,
        actual: float,
    ) -> int:
        prediction = (shadow or {}).get("prediction") or {}
        if not prediction:
            return 0
        expected = float(prediction["expected"])
        return self._insert(
            "sim.learning.prediction",
            {
                "raw_outcome_id": raw_outcome_id,
                "shadow_id": int(prediction["shadow_id"]),
                "key": str(prediction["key"]),
                "expected": expected,
                "actual": float(actual),
                "error": round(expected - actual, 6),
                "absolute_error": round(abs(expected - actual), 6),
                "uncertainty": float(prediction["uncertainty"]),
                "post_live": True,
                "promotion_allowed": False,
            },
        )

    def chain(self, raw_outcome_id: int) -> dict[str, Any]:
        raw = self._payload(OUTCOME_KIND, raw_outcome_id)
        decision = self._payload("decision", int(raw["decision_id"]))
        sensor = self._payload(SENSOR_KIND, int(raw["sensor_id"]))
        row = self.conn.execute(
            "SELECT id, payload FROM machine_observations WHERE kind = ? "
            "AND json_extract(payload, '$.raw_outcome_id') = ?",
            (APPRAISAL_KIND, raw_outcome_id),
        ).fetchone()
        if row is None:
            raise KeyError("для исхода ещё нет интерпретации")
        return {
            "raw_outcome_id": raw_outcome_id,
            "raw": raw,
            "decision_id": int(raw["decision_id"]),
            "decision": decision,
            "sensor_id": int(raw["sensor_id"]),
            "sensor": sensor,
            "appraisal_id": int(row["id"]),
            "appraisal": json.loads(row["payload"]),
        }

    def _payload(self, kind: str, record_id: int) -> dict[str, Any]:
        row = self.conn.execute(
            "SELECT payload FROM machine_observations WHERE id = ? AND kind = ?",
            (record_id, kind),
        ).fetchone()
        if row is None:
            raise KeyError(f"запись {kind}/{record_id} не найдена")
        return json.loads(row["payload"])

    def training_pairs(
        self, *, limit: int = 5000, after_raw_id: int = 0
    ) -> list[dict[str, Any]]:
        """Фактические исходы с версией интерпретации, без контрфактик."""
        rows = self.conn.execute(
            "SELECT r.id, r.payload, p.id, p.payload, d.id, d.payload "
            "FROM machine_observations r "
            "JOIN machine_observations p ON json_extract(p.payload, '$.raw_outcome_id') = r.id "
            "AND p.kind = ? "
            "JOIN machine_observations d ON d.id = json_extract(r.payload, '$.decision_id') "
            "AND d.kind = 'decision' WHERE r.kind = ? AND r.id > ? "
            "ORDER BY r.id DESC LIMIT ?",
            (APPRAISAL_KIND, OUTCOME_KIND, max(0, int(after_raw_id)), max(1, int(limit))),
        ).fetchall()
        items: list[dict[str, Any]] = []
        for row in rows:
            try:
                raw = json.loads(row[1])
                interpretation = json.loads(row[3])
                decision = json.loads(row[5])
                decision["id"] = int(row[4])
                items.append(
                    {
                        "decision": decision,
                        "outcome": {
                            "score": float(interpretation["homeostatic_score"]),
                            "accepted": bool(raw["accepted"]),
                        },
                        "raw_outcome_id": int(row[0]),
                        "appraisal_id": int(row[2]),
                        "algorithm_version": str(interpretation["algorithm_version"]),
                    }
                )
            except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                continue
        items.sort(key=lambda item: item["raw_outcome_id"])
        return items

    def recall(self, frame: Observation, *, limit: int = 8) -> list[dict[str, Any]]:
        """Найти прошлые исходы по видимым сигнатурам, без текстового смысла."""
        signatures = {item.kind for item in frame.visible}
        rows = self.conn.execute(
            "SELECT id, payload FROM machine_observations WHERE kind = ? "
            "ORDER BY id DESC LIMIT 200",
            (OUTCOME_KIND,),
        ).fetchall()
        found: list[dict[str, Any]] = []
        for row in rows:
            try:
                payload = json.loads(row["payload"])
                before = payload["before"]
                past_signatures = {
                    str(item["kind"]) for item in before.get("visible") or []
                }
            except (KeyError, TypeError, json.JSONDecodeError):
                continue
            if signatures & past_signatures:
                found.append({"raw_outcome_id": int(row["id"]), **payload})
            if len(found) >= max(1, int(limit)):
                break
        return found


__all__ = [
    "APPRAISAL_KIND",
    "Appraisal",
    "ExperienceJournal",
    "OUTCOME_KIND",
    "SENSOR_KIND",
]
