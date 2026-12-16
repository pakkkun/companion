"""Shadow-дрейф личности: предложения из исходов, не самопереписывание.

Первый измеримый кандидат — curiosity: её значение уже сохраняется в каждом
DecisionRecord. Если исходы при высокой и низкой любопытстве устойчиво различны
на ранней и поздней половинах опыта, можно предложить маленький дрейф.

Это наблюдательная корреляция, а не доказательство причинности. Поэтому модуль
только пишет `personality_drift_shadow`; Personality Kernel не изменяется.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

from .outcomes import pairs

DRIFT_KIND = "personality_drift_shadow"


@dataclass(frozen=True)
class DriftProposal:
    trait: str
    current: float
    suggested: float
    confidence: float
    reason: str
    evidence: dict[str, Any]

    @property
    def delta(self) -> float:
        return self.suggested - self.current

    def to_dict(self) -> dict[str, Any]:
        return {
            "trait": self.trait,
            "current": round(self.current, 4),
            "suggested": round(self.suggested, 4),
            "delta": round(self.delta, 4),
            "confidence": round(self.confidence, 3),
            "reason": self.reason,
            "evidence": self.evidence,
            "mode": "shadow",
            "ts": time.time(),
        }


def _curiosity_effect(items: list[dict[str, Any]], *, minimum: int) -> dict[str, Any] | None:
    high = [
        float(item["outcome"].get("score") or 0.0)
        for item in items
        if float(item["decision"].get("curiosity") or 0.0) >= 0.65
    ]
    low = [
        float(item["outcome"].get("score") or 0.0)
        for item in items
        if float(item["decision"].get("curiosity") or 0.0) <= 0.4
    ]
    if len(high) < minimum or len(low) < minimum:
        return None
    high_mean = sum(high) / len(high)
    low_mean = sum(low) / len(low)
    return {
        "high_n": len(high),
        "low_n": len(low),
        "high_mean": round(high_mean, 4),
        "low_mean": round(low_mean, 4),
        "effect": high_mean - low_mean,
    }


def propose(
    items: list[dict[str, Any]],
    *,
    current: float,
    baseline: float,
) -> DriftProposal | None:
    """Предложить дрейф curiosity только при устойчивом эффекте в двух периодах."""
    ordered = sorted(items, key=lambda item: float(item["decision"].get("ts") or 0.0))
    overall = _curiosity_effect(ordered, minimum=4)
    if overall is None:
        return None
    middle = len(ordered) // 2
    early = _curiosity_effect(ordered[:middle], minimum=2)
    late = _curiosity_effect(ordered[middle:], minimum=2)
    if early is None or late is None:
        return None
    effect = float(overall["effect"])
    if abs(effect) < 0.1 or early["effect"] * late["effect"] <= 0:
        return None
    if early["effect"] * effect <= 0 or late["effect"] * effect <= 0:
        return None
    # Не больше 0.025 за одно предложение и не дальше 0.1 от исходной черты.
    raw_delta = max(-0.025, min(0.025, effect * 0.05))
    lower = max(0.0, baseline - 0.1)
    upper = min(1.0, baseline + 0.1)
    suggested = max(lower, min(upper, current + raw_delta))
    if abs(suggested - current) < 0.001:
        return None
    smallest_group = min(int(overall["high_n"]), int(overall["low_n"]))
    confidence = min(0.8, 0.25 + 0.05 * smallest_group + 0.1)
    evidence = {
        "overall": overall,
        "early": early,
        "late": late,
        "baseline_bounds": [round(lower, 3), round(upper, 3)],
        "causality": "observational_only",
    }
    return DriftProposal(
        trait="curiosity",
        current=current,
        suggested=suggested,
        confidence=confidence,
        reason=(
            "При высокой любопытстве исходы устойчиво "
            + ("лучше" if effect > 0 else "хуже")
            + ", чем при низкой, в обоих периодах"
        ),
        evidence=evidence,
    )


def from_journal(
    conn: Any, *, current: float, baseline: float, limit: int = 200
) -> DriftProposal | None:
    return propose(pairs(conn, limit=limit), current=current, baseline=baseline)


def log_proposal(conn: Any, proposal: DriftProposal) -> int:
    """Записать shadow-предложение, не трогая текущее состояние личности."""
    cursor = conn.execute(
        "INSERT INTO machine_observations(ts, kind, payload) "
        "VALUES (datetime('now'), ?, ?)",
        (DRIFT_KIND, json.dumps(proposal.to_dict(), ensure_ascii=False)),
    )
    return int(cursor.lastrowid or 0)


def latest(conn: Any) -> dict[str, Any] | None:
    row = conn.execute(
        "SELECT payload FROM machine_observations WHERE kind=? "
        "ORDER BY id DESC LIMIT 1",
        (DRIFT_KIND,),
    ).fetchone()
    if row is None:
        return None
    try:
        return json.loads(row["payload"])
    except json.JSONDecodeError:
        return None
