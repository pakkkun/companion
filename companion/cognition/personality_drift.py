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
from .outcomes import stats as journal_stats

DRIFT_KIND = "personality_drift_shadow"
CANARY_KIND = "personality_canary"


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
        "decision_count": len(ordered),
        "last_decision_ts": max(
            (float(item["decision"].get("ts") or 0.0) for item in ordered),
            default=0.0,
        ),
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
    proposal = propose(pairs(conn, limit=limit), current=current, baseline=baseline)
    if proposal is not None:
        # Для независимости предложений важен весь журнал, а не размер окна
        # анализа. Иначе после 200 исходов evidence_count замирал навсегда.
        proposal.evidence["decision_count"] = int(journal_stats(conn)["outcomes"])
    return proposal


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


def _log_canary(conn: Any, payload: dict[str, Any]) -> int:
    cursor = conn.execute(
        "INSERT INTO machine_observations(ts, kind, payload) "
        "VALUES (datetime('now'), ?, ?)",
        (CANARY_KIND, json.dumps(payload, ensure_ascii=False)),
    )
    return int(cursor.lastrowid or 0)


def canary_latest(conn: Any) -> dict[str, Any] | None:
    row = conn.execute(
        "SELECT payload FROM machine_observations WHERE kind=? "
        "ORDER BY id DESC LIMIT 1",
        (CANARY_KIND,),
    ).fetchone()
    if row is None:
        return None
    try:
        return json.loads(row["payload"])
    except json.JSONDecodeError:
        return None


def _proposal_history(conn: Any, *, limit: int = 3) -> list[dict[str, Any]]:
    rows = conn.execute(
        "SELECT payload FROM machine_observations WHERE kind=? "
        "ORDER BY id DESC LIMIT ?",
        (DRIFT_KIND, max(1, int(limit))),
    ).fetchall()
    result: list[dict[str, Any]] = []
    for row in rows:
        try:
            result.append(json.loads(row["payload"]))
        except json.JSONDecodeError:
            continue
    return list(reversed(result))


def _mean_recent(conn: Any, limit: int) -> float:
    scores = [
        float(item["outcome"].get("score") or 0.0)
        for item in pairs(conn, limit=max(1, int(limit)))
    ]
    return sum(scores) / len(scores) if scores else 0.0


def apply_canary(
    conn: Any,
    core: Any,
    *,
    baseline: float,
    enabled: bool = False,
) -> dict[str, Any]:
    """Применить половину дельты после трёх независимых подтверждений.

    Независимость здесь операциональная: между предложениями появилось минимум
    четыре новых решения. Повторный запуск на неизменном корпусе не считается
    новым доказательством. Разрешение в конфиге обязательно.
    """
    if not enabled:
        return {"applied": False, "reason": "применение выключено конфигом"}
    active = canary_latest(conn)
    if active and active.get("status") == "active":
        return {"applied": False, "reason": "canary уже идёт", "canary": active}
    history = _proposal_history(conn, limit=3)
    if len(history) < 3:
        return {"applied": False, "reason": "нужно три независимых предложения"}
    if any(item.get("trait") != "curiosity" for item in history):
        return {"applied": False, "reason": "разные черты нельзя объединять"}
    directions = [1 if float(item.get("delta") or 0.0) > 0 else -1 for item in history]
    if len(set(directions)) != 1 or any(float(item.get("confidence") or 0.0) < 0.6 for item in history):
        return {"applied": False, "reason": "предложения неоднозначны или слабы"}
    counts = [int((item.get("evidence") or {}).get("decision_count") or 0) for item in history]
    if any(later - earlier < 4 for earlier, later in zip(counts, counts[1:], strict=False)):
        return {"applied": False, "reason": "между предложениями мало новых исходов"}

    state = core.load(conn)
    current = state.personality.trait("curiosity", baseline)
    latest = history[-1]
    direction = directions[0]
    step = direction * min(0.0125, abs(float(latest.get("delta") or 0.0)) / 2.0)
    suggested = max(
        max(0.0, baseline - 0.1),
        min(min(1.0, baseline + 0.1), current + step),
    )
    if abs(suggested - current) < 0.0001:
        return {"applied": False, "reason": "достигнута граница дрейфа"}
    outcomes_before = int(journal_stats(conn)["outcomes"])
    payload = {
        "status": "active",
        "trait": "curiosity",
        "previous": current,
        "value": suggested,
        "baseline": baseline,
        "baseline_mean": _mean_recent(conn, 20),
        "outcomes_at_start": outcomes_before,
        "evidence_counts": counts,
        "started_at": time.time(),
    }
    state.personality.traits["curiosity"] = suggested
    core.save(conn, state)
    _log_canary(conn, payload)
    return {"applied": True, "canary": payload}


def review_canary(conn: Any, core: Any) -> dict[str, Any]:
    """Завершить canary или откатить черту при ухудшении новых исходов."""
    active = canary_latest(conn)
    if not active or active.get("status") != "active":
        return {"reviewed": False, "reason": "активного canary нет"}
    outcomes_now = int(journal_stats(conn)["outcomes"])
    new_count = outcomes_now - int(active.get("outcomes_at_start") or 0)
    if new_count < 8:
        return {"reviewed": False, "reason": "пока мало новых исходов", "examples": new_count}
    recent_mean = _mean_recent(conn, 8)
    baseline_mean = float(active.get("baseline_mean") or 0.0)
    degraded = recent_mean < baseline_mean - 0.1
    state = core.load(conn)
    if degraded:
        state.personality.traits[str(active["trait"])] = float(active["previous"])
        core.save(conn, state)
    result = {
        **active,
        "status": "rolled_back" if degraded else "completed",
        "recent_mean": recent_mean,
        "reviewed_at": time.time(),
        "examples": new_count,
    }
    _log_canary(conn, result)
    return {"reviewed": True, "degraded": degraded, "canary": result}
