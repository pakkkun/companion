"""Журнал решений и последствий: что она решила, что сделала и что вышло.

Без этого журнала невозможно ни обучение политики, ни дрейф черт личности,
ни модель последствий: всем им нужны пары «действие → отклик», а не просто
история реплик. Здесь решение записывается в момент хода, а последствие —
когда человек ответил (или не ответил) на него.

Хранение — `machine_observations`: `kind='decision'` и `kind='outcome'`.
Это сырьё: оно не переписывается задним числом, а только дополняется
новыми наблюдениями.
"""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass, field
from typing import Any

DECISION_KIND = "decision"
OUTCOME_KIND = "outcome"
# Сколько ждём его реакции, прежде чем считать, что её не будет.
OUTCOME_WAIT_MINUTES = 120.0


def _insert(conn: sqlite3.Connection, kind: str, payload: dict[str, Any]) -> int:
    cursor = conn.execute(
        "INSERT INTO machine_observations(ts, kind, payload) "
        "VALUES (datetime('now'), ?, ?)",
        (kind, json.dumps(payload, ensure_ascii=False)),
    )
    return int(cursor.lastrowid or 0)


@dataclass
class DecisionRecord:
    """Что она решила и сделала в конкретном ходе."""

    channel: str
    chat_id: str
    user_text: str
    action: str
    reason: str = ""
    confidence: float = 0.0
    reply: str = ""
    label: str = ""
    significance: float = 0.0
    trust: float = 0.0
    curiosity: float = 0.0
    energy: float = 0.0
    ts: float = 0.0
    # Контрфактики shadow-советника: что ожидалось от других действий.
    policy: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "channel": self.channel,
            "chat_id": self.chat_id,
            "user_text": self.user_text[:400],
            "action": self.action,
            "reason": self.reason,
            "confidence": round(self.confidence, 3),
            "reply": self.reply[:600],
            "label": self.label,
            "significance": round(self.significance, 3),
            "trust": round(self.trust, 3),
            "curiosity": round(self.curiosity, 3),
            "energy": round(self.energy, 3),
            "ts": self.ts or time.time(),
            "policy": self.policy,
        }


def log_decision(conn: sqlite3.Connection, record: DecisionRecord) -> int:
    """Записать решение сразу после хода."""
    return _insert(conn, DECISION_KIND, record.to_dict())


def _next_message(
    conn: sqlite3.Connection,
    *,
    channel: str,
    chat_id: str,
    after_ts: float,
) -> dict[str, Any] | None:
    """Его следующая реплика после решения в той же беседе."""
    row = conn.execute(
        "SELECT ts, text FROM messages "
        "WHERE channel = ? AND chat_id = ? AND role = 'user' "
        "AND ts > datetime(?, 'unixepoch') "
        "ORDER BY ts ASC LIMIT 1",
        (channel, chat_id, after_ts),
    ).fetchone()
    if row is None:
        return None
    return {"ts": row["ts"], "text": row["text"]}


def score_outcome(
    *,
    replied: bool,
    reply_text: str = "",
    wait_seconds: float = 0.0,
    valence: float = 0.0,
    significance: float = 0.0,
) -> float:
    """Оценить, как вышло: от -1 (плохо) до +1 (хорошо).

    Это эвристика, а не истина: молчание может означать и обиду, и сон.
    Поэтому без ответа штраф слабый, а валентность берётся из оценки его
    следующей реплики, а не из её собственного настроения.
    """
    if not replied:
        return -0.15
    engagement = 0.35 if len(reply_text.strip()) >= 12 else 0.15
    if wait_seconds <= 300:
        engagement += 0.15
    emotional = max(-0.5, min(0.5, float(valence)))
    weight = 0.5 + 0.5 * min(1.0, abs(float(significance)))
    score = engagement * weight + emotional
    return max(-1.0, min(1.0, score))


def link_outcomes(
    conn: sqlite3.Connection,
    *,
    channel: str,
    chat_id: str,
    valence: float = 0.0,
    significance: float = 0.0,
    now: float | None = None,
) -> int:
    """Привязать последствия к решениям, на которые он уже ответил.

    Вызывается на новом ходе: предыдущее её решение получает исход — его
    следующая реплика и её оценка. Если он не ответил за разумное время,
    записывается слабый отрицательный исход «без ответа».
    """
    moment = time.time() if now is None else float(now)
    rows = conn.execute(
        "SELECT id, ts, payload FROM machine_observations WHERE kind = ? ORDER BY id",
        (DECISION_KIND,),
    ).fetchall()
    if not rows:
        return 0
    linked = 0
    for row in rows:
        try:
            decision = json.loads(row["payload"])
        except (TypeError, json.JSONDecodeError):
            continue
        if decision.get("channel") != channel or decision.get("chat_id") != chat_id:
            continue
        if _has_outcome(conn, int(row["id"])):
            continue
        ts = float(decision.get("ts") or 0.0)
        if not ts:
            continue
        reply = _next_message(conn, channel=channel, chat_id=chat_id, after_ts=ts)
        if reply is None:
            if (moment - ts) / 60.0 < OUTCOME_WAIT_MINUTES:
                continue
            outcome = {
                "decision_id": int(row["id"]),
                "replied": False,
                "wait_seconds": round(moment - ts, 1),
                "score": score_outcome(replied=False),
                "ts": moment,
            }
        else:
            wait = _seconds_between(ts, str(reply["ts"]))
            text = str(reply["text"] or "")
            outcome = {
                "decision_id": int(row["id"]),
                "replied": True,
                "reply_text": text[:400],
                "wait_seconds": round(wait, 1),
                "valence": round(float(valence), 3),
                "significance": round(float(significance), 3),
                "score": score_outcome(
                    replied=True,
                    reply_text=text,
                    wait_seconds=wait,
                    valence=valence,
                    significance=significance,
                ),
                "ts": moment,
            }
        _insert(conn, OUTCOME_KIND, outcome)
        linked += 1
    return linked


def _has_outcome(conn: sqlite3.Connection, decision_id: int) -> bool:
    row = conn.execute(
        "SELECT 1 FROM machine_observations WHERE kind = ? AND json_extract(payload, '$.decision_id') = ? LIMIT 1",
        (OUTCOME_KIND, decision_id),
    ).fetchone()
    return row is not None


def _seconds_between(start_ts: float, end_iso: str) -> float:
    try:
        from datetime import datetime

        end = datetime.fromisoformat(str(end_iso).replace("Z", "+00:00"))
        return max(0.0, end.timestamp() - start_ts)
    except (TypeError, ValueError):
        return 0.0


def pairs(conn: sqlite3.Connection, *, limit: int = 100) -> list[dict[str, Any]]:
    """Пары «решение → последствие» для обучения и консолидации."""
    outcomes = conn.execute(
        "SELECT id, payload FROM machine_observations WHERE kind = ? ORDER BY id DESC LIMIT ?",
        (OUTCOME_KIND, max(1, int(limit))),
    ).fetchall()
    result: list[dict[str, Any]] = []
    for row in outcomes:
        try:
            outcome = json.loads(row["payload"])
        except (TypeError, json.JSONDecodeError):
            continue
        decision_id = int(outcome.get("decision_id") or 0)
        decision_row = conn.execute(
            "SELECT payload FROM machine_observations WHERE id = ? AND kind = ?",
            (decision_id, DECISION_KIND),
        ).fetchone()
        if decision_row is None:
            continue
        try:
            decision = json.loads(decision_row["payload"])
        except (TypeError, json.JSONDecodeError):
            continue
        decision["id"] = decision_id
        result.append({"decision": decision, "outcome": outcome})
    return result


def stats(conn: sqlite3.Connection) -> dict[str, Any]:
    """Сколько решений, сколько из них получили исход и какой средний."""
    decisions = conn.execute(
        "SELECT COUNT(*) AS n FROM machine_observations WHERE kind = ?",
        (DECISION_KIND,),
    ).fetchone()["n"]
    outcomes = conn.execute(
        "SELECT COUNT(*) AS n FROM machine_observations WHERE kind = ?",
        (OUTCOME_KIND,),
    ).fetchone()["n"]
    scores = [
        item["outcome"].get("score", 0.0)
        for item in pairs(conn, limit=500)
        if "score" in item["outcome"]
    ]
    return {
        "decisions": int(decisions),
        "outcomes": int(outcomes),
        "mean_score": round(sum(scores) / len(scores), 3) if scores else 0.0,
    }
