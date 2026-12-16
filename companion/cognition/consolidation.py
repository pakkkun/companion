"""Консолидация опыта: схемы «контекст → последствие» из её журнала.

Онлайн-обучение видит реплику и идёт дальше. Консолидация возвращается к
старому опыту и спрашивает: что повторялось? Это способ выжать структуру
из тех же эпизодов, а не требовать новых.

Схема здесь — не красивое обобщение, а измеренная закономерность:
«в таком-то контексте после такого-то её действия исход обычно такой-то».
У каждой схемы есть поддержка (сколько эпизодов), ожидаемый исход и
доказательства. Схема принимается только если она предсказывает отложенные
эпизоды лучше, чем простое среднее. Иначе это совпадение, а не закономерность.
"""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from ..db.db import get_kv, set_kv
from .outcomes import pairs

SCHEMAS_KEY = "cognition.schemas"


def _bucket(value: float) -> str:
    if value < 0.35:
        return "low"
    if value < 0.65:
        return "mid"
    return "high"


@dataclass
class Schema:
    """Измеренная закономерность: контекст + действие → ожидаемый исход."""

    key: str
    action: str
    label: str
    bucket_name: str
    bucket_value: str
    expected: float
    support: int
    evidence: list[int] = field(default_factory=list)
    val_mae: float = 0.0
    baseline_mae: float = 0.0
    created_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Schema:
        allowed = set(cls.__dataclass_fields__)
        return cls(**{key: value for key, value in raw.items() if key in allowed})

    def describe(self) -> str:
        return (
            f"{self.action} при {self.label}, {self.bucket_name}={self.bucket_value}: "
            f"исход {self.expected:+.2f} ({self.support} примеров)"
        )


def _key(decision: dict[str, Any], bucket_name: str) -> str:
    bucket_value = _bucket(float(decision.get(bucket_name) or 0.0))
    return (
        f"{decision.get('action', '')}|{decision.get('label', '')}|"
        f"{bucket_name}={bucket_value}"
    )


def mine(
    items: list[dict[str, Any]],
    *,
    bucket_name: str = "curiosity",
    min_support: int = 4,
) -> list[Schema]:
    """Найти повторяющиеся сочетания «действие + метка + состояние»."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        key = _key(item["decision"], bucket_name)
        groups.setdefault(key, []).append(item)
    candidates: list[Schema] = []
    for key, group in groups.items():
        if len(group) < min_support:
            continue
        decision = group[0]["decision"]
        scores = [float(entry["outcome"].get("score") or 0.0) for entry in group]
        expected = sum(scores) / len(scores)
        candidates.append(
            Schema(
                key=key,
                action=str(decision.get("action") or ""),
                label=str(decision.get("label") or ""),
                bucket_name=bucket_name,
                bucket_value=_bucket(float(decision.get(bucket_name) or 0.0)),
                expected=expected,
                support=len(group),
                evidence=[int(entry["decision"].get("id") or 0) for entry in group][:12],
                created_at=time.time(),
            )
        )
    return candidates


def _split_time_ordered(
    items: list[dict[str, Any]], val_share: float
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    ordered = sorted(items, key=lambda item: float(item["decision"].get("ts") or 0.0))
    cut = max(1, int(len(ordered) * (1.0 - val_share)))
    if cut >= len(ordered):
        cut = max(1, len(ordered) - 1)
    return ordered[:cut], ordered[cut:]


def validate(
    candidates: list[Schema],
    val_items: list[dict[str, Any]],
    *,
    bucket_name: str = "curiosity",
) -> list[Schema]:
    """Оставить только схемы, которые предсказывают отложенные эпизоды."""
    if not val_items:
        return []
    scores = [float(item["outcome"].get("score") or 0.0) for item in val_items]
    baseline = sum(scores) / len(scores)
    baseline_mae = sum(abs(score - baseline) for score in scores) / len(scores)
    accepted: list[Schema] = []
    for schema in candidates:
        errors: list[float] = []
        for item in val_items:
            if _key(item["decision"], bucket_name) != schema.key:
                continue
            actual = float(item["outcome"].get("score") or 0.0)
            errors.append(abs(actual - schema.expected))
        if not errors:
            continue
        mae = sum(errors) / len(errors)
        if mae >= baseline_mae:
            continue
        schema.val_mae = mae
        schema.baseline_mae = baseline_mae
        accepted.append(schema)
    return accepted


def consolidate(
    conn: sqlite3.Connection,
    *,
    bucket_name: str = "curiosity",
    min_support: int = 4,
    val_share: float = 0.25,
) -> dict[str, Any]:
    """Перечитать журнал и обновить схемы последствий."""
    items = pairs(conn, limit=5000)
    for item in items:
        decision = item["decision"]
        decision.setdefault("id", 0)
    if len(items) < max(8, min_support * 2):
        return {"accepted": [], "candidates": 0, "examples": len(items)}
    train_items, val_items = _split_time_ordered(items, val_share)
    candidates = mine(train_items, bucket_name=bucket_name, min_support=min_support)
    accepted = validate(candidates, val_items, bucket_name=bucket_name)
    accepted.sort(key=lambda schema: (-schema.support, schema.key))
    previous = load_schemas(conn)
    merged = {schema.key: schema for schema in previous}
    for schema in accepted:
        merged[schema.key] = schema
    set_kv(
        conn,
        SCHEMAS_KEY,
        json.dumps(
            {
                "updated_at": time.time(),
                "schemas": [schema.to_dict() for schema in merged.values()],
            },
            ensure_ascii=False,
        ),
    )
    return {
        "accepted": [schema.to_dict() for schema in accepted],
        "candidates": len(candidates),
        "examples": len(items),
        "total": len(merged),
    }


def load_schemas(conn: sqlite3.Connection) -> list[Schema]:
    raw = get_kv(conn, SCHEMAS_KEY)
    if not raw:
        return []
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return []
    return [Schema.from_dict(item) for item in data.get("schemas") or []]


def summary(conn: sqlite3.Connection, *, limit: int = 4) -> str:
    """Что она заметила о последствиях своих действий."""
    schemas = sorted(load_schemas(conn), key=lambda schema: -schema.support)
    if not schemas:
        return ""
    return "Что я заметила о последствиях: " + "; ".join(
        schema.describe() for schema in schemas[:limit]
    )
