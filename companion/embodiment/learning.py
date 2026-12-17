"""Shadow-консолидация причинных схем на фактических исходах."""

from __future__ import annotations

import json
import sqlite3
from typing import Any

from ..cognition.consolidation import mine, validate
from .journal import ExperienceJournal

SHADOW_KIND = "sim.learning.shadow"


def _split_episodes(
    items: list[dict[str, Any]], val_share: float
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    episodes: dict[str, int] = {}
    for item in items:
        episode = str(item["decision"].get("chat_id") or "")
        episodes.setdefault(episode, int(item["raw_outcome_id"]))
    ordered = sorted(episodes, key=episodes.get)
    if len(ordered) < 2:
        return items, []
    cut = max(1, int(len(ordered) * (1.0 - val_share)))
    if cut >= len(ordered):
        cut = len(ordered) - 1
    train = set(ordered[:cut])
    validation = set(ordered[cut:])
    return (
        [item for item in items if str(item["decision"].get("chat_id") or "") in train],
        [
            item
            for item in items
            if str(item["decision"].get("chat_id") or "") in validation
        ],
    )


def propose_schemas(
    conn: sqlite3.Connection,
    *,
    min_support: int = 4,
    val_share: float = 0.25,
    after_raw_id: int = 0,
) -> dict[str, Any]:
    """Создать наблюдение, ничего не меняя в активной политике."""
    items = ExperienceJournal(conn).training_pairs(
        after_raw_id=after_raw_id, limit=5000
    )
    report: dict[str, Any] = {
        "mode": "shadow",
        "promotion_allowed": False,
        "target": "homeostatic_score",
        "bucket": "energy",
        "examples": len(items),
        "candidates": 0,
        "accepted": [],
    }
    if len(items) < max(8, min_support * 2):
        return report
    train, validation = _split_episodes(items, val_share)
    report["train_examples"] = len(train)
    report["validation_examples"] = len(validation)
    report["train_episodes"] = len(
        {item["decision"].get("chat_id") for item in train}
    )
    report["validation_episodes"] = len(
        {item["decision"].get("chat_id") for item in validation}
    )
    if not train or not validation:
        return report
    candidates = mine(train, bucket_name="energy", min_support=min_support)
    accepted = validate(candidates, validation, bucket_name="energy")
    accepted.sort(key=lambda schema: (-schema.support, schema.key))
    report["candidates"] = len(candidates)
    report["accepted"] = [schema.to_dict() for schema in accepted]
    if accepted:
        cursor = conn.execute(
            "INSERT INTO machine_observations(ts, kind, payload) "
            "VALUES (datetime('now'), ?, ?)",
            (SHADOW_KIND, json.dumps(report, ensure_ascii=False)),
        )
        report["shadow_id"] = int(cursor.lastrowid or 0)
    return report


__all__ = ["SHADOW_KIND", "propose_schemas"]
