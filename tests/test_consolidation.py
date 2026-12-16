"""Консолидация: схемы последствий из её журнала с проверкой."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from companion.cognition.consolidation import (
    consolidate,
    load_schemas,
    mine,
    summary,
    validate,
)
from companion.cognition.outcomes import DecisionRecord, log_decision
from companion.db.db import connect, init_db


@pytest.fixture()
def db(tmp_path: Path):
    conn = connect(tmp_path / "consolidation.db")
    init_db(conn)
    yield conn
    conn.close()


def _outcome(conn, decision_id: int, score: float, ts: float) -> None:
    conn.execute(
        "INSERT INTO machine_observations(ts, kind, payload) VALUES (datetime('now'), 'outcome', ?)",
        (
            json.dumps(
                {
                    "decision_id": decision_id,
                    "replied": True,
                    "reply_text": "ответ",
                    "wait_seconds": 60.0,
                    "score": score,
                    "ts": ts,
                },
                ensure_ascii=False,
            ),
        ),
    )


def _pair(conn, action: str, score: float, ts: float, *, curiosity: float = 0.8) -> None:
    decision_id = log_decision(
        conn,
        DecisionRecord(
            channel="web",
            chat_id="c1",
            user_text="как ты?",
            action=action,
            reason="тест",
            confidence=0.9,
            reply="ответ",
            label="интерес",
            significance=0.4,
            trust=0.6,
            curiosity=curiosity,
            energy=0.7,
            ts=ts,
        ),
    )
    _outcome(conn, decision_id, score, ts + 60)


def _fill(conn, count: int = 32) -> None:
    base = time.time() - count * 100
    for index in range(count):
        action = "answer" if index % 2 == 0 else "silent"
        score = 0.7 if action == "answer" else -0.4
        _pair(conn, action, score, base + index * 100)


def test_mine_groups_repeated_contexts(db):
    _fill(db, 16)
    from companion.cognition.outcomes import pairs

    items = pairs(db)
    candidates = mine(items, min_support=3)
    assert candidates
    schema = candidates[0]
    assert schema.support >= 3
    assert schema.expected != 0.0


def test_low_support_is_rejected(db):
    from companion.cognition.outcomes import pairs

    _pair(db, "ask", 0.5, time.time())
    items = pairs(db)
    assert mine(items, min_support=3) == []


def test_validate_keeps_only_predictive_schemas():
    schema = mine(
        [
            {
                "decision": {"action": "answer", "label": "интерес", "curiosity": 0.8, "ts": 1.0},
                "outcome": {"score": 0.7},
            }
            for _ in range(6)
        ],
        min_support=3,
    )[0]
    val = [
        {
            "decision": {"action": "answer", "label": "интерес", "curiosity": 0.8, "ts": 2.0},
            "outcome": {"score": 0.65},
        },
        {
            "decision": {"action": "silent", "label": "интерес", "curiosity": 0.8, "ts": 3.0},
            "outcome": {"score": -0.4},
        },
    ]
    accepted = validate([schema], val)
    assert accepted
    assert accepted[0].val_mae < accepted[0].baseline_mae


def test_consolidate_writes_and_reads_schemas(db):
    _fill(db, 32)
    result = consolidate(db, min_support=3)
    assert result["accepted"]
    schemas = load_schemas(db)
    assert schemas
    assert summary(db)
    assert "последствиях" in summary(db)


def test_consolidate_is_empty_without_experience(db):
    result = consolidate(db)
    assert result["accepted"] == []
    assert load_schemas(db) == []
    assert summary(db) == ""


def test_schema_keeps_evidence_links(db):
    _fill(db, 24)
    result = consolidate(db, min_support=3)
    assert result["accepted"]
    schema = result["accepted"][0]
    assert schema["evidence"]
    assert isinstance(schema["evidence"][0], int)
