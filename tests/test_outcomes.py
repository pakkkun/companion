"""Журнал решений и последствий: действие получает отклик."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from companion.cognition.outcomes import (
    DecisionRecord,
    link_outcomes,
    log_decision,
    pairs,
    score_outcome,
    stats,
)
from companion.db.db import connect, init_db


@pytest.fixture()
def db(tmp_path: Path):
    conn = connect(tmp_path / "outcomes.db")
    init_db(conn)
    yield conn
    conn.close()


def _decision(conn, *, reply="привет, как ты?", ts=None) -> int:
    return log_decision(
        conn,
        DecisionRecord(
            channel="web",
            chat_id="c1",
            user_text="как ты?",
            action="answer",
            reason="личная беседа",
            confidence=0.9,
            reply=reply,
            label="интерес",
            significance=0.4,
            trust=0.6,
            curiosity=0.5,
            energy=0.7,
            ts=ts or time.time(),
        ),
    )


def _user_message(conn, text: str, ts: float) -> None:
    conn.execute(
        "INSERT INTO messages(ts, channel, chat_id, persona_id, role, text) "
        "VALUES (datetime(?, 'unixepoch'), 'web', 'c1', 'her', 'user', ?)",
        (ts, text),
    )


def test_decision_is_written(db):
    decision_id = _decision(db)
    row = db.execute(
        "SELECT payload FROM machine_observations WHERE id = ? AND kind = 'decision'",
        (decision_id,),
    ).fetchone()
    assert row is not None
    payload = json.loads(row["payload"])
    assert payload["action"] == "answer"
    assert payload["reply"] == "привет, как ты?"


def test_reply_links_outcome_with_positive_valence(db):
    ts = time.time()
    decision_id = _decision(db, ts=ts)
    _user_message(db, "мне очень понравилось, спасибо", ts + 60)
    linked = link_outcomes(
        db, channel="web", chat_id="c1", valence=0.6, significance=0.5, now=ts + 120
    )
    assert linked == 1
    outcome = json.loads(
        db.execute(
            "SELECT payload FROM machine_observations WHERE kind = 'outcome'"
        ).fetchone()["payload"]
    )
    assert outcome["decision_id"] == decision_id
    assert outcome["replied"] is True
    assert outcome["score"] > 0


def test_negative_valence_gives_negative_score(db):
    ts = time.time()
    _decision(db, ts=ts)
    _user_message(db, "ты меня разочаровала", ts + 30)
    link_outcomes(db, channel="web", chat_id="c1", valence=-0.8, now=ts + 90)
    outcome = json.loads(
        db.execute(
            "SELECT payload FROM machine_observations WHERE kind = 'outcome'"
        ).fetchone()["payload"]
    )
    assert outcome["score"] < 0


def test_silence_is_a_weak_negative_outcome(db):
    ts = time.time() - 3 * 3600
    _decision(db, ts=ts)
    link_outcomes(db, channel="web", chat_id="c1", now=time.time())
    outcome = json.loads(
        db.execute(
            "SELECT payload FROM machine_observations WHERE kind = 'outcome'"
        ).fetchone()["payload"]
    )
    assert outcome["replied"] is False
    assert outcome["score"] == score_outcome(replied=False)


def test_outcome_is_not_duplicated(db):
    ts = time.time()
    _decision(db, ts=ts)
    _user_message(db, "спасибо", ts + 30)
    link_outcomes(db, channel="web", chat_id="c1", valence=0.4, now=ts + 60)
    link_outcomes(db, channel="web", chat_id="c1", valence=0.4, now=ts + 90)
    rows = db.execute(
        "SELECT COUNT(*) AS n FROM machine_observations WHERE kind = 'outcome'"
    ).fetchone()
    assert rows["n"] == 1


def test_pairs_join_decision_and_outcome(db):
    ts = time.time()
    _decision(db, ts=ts)
    _user_message(db, "отлично получилось", ts + 45)
    link_outcomes(db, channel="web", chat_id="c1", valence=0.7, now=ts + 90)
    items = pairs(db)
    assert len(items) == 1
    assert items[0]["decision"]["action"] == "answer"
    assert items[0]["outcome"]["replied"] is True


def test_stats_counts_decisions_and_outcomes(db):
    ts = time.time()
    _decision(db, ts=ts)
    _user_message(db, "хорошо", ts + 20)
    link_outcomes(db, channel="web", chat_id="c1", valence=0.3, now=ts + 60)
    result = stats(db)
    assert result["decisions"] == 1
    assert result["outcomes"] == 1
    assert result["mean_score"] != 0.0
