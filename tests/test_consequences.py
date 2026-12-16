"""Модель последствий: ожидаемый исход действия на журнале."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import pytest

from companion.cognition.consequences import (
    ConsequenceModel,
    train,
    vectorize,
)
from companion.db.db import connect, init_db


@pytest.fixture()
def db(tmp_path: Path):
    conn = connect(tmp_path / "consequences.db")
    init_db(conn)
    yield conn
    conn.close()


def _pair(conn, action: str, score: float, ts: float) -> None:
    decision = {
        "channel": "web",
        "chat_id": "c1",
        "user_text": "как ты?",
        "action": action,
        "reason": "тест",
        "confidence": 0.9,
        "reply": "ответ",
        "label": "интерес",
        "significance": 0.4,
        "trust": 0.6,
        "curiosity": 0.5,
        "energy": 0.7,
        "ts": ts,
    }
    cur = conn.execute(
        "INSERT INTO machine_observations(ts, kind, payload) VALUES (datetime('now'), 'decision', ?)",
        (json.dumps(decision, ensure_ascii=False),),
    )
    decision_id = int(cur.lastrowid)
    outcome = {
        "decision_id": decision_id,
        "replied": True,
        "reply_text": "ответ",
        "wait_seconds": 60.0,
        "score": score,
        "ts": ts + 60,
    }
    conn.execute(
        "INSERT INTO machine_observations(ts, kind, payload) VALUES (datetime('now'), 'outcome', ?)",
        (json.dumps(outcome, ensure_ascii=False),),
    )


def _fill(conn, count: int = 40) -> None:
    rng = random.Random(7)
    base = time.time() - count * 100
    for index in range(count):
        action = "answer" if index % 2 == 0 else "silent"
        score = (0.65 if action == "answer" else -0.45) + rng.uniform(-0.05, 0.05)
        _pair(conn, action, score, base + index * 100)


def test_vectorize_marks_action_and_label():
    row = vectorize({"action": "ask", "label": "тревога", "trust": 0.8})
    assert row[0] == 1.0
    assert row.sum() > 1.0
    assert vectorize({"action": "answer"}).shape == row.shape


def test_train_returns_none_without_data(db):
    assert train(db, Path("unused.json")) is None


def test_model_learns_action_outcome_link(db):
    _fill(db)
    model = ConsequenceModel()
    decisions = [{"action": "answer", "trust": 0.6}, {"action": "silent", "trust": 0.6}]
    scores = [0.7, -0.4]
    model.fit(decisions * 10, scores * 10)
    answer, _ = model.predict({"action": "answer"})
    silent, _ = model.predict({"action": "silent"})
    assert answer > silent


def test_train_writes_artifact_and_improves_over_baseline(db, tmp_path: Path):
    _fill(db)
    out = tmp_path / "consequences.json"
    report = train(db, out, min_examples=10)
    assert report is not None
    assert report.examples == 40
    assert out.exists()
    assert report.mae < report.baseline_mae
    assert report.improved


def test_artifact_roundtrip(db, tmp_path: Path):
    _fill(db)
    out = tmp_path / "consequences.json"
    report = train(db, out, min_examples=10)
    assert report is not None
    model = ConsequenceModel.load(out)
    assert model.ready
    answer, uncertainty = model.predict({"action": "answer"})
    silent, _ = model.predict({"action": "silent"})
    assert answer > silent
    assert uncertainty >= 0.0


def test_predict_requires_trained_model():
    model = ConsequenceModel()
    with pytest.raises(ValueError):
        model.predict({"action": "answer"})


def test_model_is_not_better_than_baseline_on_noise(db, tmp_path: Path):
    rng = random.Random(11)
    base = time.time() - 40 * 100
    for index in range(40):
        action = "answer" if index % 2 == 0 else "silent"
        _pair(db, action, rng.uniform(-1.0, 1.0), base + index * 100)
    report = train(db, tmp_path / "noise.json", min_examples=10)
    assert report is not None
    assert report.mae >= report.baseline_mae - 0.02
