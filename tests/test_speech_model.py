"""Собственная модель качества речи: обучение, гейт и rerank."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

from companion.cognition.speech import SpeechPlan, log_fidelity
from companion.cognition.speech_memory import retrieve_examples
from companion.cognition.speech_model import (
    SpeechQualityModel,
    train,
    vectorize,
)
from companion.db.db import connect, init_db


def _report(conn, plan: SpeechPlan, reply: str, score: float, ts: float) -> None:
    payload = {
        "channel": "web",
        "chat_id": "c1",
        "plan": plan.to_dict(),
        "reply": reply,
        "report": {"score": score, "warnings": []},
        "ts": ts,
    }
    conn.execute(
        "INSERT INTO machine_observations(ts, kind, payload) VALUES (datetime('now'), 'speech_fidelity', ?)",
        (json.dumps(payload, ensure_ascii=False),),
    )


def _fill(conn, count: int = 32) -> None:
    rng = random.Random(5)
    base = time.time() - count * 100
    for index in range(count):
        good = index % 2 == 0
        plan = SpeechPlan(
            intent="answer",
            focus="обида",
            tone="тепло",
            uncertainty=0.5,
        )
        reply = (
            "Кажется, я понимаю твою обиду и хочу разобраться спокойно."
            if good
            else "Понятно."
        )
        score = (0.9 if good else 0.1) + rng.uniform(-0.02, 0.02)
        _report(conn, plan, reply, score, base + index * 100)


def test_vectorize_has_stable_shape():
    plan = SpeechPlan(intent="answer", focus="обида")
    first = vectorize(plan, "Кажется, я понимаю.")
    second = vectorize(plan, "Понятно.")
    assert first.shape == second.shape
    assert first[0] == 1.0


def test_vectorize_marks_activity_unsupported_in_the_current_plan():
    text = "Я рисовала на холсте."
    without_evidence = vectorize(SpeechPlan(intent="answer", focus="рисование"), text)
    with_evidence = vectorize(
        SpeechPlan(
            intent="answer",
            focus="рисование",
            activities=("рисовала на холсте",),
        ),
        text,
    )
    changed = [
        index
        for index, (left, right) in enumerate(
            zip(without_evidence, with_evidence, strict=True)
        )
        if left != right
    ]
    assert len(changed) == 1
    assert without_evidence[changed[0]] == 1.0
    assert with_evidence[changed[0]] == 0.0


def test_old_artifact_with_another_feature_layout_is_not_ready():
    model = SpeechQualityModel.from_dict(
        {"version": 1, "weights": [0.0] * (vectorize(SpeechPlan("", ""), "").size - 1)}
    )
    assert not model.ready


def test_model_learns_good_reply_from_bad(tmp_path: Path):
    model = SpeechQualityModel()
    plan = SpeechPlan(intent="answer", focus="обида", tone="тепло", uncertainty=0.5)
    model.fit(
        [
            (plan, "Кажется, я понимаю твою обиду и хочу разобраться.", 0.9),
            (plan, "Понятно.", 0.1),
        ]
        * 10
    )
    good, _ = model.predict(plan, "Кажется, я понимаю твою обиду и хочу разобраться.")
    bad, _ = model.predict(plan, "Понятно.")
    assert good > bad


def test_train_writes_artifact_and_improves(tmp_path: Path):
    conn = connect(tmp_path / "speech_model.db")
    init_db(conn)
    try:
        _fill(conn)
        out = tmp_path / "speech_quality.json"
        report = train(conn, out, min_examples=10)
        assert report is not None
        assert report.examples == 32
        assert report.improved
        assert out.exists()
        assert not out.with_suffix(".json.tmp").exists()
        assert not out.with_suffix(".metrics.json.tmp").exists()
        model = SpeechQualityModel.load(out)
        assert model.ready
    finally:
        conn.close()


def test_train_is_empty_without_reports(tmp_path: Path):
    conn = connect(tmp_path / "speech_model.db")
    init_db(conn)
    try:
        assert train(conn, tmp_path / "speech_quality.json") is None
    finally:
        conn.close()


def test_retrieval_can_use_quality_rerank(tmp_path: Path):
    conn = connect(tmp_path / "speech_model.db")
    init_db(conn)
    try:
        _fill(conn)
        out = tmp_path / "speech_quality.json"
        report = train(conn, out, min_examples=10)
        assert report is not None and report.improved
        plan = SpeechPlan(intent="answer", focus="обида", tone="тепло", uncertainty=0.5)
        found = retrieve_examples(conn, plan, quality_model_path=out)
        assert found
        assert "quality" in found[0]
        assert "ranking" in found[0]
    finally:
        conn.close()


def test_retrieval_without_quality_artifact_keeps_old_behavior(tmp_path: Path):
    conn = connect(tmp_path / "speech_model.db")
    init_db(conn)
    try:
        log_fidelity(
            conn,
            plan=SpeechPlan(intent="answer", focus="обида", uncertainty=0.5),
            reply="Кажется, обида есть, но я хочу понять тебя.",
        )
        plan = SpeechPlan(intent="answer", focus="обида", uncertainty=0.5)
        found = retrieve_examples(conn, plan, quality_model_path=tmp_path / "none.json")
        assert found
        assert "quality" not in found[0]
    finally:
        conn.close()
