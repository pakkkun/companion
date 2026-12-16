"""Обучаемый критик: временной гейт и строго shadow-интеграция."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from companion.cognition.thought_critic import (
    ThoughtCriticModel,
    load_metrics,
    predict_if_improved,
    train_items,
    vectorize,
)
from companion.config import load_config
from companion.db.db import connect, init_db
from companion.solo import SoloChat


def _items(count: int = 40) -> list[dict]:
    items: list[dict] = []
    for index in range(count):
        grounded = index % 2 == 0
        items.append(
            {
                "statement": f"Проверяемая мысль номер {index} о городе",
                "status": "confirmed" if grounded else "rejected",
                "origin": "definition" if index % 3 == 0 else "free_thought",
                "confidence": 0.5,
                "attempts": 1,
                "evidence": ["опора из контекста"] if grounded else [],
                "inquiry": "верно ли это?" if grounded else "",
                "updated_at": float(index + 1),
            }
        )
    return items


def test_vectorize_has_stable_shape_without_using_outcome():
    first = _items(2)[0]
    before = vectorize(first)
    first["status"] = "rejected"
    first["updated_at"] = 999999
    after = vectorize(first)
    assert before.shape == after.shape
    assert before.tolist() == after.tolist()


def test_training_gate_admits_model_that_beats_naive_baseline(tmp_path: Path):
    out = tmp_path / "critic.json"
    report = train_items(_items(), out)
    assert report is not None
    assert report.improved
    assert report.brier < report.baseline_brier
    assert report.accuracy >= report.baseline_accuracy
    assert out.exists()
    assert load_metrics(out)["improved"] is True
    assert ThoughtCriticModel.load(out).ready
    assert predict_if_improved(out, _items(2)[0]) is not None


def test_not_enough_real_outcomes_means_no_artifact(tmp_path: Path):
    out = tmp_path / "critic.json"
    assert train_items(_items(8), out) is None
    assert not out.exists()
    assert predict_if_improved(out, _items(2)[0]) is None


def test_one_class_validation_cannot_pass_gate(tmp_path: Path):
    items = _items(20)
    for item in items[15:]:
        item["status"] = "confirmed"
    out = tmp_path / "critic.json"
    report = train_items(items, out)
    assert report is not None
    assert not report.improved
    assert predict_if_improved(out, items[0]) is None


def test_corrupt_artifact_fails_closed(tmp_path: Path):
    out = tmp_path / "critic.json"
    out.write_text("not json", encoding="utf-8")
    out.with_suffix(".metrics.json").write_text('{"improved": true}', encoding="utf-8")
    assert predict_if_improved(out, _items(2)[0]) is None


async def test_solo_records_shadow_score_without_changing_learning_gate(tmp_path: Path):
    class Router:
        async def structured(self, role, messages, schema=None, params=None):
            return {
                "thought": "Холст даёт мне спокойное место для новой пробы.",
                "verdict": "skip",
                "place": "",
                "topic": "свой холст",
                "basis": [],
                "confidence": 0.4,
                "question": "Что я хочу попробовать?",
            }

    out = tmp_path / "critic.json"
    report = train_items(_items(), out)
    assert report is not None and report.improved
    cfg = load_config()
    cfg = replace(
        cfg,
        cognition=replace(cfg.cognition, thought_critic_model=str(out)),
    )
    conn = connect(tmp_path / "solo.db")
    init_db(conn)
    try:
        result = await SoloChat(cfg, conn, Router()).think(topic="свой холст")
        assert result["learnable"] is True
        assert result["learned_critic"] is not None
        assert 0.0 <= result["learned_critic"]["confirmation_probability"] <= 1.0
    finally:
        conn.close()
