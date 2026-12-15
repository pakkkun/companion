"""Гейт обученного appraisal: кандидат либо проходит, либо не выходит."""

from __future__ import annotations

import json
from pathlib import Path

from companion.cognition.gate import (
    GoldenReport,
    decide,
    evaluate_golden,
    load_golden,
)


def _golden(tmp_path: Path) -> Path:
    path = tmp_path / "golden.jsonl"
    rows = [
        {"text": "ты меня бесишь", "label": "злость"},
        {"text": "спасибо тебе", "label": "благодарность"},
    ]
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )
    return path


def test_load_golden_skips_broken_lines(tmp_path: Path):
    path = tmp_path / "golden.jsonl"
    path.write_text(
        '{"text": "привет", "label": "радость"}\nне json\n{"text": ""}\n',
        encoding="utf-8",
    )
    items = load_golden(path)
    assert len(items) == 1


def test_missing_model_is_reported_as_not_loaded(tmp_path: Path):
    report = evaluate_golden(tmp_path / "missing.pt", _golden(tmp_path))
    assert report.loaded is False
    assert report.answered == 0


def test_gate_rejects_model_that_does_not_answer(tmp_path: Path):
    report = GoldenReport(total=10, answered=2, correct=2, accuracy=1.0, loaded=True)
    decision = decide(report)
    assert not decision.passed
    assert any("мало решений" in reason for reason in decision.reasons)


def test_gate_rejects_inaccurate_model():
    report = GoldenReport(total=10, answered=10, correct=3, accuracy=0.3, loaded=True)
    decision = decide(report)
    assert not decision.passed
    assert any("точность" in reason for reason in decision.reasons)


def test_gate_accepts_accurate_and_decisive_model():
    report = GoldenReport(total=10, answered=9, correct=8, accuracy=0.89, loaded=True)
    decision = decide(report)
    assert decision.passed
    assert not decision.reasons


def test_gate_does_not_promote_a_candidate_worse_than_active():
    candidate = GoldenReport(total=10, answered=9, correct=5, accuracy=0.55, loaded=True)
    active = GoldenReport(total=10, answered=9, correct=8, accuracy=0.89, loaded=True)
    decision = decide(candidate, active, active_floor=0.7)
    assert not decision.passed
    assert any("допуска" in reason for reason in decision.reasons)
