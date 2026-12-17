"""Fully-random студент: воспроизводимость и реальный text+vision forward."""

from __future__ import annotations

import json
from pathlib import Path

from companion.embodiment.student import StudentSpec, create_empty_student, smoke_student


def test_empty_student_is_reproducible_and_has_no_teacher_data(tmp_path: Path):
    first = create_empty_student(tmp_path / "first", StudentSpec.tiny(), seed=42)
    second = create_empty_student(tmp_path / "second", StudentSpec.tiny(), seed=42)
    assert first["training_stage"] == "empty_random"
    assert first["base_weights"] is None
    assert first["teacher_outputs"] is False
    assert first["training_examples"] == 0
    assert first["political_examples"] == 0
    assert first["parameters"] > 0
    assert first["weights_sha256"] == second["weights_sha256"]
    stored = json.loads((tmp_path / "first" / "student_manifest.json").read_text())
    assert stored["spec"]["vocab_size"] == StudentSpec.tiny().vocab_size


def test_empty_student_loads_and_runs_text_and_native_vision(tmp_path: Path):
    artifact = tmp_path / "student"
    create_empty_student(artifact, StudentSpec.tiny(), seed=42)
    result = smoke_student(artifact)
    assert result["ok"]
    assert result["text_logits"][:2] == [1, 3]
    assert result["multimodal_logits"][:2] == [1, 3]
    assert result["multimodal_logits"][-1] == StudentSpec.tiny().vocab_size


def test_different_seed_does_not_reuse_weights(tmp_path: Path):
    first = create_empty_student(tmp_path / "first", StudentSpec.tiny(), seed=1)
    second = create_empty_student(tmp_path / "second", StudentSpec.tiny(), seed=2)
    assert first["weights_sha256"] != second["weights_sha256"]
