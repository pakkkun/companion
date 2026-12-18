"""Colab bundle: перенос exact bytes, path safety и hash verification."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from companion.embodiment.training_bundle import (
    create_training_bundle,
    extract_training_bundle,
)


def _sources(tmp_path: Path):
    student = tmp_path / "student"
    processor = student / "processor"
    processor.mkdir(parents=True)
    (student / "model.safetensors").write_bytes(b"random-weights")
    (processor / "tokenizer.json").write_text("{}", encoding="utf-8")
    data = tmp_path / "dataset"
    data.mkdir()
    payload = b'{"example":true}\n'
    (data / "trajectories.jsonl").write_bytes(payload)
    manifest = {
        "personal_data": False,
        "training_start_allowed": False,
        "dataset_sha256": hashlib.sha256(payload).hexdigest(),
    }
    (data / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    config = tmp_path / "distillation.yaml"
    config.write_text("training: {max_steps: 1}\n", encoding="utf-8")
    return student, data, config


def test_bundle_round_trip_preserves_exact_files(tmp_path: Path):
    student, data, config = _sources(tmp_path)
    bundle = tmp_path / "bundle.zip"
    report = create_training_bundle(
        student=student, data=data, config=config, output=bundle
    )
    assert report["training_start_allowed"] is False
    extracted = extract_training_bundle(bundle, tmp_path / "extracted")
    assert (extracted["student"] / "model.safetensors").read_bytes() == b"random-weights"
    assert (extracted["processor"] / "tokenizer.json").is_file()
    assert (extracted["data"] / "trajectories.jsonl").is_file()
    assert extracted["config"].is_file()
    assert not bundle.with_suffix(".zip.tmp").exists()


def test_bundle_rejects_changed_weights(tmp_path: Path):
    student, data, config = _sources(tmp_path)
    original = tmp_path / "original.zip"
    create_training_bundle(student=student, data=data, config=config, output=original)
    changed = tmp_path / "changed.zip"
    with zipfile.ZipFile(original) as source, zipfile.ZipFile(changed, "w") as target:
        for name in source.namelist():
            payload = source.read(name)
            if name == "student/model.safetensors":
                payload = b"changed-weights"
            target.writestr(name, payload)
    with pytest.raises(ValueError, match="hash mismatch"):
        extract_training_bundle(changed, tmp_path / "extracted")
