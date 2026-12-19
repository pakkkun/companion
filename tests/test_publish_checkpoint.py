"""Публикация checkpoint в Drive: копия проверяется, старые точки удаляются."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def script():
    path = REPO_ROOT / "scripts" / "publish_checkpoint.py"
    spec = importlib.util.spec_from_file_location("publish_checkpoint", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _checkpoint(root: Path, step: int, payload: bytes = b"weights") -> Path:
    checkpoint = root / f"checkpoint-{step}"
    checkpoint.mkdir(parents=True)
    (checkpoint / "model.safetensors").write_bytes(payload)
    (checkpoint / "trainer_state.json").write_text(
        json.dumps({"step": step}), encoding="utf-8"
    )
    return checkpoint


def test_publishes_checkpoint_and_updates_last_pointer(script, tmp_path: Path):
    source = _checkpoint(tmp_path / "local", 500)
    destination = tmp_path / "drive" / "pilot-03"
    result = script.publish_checkpoint(source, destination)
    assert result == {"published": "checkpoint-500", "step": 500, "removed": []}
    copied = destination / "checkpoint-500" / "model.safetensors"
    assert copied.read_bytes() == b"weights"
    assert json.loads((destination / "last_checkpoint.json").read_text(encoding="utf-8")) == {
        "path": "checkpoint-500",
        "step": 500,
    }


def test_old_checkpoints_are_removed_after_successful_copy(script, tmp_path: Path):
    source = _checkpoint(tmp_path / "local", 1000)
    destination = tmp_path / "drive" / "pilot-03"
    _checkpoint(destination, 500)
    _checkpoint(destination, 900)
    result = script.publish_checkpoint(source, destination)
    assert result["removed"] == ["checkpoint-500", "checkpoint-900"]
    assert sorted(p.name for p in destination.glob("checkpoint-*")) == ["checkpoint-1000"]
    last = json.loads((destination / "last_checkpoint.json").read_text(encoding="utf-8"))
    assert last["step"] == 1000


def test_existing_destination_checkpoint_is_not_overwritten(script, tmp_path: Path):
    source = _checkpoint(tmp_path / "local", 500)
    destination = tmp_path / "drive" / "pilot-03"
    _checkpoint(destination, 500, payload=b"old")
    with pytest.raises(FileExistsError):
        script.publish_checkpoint(source, destination)
    # Старая копия не должна пострадать от неудачной публикации.
    assert (destination / "checkpoint-500" / "model.safetensors").read_bytes() == b"old"


def test_failed_verification_does_not_delete_old_checkpoints(script, tmp_path: Path, monkeypatch):
    source = _checkpoint(tmp_path / "local", 1000)
    destination = tmp_path / "drive" / "pilot-03"
    _checkpoint(destination, 500)

    def broken_verify(_source: Path, _destination: Path) -> None:
        raise RuntimeError("размер не совпал")

    monkeypatch.setattr(script, "_verify_copy", broken_verify)
    with pytest.raises(RuntimeError):
        script.publish_checkpoint(source, destination)
    assert (destination / "checkpoint-500").is_dir()
    assert not (destination / "last_checkpoint.json").exists()
