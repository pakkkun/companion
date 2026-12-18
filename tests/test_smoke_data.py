"""Phone/Colab smoke corpus исполняем, но не выдаётся за teacher dataset."""

from __future__ import annotations

import json
from pathlib import Path

from companion.embodiment.smoke_data import create_smoke_dataset
from companion.embodiment.training_data import TrajectoryDataset


def test_smoke_dataset_is_physical_and_cannot_authorize_pilot(tmp_path: Path):
    manifest = create_smoke_dataset(tmp_path)
    assert manifest["examples"] == 6
    assert manifest["data_gate_passed"] is True
    assert manifest["training_start_allowed"] is False
    assert manifest["smoke_only"] is True
    assert manifest["teacher"] == "procedural_direct_labels_not_hosted_teacher"
    train = TrajectoryDataset(tmp_path, "train")
    validation = TrajectoryDataset(tmp_path, "validation")
    test = TrajectoryDataset(tmp_path, "test")
    assert len(train) == len(validation) == len(test) == 2
    assert train[0]["teacher"] == "procedural-smoke-oracle"
    stored = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert stored["training_start_allowed"] is False
