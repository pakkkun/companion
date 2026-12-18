"""Target-only tokenization, padding, truncation и dataset integrity."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from companion.embodiment.distillation import DATASET_SCHEMA
from companion.embodiment.processor import train_processor
from companion.embodiment.student import StudentSpec
from companion.embodiment.training_data import (
    IGNORE_INDEX,
    SequenceCollator,
    TrajectoryDataset,
)


def _example(example_id="a", episode="episode-a", split="train", long=False):
    content = "Наблюдение и команда. " * (30 if long else 1)
    return {
        "schema": DATASET_SCHEMA,
        "example_id": example_id,
        "episode_id": episode,
        "split": split,
        "messages": [
            {"role": "system", "content": "Выбери действие."},
            {"role": "user", "content": content},
        ],
        "target": '{"verb":"wait","direction":{"x":0,"y":0,"z":0},"entity_id":"","amount":0}',
    }


def _dataset(root: Path, examples):
    root.mkdir(parents=True)
    payload = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in examples)
    path = root / "trajectories.jsonl"
    path.write_bytes(payload.encode("utf-8"))
    manifest = {
        "schema": DATASET_SCHEMA,
        "dataset_sha256": hashlib.sha256(payload.encode()).hexdigest(),
        "personal_data": False,
        "data_gate_passed": True,
        "training_start_allowed": False,
        "split_episodes": {"train": 1, "validation": 1, "test": 1},
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def _processor(root: Path):
    train_processor(root, StudentSpec.tiny(), examples=40, seed=42)
    from companion.embodiment.processor import ProceduralProcessor

    return ProceduralProcessor(root)


def test_only_target_and_eos_have_labels_and_padding_is_ignored(tmp_path: Path):
    data = _dataset(tmp_path / "data", [_example("a"), _example("b", "episode-b")])
    dataset = TrajectoryDataset(data, "train")
    processor = _processor(tmp_path / "processor")
    collator = SequenceCollator(processor, dataset, max_length=256)
    encoded = collator.encode(dataset[0])
    target_labels = [item for item in encoded["labels"] if item != IGNORE_INDEX]
    assert processor.decode(target_labels) == dataset[0]["target"]
    assert encoded["input_ids"][-1] == processor.config["eos_token_id"]
    assert all(item == IGNORE_INDEX for item in encoded["labels"][: -len(target_labels)])
    batch = collator([dataset[0], dataset[1]])
    assert batch["input_ids"].shape == batch["labels"].shape
    assert batch["attention_mask"].shape == batch["input_ids"].shape
    for row, mask in zip(batch["labels"], batch["attention_mask"], strict=True):
        assert all(label == IGNORE_INDEX for label, visible in zip(row, mask, strict=True) if not visible)


def test_truncation_preserves_bos_target_and_latest_observation(tmp_path: Path):
    data = _dataset(tmp_path / "data", [_example(long=True)])
    dataset = TrajectoryDataset(data, "train")
    processor = _processor(tmp_path / "processor")
    collator = SequenceCollator(processor, dataset, max_length=64)
    encoded = collator.encode(dataset[0])
    assert len(encoded["input_ids"]) == 64
    assert encoded["input_ids"][0] == processor.config["bos_token_id"]
    labels = [item for item in encoded["labels"] if item != IGNORE_INDEX]
    assert processor.decode(labels) == dataset[0]["target"]


def test_dataset_hash_and_episode_split_are_enforced(tmp_path: Path):
    data = _dataset(tmp_path / "data", [_example()])
    assert len(TrajectoryDataset(data, "train")) == 1
    with (data / "trajectories.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_example("b", "episode-b")) + "\n")
    with pytest.raises(ValueError, match="dataset_sha256"):
        TrajectoryDataset(data, "train")
    data = _dataset(
        tmp_path / "leak",
        [_example("a", "shared", "train"), _example("b", "shared", "test")],
    )
    with pytest.raises(ValueError, match="несколько split"):
        TrajectoryDataset(data, "train")


def test_image_path_cannot_escape_dataset(tmp_path: Path):
    example = {**_example(), "image_path": "../secret.png"}
    data = _dataset(tmp_path / "data", [example])
    dataset = TrajectoryDataset(data, "train")
    with pytest.raises(ValueError, match="за пределы"):
        dataset.image_path(dataset[0])
