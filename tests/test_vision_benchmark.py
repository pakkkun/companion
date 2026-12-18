"""RGB-бенчмарк: детерминизм, отсутствие утечек и честный pointing/bbox."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from companion.embodiment.vision_benchmark import (
    VISION_BENCHMARK_SCHEMA,
    bbox_iou,
    build_vision_benchmark,
    evaluate_vision_predictions,
    load_vision_examples,
    parse_bbox_response,
)


def _build(tmp_path: Path, name: str = "bench"):
    out = tmp_path / name
    manifest = build_vision_benchmark(
        out,
        counts={"train": 2, "validation": 1, "test": 1},
        width=64,
        height=48,
    )
    return out, manifest


def test_benchmark_is_deterministic_and_has_all_splits(tmp_path: Path):
    first_dir, first = _build(tmp_path, "first")
    second_dir, second = _build(tmp_path, "second")
    assert first["schema"] == VISION_BENCHMARK_SCHEMA
    assert first["split_examples"] == {"train": 2, "validation": 1, "test": 1}
    assert first["modality"] == "rgb"
    assert first["prompt_contains_entity_ids"] is False
    assert first["prompt_contains_hidden_properties"] is False
    assert first["ground_truth_is_evaluator_only"] is True
    assert first["dataset_sha256"] == second["dataset_sha256"]
    assert (first_dir / "examples.jsonl").read_bytes() == (
        second_dir / "examples.jsonl"
    ).read_bytes()
    examples = load_vision_examples(first_dir / "examples.jsonl")
    assert len(examples) == 4
    seeds = [example["seed"] for example in examples]
    assert len(seeds) == len(set(seeds))
    for example in examples:
        path = first_dir / example["image_path"]
        assert path.is_file()
        with Image.open(path) as image:
            assert image.mode == "RGB"
            assert image.size == (64, 48)
        assert example["modality"] == "rgb"
        assert example["target"] == json.dumps(
            {"bbox": example["ground_truth"]["bbox"]}, separators=(",", ":")
        )


def test_prompts_do_not_leak_entity_ids_or_hidden_properties(tmp_path: Path):
    out, _ = _build(tmp_path)
    examples = load_vision_examples(out / "examples.jsonl")
    forbidden = {"entity-a", "entity-b", "entity-c", "entity-d", "entity-e", "entity-f"}
    hidden = {"edible", "fragile", "hazard", "mass", "audible", "съедобн", "хрупк"}
    for example in examples:
        prompt = " ".join(message["content"] for message in example["messages"]).lower()
        assert not any(token in prompt for token in forbidden)
        assert not any(token in prompt for token in hidden)
        assert example["ground_truth"]["entity_id"] not in prompt
        x0, y0, x1, y1 = example["ground_truth"]["bbox"]
        assert 0 <= x0 < x1 < 64
        assert 0 <= y0 < y1 < 48
        assert example["ground_truth"]["visible_pixels"] > 0


def test_benchmark_randomizes_visible_appearance_between_scenes(tmp_path: Path):
    out = tmp_path / "varied"
    build_vision_benchmark(
        out,
        counts={"train": 8, "validation": 1, "test": 1},
        width=64,
        height=48,
    )
    examples = load_vision_examples(out / "examples.jsonl")
    prompts = {
        example["messages"][1]["content"] for example in examples if example["split"] == "train"
    }
    image_hashes = {
        (out / example["image_path"]).read_bytes()
        for example in examples
        if example["split"] == "train"
    }
    assert len(prompts) >= 2
    assert len(image_hashes) >= 2


def test_parse_bbox_and_iou():
    assert parse_bbox_response('{"bbox":[1,2,10,20]}') == (1, 2, 10, 20)
    assert parse_bbox_response('вот: {"bbox": [1.4, 2.6, 9.2, 19.5]}') == (1, 3, 9, 20)
    assert parse_bbox_response("без json") is None
    assert parse_bbox_response('{"bbox":[10,0,5,4]}') is None
    assert parse_bbox_response('{"bbox":[1,2,3]}') is None
    assert bbox_iou((0, 0, 9, 9), (0, 0, 9, 9)) == 1.0
    assert bbox_iou((0, 0, 4, 4), (5, 5, 9, 9)) == 0.0
    assert 0.0 < bbox_iou((0, 0, 9, 9), (5, 0, 14, 9)) < 1.0


def test_evaluate_vision_predictions_reports_accuracy_and_parse_failures():
    examples = [
        {
            "example_id": "a",
            "ground_truth": {"bbox": [10, 10, 20, 20]},
        },
        {
            "example_id": "b",
            "ground_truth": {"bbox": [10, 10, 20, 20]},
        },
    ]
    result = evaluate_vision_predictions(
        examples,
        {"a": '{"bbox":[10,10,20,20]}', "b": "не понял"},
    )
    assert result["examples"] == 2
    assert result["matched"] == 1
    assert result["accuracy"] == 0.5
    assert result["parse_failures"] == 1
    assert result["mean_iou"] == 0.5
