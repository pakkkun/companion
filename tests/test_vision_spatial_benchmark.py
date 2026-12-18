"""Spatial RGB-бенчмарк: планы front/middle/back и порядок по глубине."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from companion.embodiment.vision_benchmark import (
    VISION_SPATIAL_SCHEMA,
    build_spatial_benchmark,
    evaluate_spatial_predictions,
    load_vision_examples,
    parse_spatial_response,
)


def _build(tmp_path: Path, name: str = "spatial"):
    out = tmp_path / name
    manifest = build_spatial_benchmark(
        out,
        counts={"train": 3, "validation": 1, "test": 1},
        width=64,
        height=48,
    )
    return out, manifest


def test_spatial_benchmark_is_deterministic_and_grounded(tmp_path: Path):
    first_dir, first = _build(tmp_path, "first")
    second_dir, second = _build(tmp_path, "second")
    assert first["schema"] == VISION_SPATIAL_SCHEMA
    assert first["task"] == "depth_layering_and_ordering"
    assert first["modality"] == "rgb"
    assert first["objects_grounded"] is True
    assert first["split_examples"] == {"train": 3, "validation": 1, "test": 1}
    assert first["prompt_contains_entity_ids"] is False
    assert first["prompt_contains_hidden_properties"] is False
    assert first["ground_truth_is_evaluator_only"] is True
    assert first["dataset_sha256"] == second["dataset_sha256"]
    assert (first_dir / "examples.jsonl").read_bytes() == (
        second_dir / "examples.jsonl"
    ).read_bytes()
    examples = load_vision_examples(first_dir / "examples.jsonl")
    assert len(examples) == 5
    assert len({example["seed"] for example in examples}) == 5
    for example in examples:
        with Image.open(first_dir / example["image_path"]) as image:
            assert image.mode == "RGB"
            assert image.size == (64, 48)
        objects = example["ground_truth"]["objects"]
        layers = {item["layer"] for item in objects}
        assert layers == {"front", "middle", "back"}
        by_layer: dict[str, list[float]] = {}
        for item in objects:
            by_layer.setdefault(item["layer"], []).append(float(item["distance_m"]))
            x0, y0, x1, y1 = item["bbox"]
            assert 0 <= x0 < x1 < 64
            assert 0 <= y0 < y1 < 48
            assert item["visible_pixels"] > 0
            assert all(value > 0 for value in item["dimensions_m"])
        assert max(by_layer["front"]) < min(by_layer["middle"])
        assert max(by_layer["middle"]) < min(by_layer["back"])
        ordered = sorted(objects, key=lambda item: item["distance_m"])
        expected_target = {
            "objects": [
                {"bbox": item["bbox"], "layer": item["layer"]} for item in ordered
            ]
        }
        assert json.loads(example["target"]) == expected_target


def test_spatial_prompts_do_not_leak_ids_or_hidden_properties(tmp_path: Path):
    out, _ = _build(tmp_path)
    examples = load_vision_examples(out / "examples.jsonl")
    forbidden = {"entity-a", "entity-b", "entity-c", "entity-d", "entity-e", "entity-f"}
    hidden = {
        "edible",
        "fragile",
        "hazard",
        "mass",
        "audible",
        "distance",
        "съедобн",
        "хрупк",
    }
    for example in examples:
        prompt = " ".join(message["content"] for message in example["messages"]).lower()
        assert not any(token in prompt for token in forbidden)
        assert not any(token in prompt for token in hidden)
        assert "bbox" in prompt
        assert "layer" in prompt
        if example["language"] == "ru":
            assert "front" in prompt and "middle" in prompt and "back" in prompt


def test_parse_spatial_response_requires_valid_objects_and_layers():
    text = (
        '{"objects":[{"bbox":[1,2,10,20],"layer":"Front"},'
        '{"bbox":[30,4,40,18],"layer":"back"}]}'
    )
    assert parse_spatial_response(text) == [
        ((1, 2, 10, 20), "front"),
        ((30, 4, 40, 18), "back"),
    ]
    assert parse_spatial_response('{"objects":[]}') == []
    assert parse_spatial_response("не json") is None
    assert parse_spatial_response('{"objects":[{"bbox":[1,2,3],"layer":"front"}]}') is None
    assert (
        parse_spatial_response(
            '{"objects":[{"bbox":[1,2,3,4],"layer":"middle-ground"}]}'
        )
        is None
    )
    assert parse_spatial_response('{"objects":"нет"}') is None


def _spatial_example() -> dict:
    return {
        "example_id": "e1",
        "ground_truth": {
            "objects": [
                {
                    "entity_id": "entity-a",
                    "bbox": [0, 0, 10, 10],
                    "layer": "front",
                    "distance_m": 2.0,
                },
                {
                    "entity_id": "entity-b",
                    "bbox": [20, 0, 30, 10],
                    "layer": "back",
                    "distance_m": 4.0,
                },
            ]
        },
    }


def test_evaluate_spatial_predictions_scores_layers_and_order():
    example = _spatial_example()
    correct = {
        "e1": (
            '{"objects":[{"bbox":[0,0,10,10],"layer":"front"},'
            '{"bbox":[20,0,30,10],"layer":"back"}]}'
        )
    }
    result = evaluate_spatial_predictions([example], correct)
    assert result["detection_recall"] == 1.0
    assert result["layer_accuracy"] == 1.0
    assert result["pairwise_depth_accuracy"] == 1.0
    assert result["scene_accuracy"] == 1.0
    assert result["extra_predictions"] == 0

    swapped = {
        "e1": (
            '{"objects":[{"bbox":[20,0,30,10],"layer":"back"},'
            '{"bbox":[0,0,10,10],"layer":"front"}]}'
        )
    }
    result = evaluate_spatial_predictions([example], swapped)
    assert result["layer_accuracy"] == 1.0
    assert result["pairwise_depth_accuracy"] == 0.0
    assert result["exact_scenes"] == 0

    wrong_layer = {
        "e1": (
            '{"objects":[{"bbox":[0,0,10,10],"layer":"middle"},'
            '{"bbox":[20,0,30,10],"layer":"back"}]}'
        )
    }
    result = evaluate_spatial_predictions([example], wrong_layer)
    assert result["layer_correct"] == 1
    assert result["layer_accuracy"] == 0.5
    assert result["pairwise_depth_accuracy"] == 1.0
    assert result["scene_accuracy"] == 0.0


def test_evaluate_spatial_predictions_counts_parse_failures_and_extra_boxes():
    example = _spatial_example()
    result = evaluate_spatial_predictions([example], {"e1": "не понял"})
    assert result["parse_failures"] == 1
    assert result["detection_recall"] == 0.0
    assert result["scene_accuracy"] == 0.0

    extra = {
        "e1": (
            '{"objects":[{"bbox":[0,0,10,10],"layer":"front"},'
            '{"bbox":[20,0,30,10],"layer":"back"},'
            '{"bbox":[50,0,60,10],"layer":"front"}]}'
        )
    }
    result = evaluate_spatial_predictions([example], extra)
    assert result["matched"] == 2
    assert result["extra_predictions"] == 1
    assert result["layer_accuracy"] == 1.0
    assert result["pairwise_depth_accuracy"] == 1.0
    assert result["exact_scenes"] == 0
