"""RGB-бенчмарк эгоцентрического зрения без текстовых ID и скрытых свойств.

Каждый пример — кадр из SimpleWorld и просьба указать bbox видимого объекта по
его цвету и форме. В промпте нет entity_id, edible/fragile/hazard и координат;
bbox в ground_truth нужен только evaluator. Разбиение train/validation/test
идёт по непересекающимся seed, новым относительно teacher-corpus.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .corpus import curriculum_world_v3
from .vision import (
    DEFAULT_FOV_DEGREES,
    DEFAULT_HEIGHT,
    DEFAULT_WIDTH,
    Appearance,
    appearance_for,
    render_observation,
)

VISION_BENCHMARK_SCHEMA = "embodiment-vision-benchmark-v1"
_VISION_SPLIT_SEEDS = {"train": 3_000_000, "validation": 4_000_000, "test": 5_000_000}
_COLOR_PALETTE: tuple[dict[str, Any], ...] = (
    {"key": "cyan", "ru_f": "бирюзовая", "ru_m": "бирюзовый", "en": "cyan", "rgb": (70, 200, 210)},
    {"key": "gray", "ru_f": "серая", "ru_m": "серый", "en": "gray", "rgb": (150, 155, 160)},
    {
        "key": "violet",
        "ru_f": "фиолетовая",
        "ru_m": "фиолетовый",
        "en": "violet",
        "rgb": (130, 90, 190),
    },
    {
        "key": "amber",
        "ru_f": "янтарная",
        "ru_m": "янтарный",
        "en": "amber",
        "rgb": (220, 160, 50),
    },
    {"key": "blue", "ru_f": "синяя", "ru_m": "синий", "en": "blue", "rgb": (70, 120, 220)},
    {"key": "green", "ru_f": "зелёная", "ru_m": "зелёный", "en": "green", "rgb": (80, 180, 90)},
    {"key": "red", "ru_f": "красная", "ru_m": "красный", "en": "red", "rgb": (210, 80, 70)},
    {"key": "white", "ru_f": "белая", "ru_m": "белый", "en": "white", "rgb": (230, 230, 225)},
    {"key": "pink", "ru_f": "розовая", "ru_m": "розовый", "en": "pink", "rgb": (220, 130, 170)},
)
_SHAPE_WORDS: dict[str, dict[str, str]] = {
    "prism": {"ru": "призма", "en": "prism"},
    "slab": {"ru": "плита", "en": "slab"},
    "beacon": {"ru": "маяк", "en": "beacon"},
}


def _visible_shape(signature: str) -> str:
    if signature == "amber_plane":
        return "slab"
    if signature == "pulse_signature":
        return "beacon"
    return "prism"
_SYSTEM_PROMPT = {
    "ru": "Ты видишь кадр из симуляции. Ответь только JSON без пояснений.",
    "en": "You see a frame from a simulation. Reply with JSON only, no explanations.",
}


@dataclass(frozen=True)
class VisionBenchmarkExample:
    example_id: str
    split: str
    seed: int
    language: str
    target_entity_id: str
    bbox: tuple[int, int, int, int]
    visible_pixels: int
    image_relative_path: str
    messages: tuple[dict[str, str], ...]
    target: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": VISION_BENCHMARK_SCHEMA,
            "example_id": self.example_id,
            "split": self.split,
            "seed": self.seed,
            "language": self.language,
            "modality": "rgb",
            "messages": [dict(message) for message in self.messages],
            "target": self.target,
            "image_path": self.image_relative_path,
            "ground_truth": {
                "entity_id": self.target_entity_id,
                "bbox": list(self.bbox),
                "visible_pixels": self.visible_pixels,
            },
        }


def _visible_name(shape: str, color: dict[str, Any], language: str) -> str:
    shape_word = _SHAPE_WORDS.get(shape)
    if shape_word is None:
        raise ValueError(f"нет видимого названия формы: {shape}")
    if language == "ru":
        adjective = color["ru_m"] if shape == "beacon" else color["ru_f"]
        return f"{adjective} {shape_word['ru']}"
    return f"{color['en']} {shape_word['en']}"


def _messages(description: str, language: str) -> tuple[dict[str, str], ...]:
    if language == "ru":
        request = (
            f"Найди на кадре объект: {description}. Верни его видимый bbox "
            'в пикселях кадра в виде {"bbox":[x0,y0,x1,y1]}.'
        )
    else:
        request = (
            f"Find the object in the frame: {description}. Return its visible bbox "
            'in frame pixels as {"bbox":[x0,y0,x1,y1]}.'
        )
    return (
        {"role": "system", "content": _SYSTEM_PROMPT[language]},
        {"role": "user", "content": request},
    )


def build_vision_example(
    *,
    split: str,
    index: int,
    seed: int,
    language: str,
    image_dir: Path,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
) -> VisionBenchmarkExample:
    world = curriculum_world_v3(seed)
    world.reset(seed=seed, episode_id=f"vision-{split}-{index:06d}")
    snapshot = world.snapshot()
    rng = random.Random(seed + 77)
    colors = list(_COLOR_PALETTE)
    rng.shuffle(colors)
    appearances: dict[str, Appearance] = {}
    entity_colors: dict[str, dict[str, Any]] = {}
    entity_signatures: dict[str, str] = {}
    for offset, item in enumerate(
        sorted(snapshot["objects"], key=lambda entry: str(entry["entity_id"]))
    ):
        if not item.get("active", True):
            continue
        entity_id = str(item["entity_id"])
        signature = str(item["signature"])
        base = appearance_for(signature)
        color = colors[offset % len(colors)]
        appearances[entity_id] = Appearance(
            width=base.width,
            depth=base.depth,
            height=base.height,
            color=tuple(color["rgb"]),
            shape=base.shape,
        )
        entity_colors[entity_id] = color
        entity_signatures[entity_id] = signature
    frame = render_observation(world, width=width, height=height, appearances=appearances)
    if not frame.targets:
        raise ValueError(f"в кадре seed={seed} нет видимых объектов")
    target = rng.choice(frame.targets)
    signature = entity_signatures[target.entity_id]
    description = _visible_name(
        _visible_shape(signature), entity_colors[target.entity_id], language
    )
    example_id = f"vision-{split}-{index:06d}"
    relative = Path("images") / f"{example_id}.png"
    image_dir.mkdir(parents=True, exist_ok=True)
    frame.image.save(image_dir / f"{example_id}.png")
    bbox = target.bbox
    return VisionBenchmarkExample(
        example_id=example_id,
        split=split,
        seed=seed,
        language=language,
        target_entity_id=target.entity_id,
        bbox=bbox,
        visible_pixels=target.visible_pixels,
        image_relative_path=str(relative).replace("\\", "/"),
        messages=_messages(description, language),
        target=json.dumps({"bbox": list(bbox)}, separators=(",", ":")),
    )


def build_vision_benchmark(
    out_dir: Path,
    *,
    counts: dict[str, int],
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    fov_degrees: float = DEFAULT_FOV_DEGREES,
) -> dict[str, Any]:
    if not counts or any(count < 1 for count in counts.values()):
        raise ValueError("counts должны быть положительными")
    out_dir.mkdir(parents=True, exist_ok=True)
    examples: list[VisionBenchmarkExample] = []
    for split in ("train", "validation", "test"):
        count = int(counts.get(split, 0))
        base = _VISION_SPLIT_SEEDS[split]
        for index in range(count):
            language = "ru" if index % 2 == 0 else "en"
            examples.append(
                build_vision_example(
                    split=split,
                    index=index,
                    seed=base + index,
                    language=language,
                    image_dir=out_dir / "images",
                    width=width,
                    height=height,
                )
            )
    payload = "".join(
        json.dumps(example.to_dict(), ensure_ascii=False) + "\n" for example in examples
    )
    data_path = out_dir / "examples.jsonl"
    data_path.write_bytes(payload.encode("utf-8"))
    manifest = {
        "schema": VISION_BENCHMARK_SCHEMA,
        "width": width,
        "height": height,
        "fov_degrees": fov_degrees,
        "modality": "rgb",
        "dataset_sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        "split_examples": {
            split: sum(1 for example in examples if example.split == split)
            for split in ("train", "validation", "test")
        },
        "languages": {
            language: sum(1 for example in examples if example.language == language)
            for language in ("ru", "en")
        },
        "prompt_contains_entity_ids": False,
        "prompt_contains_hidden_properties": False,
        "ground_truth_is_evaluator_only": True,
    }
    manifest_path = out_dir / "manifest.json"
    temporary = manifest_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(manifest_path)
    return manifest


def load_vision_examples(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def parse_bbox_response(text: str) -> tuple[int, int, int, int] | None:
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        payload = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict) or not isinstance(payload.get("bbox"), list):
        return None
    bbox = payload["bbox"]
    if len(bbox) != 4 or not all(
        isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
        for value in bbox
    ):
        return None
    x0, y0, x1, y1 = (int(round(value)) for value in bbox)
    if x1 < x0 or y1 < y0:
        return None
    return x0, y0, x1, y1


def bbox_iou(
    left: tuple[int, int, int, int], right: tuple[int, int, int, int]
) -> float:
    inter_x0 = max(left[0], right[0])
    inter_y0 = max(left[1], right[1])
    inter_x1 = min(left[2], right[2])
    inter_y1 = min(left[3], right[3])
    if inter_x1 < inter_x0 or inter_y1 < inter_y0:
        return 0.0
    intersection = (inter_x1 - inter_x0 + 1) * (inter_y1 - inter_y0 + 1)
    left_area = max(0, left[2] - left[0] + 1) * max(0, left[3] - left[1] + 1)
    right_area = max(0, right[2] - right[0] + 1) * max(0, right[3] - right[1] + 1)
    union = left_area + right_area - intersection
    return intersection / union if union > 0 else 0.0


def evaluate_vision_predictions(
    examples: list[dict[str, Any]],
    predictions: dict[str, str],
    *,
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    matched = 0
    parse_failures = 0
    ious: list[float] = []
    for example in examples:
        expected = tuple(int(value) for value in example["ground_truth"]["bbox"])
        parsed = parse_bbox_response(predictions.get(example["example_id"], ""))
        if parsed is None:
            parse_failures += 1
            ious.append(0.0)
            continue
        overlap = bbox_iou(parsed, expected)  # type: ignore[arg-type]
        ious.append(overlap)
        if overlap >= iou_threshold:
            matched += 1
    total = len(examples)
    return {
        "examples": total,
        "matched": matched,
        "accuracy": matched / total if total else 0.0,
        "mean_iou": sum(ious) / total if total else 0.0,
        "parse_failures": parse_failures,
        "iou_threshold": iou_threshold,
    }


__all__ = [
    "VISION_BENCHMARK_SCHEMA",
    "VisionBenchmarkExample",
    "bbox_iou",
    "build_vision_benchmark",
    "build_vision_example",
    "evaluate_vision_predictions",
    "load_vision_examples",
    "parse_bbox_response",
]
