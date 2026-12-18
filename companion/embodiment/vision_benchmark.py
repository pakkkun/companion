"""RGB-бенчмарки эгоцентрического зрения без текстовых ID и скрытых свойств.

Два независимых gate:
- pointing: найти объект по цвету/форме и вернуть его 2D bbox;
- spatial: разложить видимые объекты по планам front/middle/back, упорядочить
  от ближнего к дальнему и тем самым прочитать 3D-раскладку сцены.

В промптах нет entity_id, edible/fragile/hazard и координат; ground truth нужен
только evaluator. Split-ы идут по непересекающимся seed вне teacher-corpus.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .contracts import Vec3
from .simple_world import ObjectSpec, SimpleWorld
from .vision import (
    DEFAULT_EYE_HEIGHT,
    DEFAULT_FOV_DEGREES,
    DEFAULT_HEIGHT,
    DEFAULT_WIDTH,
    Appearance,
    render_rgb,
)

VISION_BENCHMARK_SCHEMA = "embodiment-vision-benchmark-v1"
VISION_SPATIAL_SCHEMA = "embodiment-vision-spatial-benchmark-v1"
VISION_SCENE_GENERATOR = "randomized-egocentric-v2"
VISION_SPATIAL_SCENE_GENERATOR = "randomized-egocentric-spatial-v1"
_VISION_SPLIT_SEEDS = {"train": 3_000_000, "validation": 4_000_000, "test": 5_000_000}
_SPATIAL_SPLIT_SEEDS = {
    "train": 10_000_000,
    "validation": 11_000_000,
    "test": 12_000_000,
}
_ENTITY_IDS = ("entity-a", "entity-b", "entity-c", "entity-d", "entity-e", "entity-f")
_SHAPE_DIMENSIONS: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {
    "prism": ((0.35, 0.75), (0.45, 1.2)),
    "slab": ((0.6, 1.1), (0.06, 0.15)),
    "beacon": ((0.25, 0.45), (0.8, 1.35)),
}
_SPATIAL_LAYERS = ("front", "middle", "back")
_SPATIAL_LAYER_BANDS_M: dict[str, tuple[float, float]] = {
    "front": (1.5, 2.2),
    "middle": (2.6, 3.3),
    "back": (3.8, 4.6),
}
_SPATIAL_MIN_PAIR_GAP_M = 0.3
_SPATIAL_SCENE_ATTEMPTS = 24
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
            "task": "pointing_bbox",
            "messages": [dict(message) for message in self.messages],
            "target": self.target,
            "image_path": self.image_relative_path,
            "ground_truth": {
                "entity_id": self.target_entity_id,
                "bbox": list(self.bbox),
                "visible_pixels": self.visible_pixels,
            },
        }


@dataclass(frozen=True)
class SpatialObjectTruth:
    entity_id: str
    bbox: tuple[int, int, int, int]
    layer: str
    distance_m: float
    visible_pixels: int
    dimensions_m: tuple[float, float, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "bbox": list(self.bbox),
            "layer": self.layer,
            "distance_m": round(self.distance_m, 6),
            "visible_pixels": self.visible_pixels,
            "dimensions_m": [round(value, 6) for value in self.dimensions_m],
        }


@dataclass(frozen=True)
class SpatialBenchmarkExample:
    example_id: str
    split: str
    seed: int
    language: str
    image_relative_path: str
    messages: tuple[dict[str, str], ...]
    objects: tuple[SpatialObjectTruth, ...]
    target: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": VISION_SPATIAL_SCHEMA,
            "example_id": self.example_id,
            "split": self.split,
            "seed": self.seed,
            "language": self.language,
            "modality": "rgb",
            "task": "depth_layering_and_ordering",
            "messages": [dict(message) for message in self.messages],
            "target": self.target,
            "image_path": self.image_relative_path,
            "ground_truth": {
                "objects": [item.to_dict() for item in self.objects],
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


def _spatial_messages(language: str) -> tuple[dict[str, str], ...]:
    if language == "ru":
        request = (
            "Разбери видимые объекты по планам и глубине. Верни только JSON вида "
            '{"objects":[{"bbox":[x0,y0,x1,y1],"layer":"front|middle|back"}]}, '
            "где объекты идут от ближайшего к самому дальнему. front — передний "
            "план, middle — средний, back — задний. Не поясняй."
        )
    else:
        request = (
            "Resolve the visible objects by depth plane. Return only JSON like "
            '{"objects":[{"bbox":[x0,y0,x1,y1],"layer":"front|middle|back"}]}, '
            "ordered from nearest to farthest. front is the foreground, middle the "
            "midground, back the background. Do not explain."
        )
    return (
        {"role": "system", "content": _SYSTEM_PROMPT[language]},
        {"role": "user", "content": request},
    )


def _random_appearance(rng: random.Random, color: dict[str, Any]) -> Appearance:
    shape = rng.choice(("prism", "slab", "beacon"))
    width_range, height_range = _SHAPE_DIMENSIONS[shape]
    return Appearance(
        width=round(rng.uniform(*width_range), 3),
        depth=round(rng.uniform(*width_range), 3),
        height=round(rng.uniform(*height_range), 3),
        color=tuple(color["rgb"]),
        shape=shape,
    )


def _hidden_properties(rng: random.Random) -> dict[str, Any]:
    return {
        "mass": rng.uniform(0.2, 6.0),
        "edible": rng.random() < 0.35,
        "fragile": rng.random() < 0.25,
        "hazard": rng.choice((0.0, 0.0, 0.2)),
        "audible": rng.random() < 0.3,
    }


def _scene_snapshot(
    seed: int,
) -> tuple[dict[str, Any], dict[str, Appearance], dict[str, dict[str, Any]]]:
    """Новая раскладка, случайный ракурс и внешний вид, не зависящие от v3."""
    rng = random.Random(seed ^ 0x5EED)
    ids = list(_ENTITY_IDS)
    rng.shuffle(ids)
    count = rng.randint(4, len(ids))
    colors = list(_COLOR_PALETTE)
    rng.shuffle(colors)
    heading = rng.uniform(-math.pi, math.pi)
    base = (rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6))
    placements: list[tuple[float, float]] = []
    objects: list[ObjectSpec] = []
    appearances: dict[str, Appearance] = {}
    entity_meta: dict[str, dict[str, Any]] = {}
    for index, entity_id in enumerate(ids[:count]):
        color = colors[index % len(colors)]
        appearance = _random_appearance(rng, color)
        for _ in range(32):
            radius = rng.uniform(1.7, 4.6)
            if index < max(2, count - 2):
                offset = rng.uniform(-0.42, 0.42)
            else:
                offset = rng.uniform(-math.pi, math.pi)
            x = base[0] + radius * math.cos(heading + offset)
            y = base[1] + radius * math.sin(heading + offset)
            if all((x - px) ** 2 + (y - py) ** 2 >= 1.1**2 for px, py in placements):
                placements.append((x, y))
                break
        else:
            continue
        z = rng.uniform(0.0, 0.25)
        hidden = _hidden_properties(rng)
        objects.append(
            ObjectSpec(
                entity_id=entity_id,
                signature=f"bench_{appearance.shape}",
                position=Vec3(x, y, z),
                **hidden,
            )
        )
        appearances[entity_id] = appearance
        entity_meta[entity_id] = {"color": color, "shape": appearance.shape}
    world = SimpleWorld(tuple(objects))
    world.reset(seed=0, episode_id=f"vision-scene-{seed}")
    snapshot = world.snapshot()
    snapshot["body"]["position"] = {"x": base[0], "y": base[1], "z": 0.0}
    snapshot["body"]["heading"] = heading
    snapshot["seed"] = seed
    return snapshot, appearances, entity_meta


def _spatial_scene(
    seed: int,
    *,
    width: int,
    height: int,
    fov_degrees: float,
) -> tuple[dict[str, Any], dict[str, Appearance], dict[str, dict[str, Any]], Any]:
    for attempt in range(_SPATIAL_SCENE_ATTEMPTS):
        rng = random.Random((seed + attempt * 1_000_003) ^ 0x51A7)
        ids = list(_ENTITY_IDS)
        rng.shuffle(ids)
        count = rng.randint(3, 5)
        layers = list(_SPATIAL_LAYERS) + [
            rng.choice(_SPATIAL_LAYERS) for _ in range(count - 3)
        ]
        rng.shuffle(layers)
        colors = list(_COLOR_PALETTE)
        rng.shuffle(colors)
        heading = rng.uniform(-math.pi, math.pi)
        base = (rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6))
        if count == 1:
            angles = [0.0]
        else:
            step = 1.5 / (count - 1)
            angles = [
                -0.75 + step * index + rng.uniform(-0.1, 0.1) for index in range(count)
            ]
        objects: list[ObjectSpec] = []
        appearances: dict[str, Appearance] = {}
        entity_meta: dict[str, dict[str, Any]] = {}
        for index in range(count):
            entity_id = ids[index]
            layer = layers[index]
            low, high = _SPATIAL_LAYER_BANDS_M[layer]
            radius = rng.uniform(low, high)
            x = base[0] + radius * math.cos(heading + angles[index])
            y = base[1] + radius * math.sin(heading + angles[index])
            color = colors[index % len(colors)]
            appearance = _random_appearance(rng, color)
            hidden = _hidden_properties(rng)
            objects.append(
                ObjectSpec(
                    entity_id=entity_id,
                    signature=f"bench_{appearance.shape}",
                    position=Vec3(x, y, 0.0),
                    **hidden,
                )
            )
            appearances[entity_id] = appearance
            entity_meta[entity_id] = {
                "color": color,
                "shape": appearance.shape,
                "layer": layer,
            }
        world = SimpleWorld(tuple(objects))
        world.reset(seed=0, episode_id=f"vision-spatial-scene-{seed}")
        snapshot = world.snapshot()
        snapshot["body"]["position"] = {"x": base[0], "y": base[1], "z": 0.0}
        snapshot["body"]["heading"] = heading
        snapshot["seed"] = seed
        frame = render_rgb(
            snapshot,
            width=width,
            height=height,
            fov_degrees=fov_degrees,
            appearances=appearances,
        )
        visible_ids = {target.entity_id for target in frame.targets}
        if len(visible_ids) == len(objects) and {
            entity_meta[entity_id]["layer"] for entity_id in visible_ids
        } == set(_SPATIAL_LAYERS):
            return snapshot, appearances, entity_meta, frame
    raise ValueError(f"не удалось построить трёхплановую сцену для seed={seed}")


def build_vision_example(
    *,
    split: str,
    index: int,
    seed: int,
    language: str,
    image_dir: Path,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    fov_degrees: float = DEFAULT_FOV_DEGREES,
) -> VisionBenchmarkExample:
    snapshot, appearances, entity_meta = _scene_snapshot(seed)
    frame = render_rgb(
        snapshot,
        width=width,
        height=height,
        fov_degrees=fov_degrees,
        appearances=appearances,
    )
    if not frame.targets:
        raise ValueError(f"в кадре seed={seed} нет видимых объектов")
    rng = random.Random(seed + 77)
    target = rng.choice(frame.targets)
    meta = entity_meta[target.entity_id]
    description = _visible_name(str(meta["shape"]), meta["color"], language)
    example_id = f"vision-{split}-{index:06d}"
    relative = Path("images") / f"{example_id}.png"
    image_dir.mkdir(parents=True, exist_ok=True)
    frame.image.save(image_dir / f"{example_id}.png")
    return VisionBenchmarkExample(
        example_id=example_id,
        split=split,
        seed=seed,
        language=language,
        target_entity_id=target.entity_id,
        bbox=target.bbox,
        visible_pixels=target.visible_pixels,
        image_relative_path=str(relative).replace("\\", "/"),
        messages=_messages(description, language),
        target=json.dumps({"bbox": list(target.bbox)}, separators=(",", ":")),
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
                    fov_degrees=fov_degrees,
                )
            )
    payload = "".join(
        json.dumps(example.to_dict(), ensure_ascii=False) + "\n" for example in examples
    )
    (out_dir / "examples.jsonl").write_bytes(payload.encode("utf-8"))
    manifest = {
        "schema": VISION_BENCHMARK_SCHEMA,
        "task": "pointing_bbox",
        "width": width,
        "height": height,
        "fov_degrees": fov_degrees,
        "modality": "rgb",
        "scene_generator": VISION_SCENE_GENERATOR,
        "viewpoint_randomized": True,
        "layout_randomized": True,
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
    temporary.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(manifest_path)
    return manifest


def build_spatial_example(
    *,
    split: str,
    index: int,
    seed: int,
    language: str,
    image_dir: Path,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    fov_degrees: float = DEFAULT_FOV_DEGREES,
) -> SpatialBenchmarkExample:
    _, _, entity_meta, frame = _spatial_scene(
        seed, width=width, height=height, fov_degrees=fov_degrees
    )
    example_id = f"vision-spatial-{split}-{index:06d}"
    relative = Path("images") / f"{example_id}.png"
    image_dir.mkdir(parents=True, exist_ok=True)
    frame.image.save(image_dir / f"{example_id}.png")
    ordered = sorted(frame.targets, key=lambda target: (target.distance, target.entity_id))
    objects = tuple(
        SpatialObjectTruth(
            entity_id=target.entity_id,
            bbox=target.bbox,
            layer=str(entity_meta[target.entity_id]["layer"]),
            distance_m=target.distance,
            visible_pixels=target.visible_pixels,
            dimensions_m=target.dimensions,
        )
        for target in ordered
    )
    target_payload = {
        "objects": [
            {"bbox": list(target.bbox), "layer": entity_meta[target.entity_id]["layer"]}
            for target in ordered
        ]
    }
    return SpatialBenchmarkExample(
        example_id=example_id,
        split=split,
        seed=seed,
        language=language,
        image_relative_path=str(relative).replace("\\", "/"),
        messages=_spatial_messages(language),
        objects=objects,
        target=json.dumps(target_payload, ensure_ascii=False, separators=(",", ":")),
    )


def build_spatial_benchmark(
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
    examples: list[SpatialBenchmarkExample] = []
    for split in ("train", "validation", "test"):
        count = int(counts.get(split, 0))
        base = _SPATIAL_SPLIT_SEEDS[split]
        for index in range(count):
            language = "ru" if index % 2 == 0 else "en"
            examples.append(
                build_spatial_example(
                    split=split,
                    index=index,
                    seed=base + index,
                    language=language,
                    image_dir=out_dir / "images",
                    width=width,
                    height=height,
                    fov_degrees=fov_degrees,
                )
            )
    payload = "".join(
        json.dumps(example.to_dict(), ensure_ascii=False) + "\n" for example in examples
    )
    (out_dir / "examples.jsonl").write_bytes(payload.encode("utf-8"))
    manifest = {
        "schema": VISION_SPATIAL_SCHEMA,
        "task": "depth_layering_and_ordering",
        "width": width,
        "height": height,
        "fov_degrees": fov_degrees,
        "modality": "rgb",
        "scene_generator": VISION_SPATIAL_SCENE_GENERATOR,
        "viewpoint_randomized": True,
        "layout_randomized": True,
        "objects_grounded": True,
        "camera_eye_height_m": DEFAULT_EYE_HEIGHT,
        "layer_bands_m": {
            layer: list(band) for layer, band in _SPATIAL_LAYER_BANDS_M.items()
        },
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
        "evaluation": {
            "metrics": [
                "detection_recall",
                "layer_accuracy",
                "pairwise_depth_accuracy",
                "scene_accuracy",
            ],
            "iou_threshold": 0.5,
            "min_pair_gap_m": _SPATIAL_MIN_PAIR_GAP_M,
        },
    }
    manifest_path = out_dir / "manifest.json"
    temporary = manifest_path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(manifest_path)
    return manifest


def load_vision_examples(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _coerce_bbox(raw: Any) -> tuple[int, int, int, int] | None:
    if not isinstance(raw, list) or len(raw) != 4:
        return None
    if not all(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        for value in raw
    ):
        return None
    x0, y0, x1, y1 = (int(round(value)) for value in raw)
    if x1 < x0 or y1 < y0:
        return None
    return x0, y0, x1, y1


def parse_bbox_response(text: str) -> tuple[int, int, int, int] | None:
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        payload = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    return _coerce_bbox(payload.get("bbox"))


def parse_spatial_response(
    text: str,
) -> list[tuple[tuple[int, int, int, int], str]] | None:
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        payload = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict) or not isinstance(payload.get("objects"), list):
        return None
    parsed: list[tuple[tuple[int, int, int, int], str]] = []
    for item in payload["objects"]:
        if not isinstance(item, dict):
            return None
        bbox = _coerce_bbox(item.get("bbox"))
        layer = item.get("layer")
        if bbox is None or not isinstance(layer, str):
            return None
        normalized = layer.strip().lower()
        if normalized not in _SPATIAL_LAYERS:
            return None
        parsed.append((bbox, normalized))
    return parsed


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


def _match_objects(
    predictions: list[tuple[tuple[int, int, int, int], str]],
    truths: list[dict[str, Any]],
    iou_threshold: float,
) -> list[tuple[int, int]]:
    candidates: list[tuple[float, int, int]] = []
    for pred_index, (pred_box, _) in enumerate(predictions):
        for truth_index, truth in enumerate(truths):
            truth_box = tuple(int(value) for value in truth["bbox"])
            overlap = bbox_iou(pred_box, truth_box)  # type: ignore[arg-type]
            if overlap >= iou_threshold:
                candidates.append((overlap, pred_index, truth_index))
    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    used_predictions: set[int] = set()
    used_truths: set[int] = set()
    matches: list[tuple[int, int]] = []
    for _, pred_index, truth_index in candidates:
        if pred_index in used_predictions or truth_index in used_truths:
            continue
        used_predictions.add(pred_index)
        used_truths.add(truth_index)
        matches.append((pred_index, truth_index))
    matches.sort()
    return matches


def evaluate_spatial_predictions(
    examples: list[dict[str, Any]],
    predictions: dict[str, str],
    *,
    iou_threshold: float = 0.5,
    min_pair_gap_m: float = _SPATIAL_MIN_PAIR_GAP_M,
) -> dict[str, Any]:
    parse_failures = 0
    gt_objects = 0
    matched = 0
    extra_predictions = 0
    layer_correct = 0
    order_pairs = 0
    order_correct = 0
    exact_scenes = 0
    for example in examples:
        truths = example["ground_truth"]["objects"]
        gt_objects += len(truths)
        parsed = parse_spatial_response(predictions.get(example["example_id"], ""))
        if parsed is None:
            parse_failures += 1
            continue
        matches = _match_objects(parsed, truths, iou_threshold)
        matched += len(matches)
        extra_predictions += max(0, len(parsed) - len(matches))
        scene_layers_ok = len(matches) == len(truths) == len(parsed)
        for pred_index, truth_index in matches:
            predicted_layer = parsed[pred_index][1]
            truth_layer = str(truths[truth_index]["layer"]).lower()
            if predicted_layer == truth_layer:
                layer_correct += 1
            else:
                scene_layers_ok = False
        scene_order_ok = True
        for (pred_a, truth_a), (pred_b, truth_b) in itertools.combinations(matches, 2):
            distance_a = float(truths[truth_a]["distance_m"])
            distance_b = float(truths[truth_b]["distance_m"])
            if abs(distance_a - distance_b) < min_pair_gap_m:
                continue
            order_pairs += 1
            truth_unordered = distance_a < distance_b
            predicted_unordered = pred_a < pred_b
            if truth_unordered == predicted_unordered:
                order_correct += 1
            else:
                scene_order_ok = False
        if scene_layers_ok and scene_order_ok:
            exact_scenes += 1
    total = len(examples)
    return {
        "examples": total,
        "parse_failures": parse_failures,
        "gt_objects": gt_objects,
        "matched": matched,
        "extra_predictions": extra_predictions,
        "detection_recall": matched / gt_objects if gt_objects else 0.0,
        "layer_correct": layer_correct,
        "layer_accuracy": layer_correct / matched if matched else 0.0,
        "order_pairs": order_pairs,
        "order_correct": order_correct,
        "pairwise_depth_accuracy": order_correct / order_pairs if order_pairs else 0.0,
        "exact_scenes": exact_scenes,
        "scene_accuracy": exact_scenes / total if total else 0.0,
        "iou_threshold": iou_threshold,
        "min_pair_gap_m": min_pair_gap_m,
    }


__all__ = [
    "VISION_BENCHMARK_SCHEMA",
    "VISION_SCENE_GENERATOR",
    "VISION_SPATIAL_SCHEMA",
    "VISION_SPATIAL_SCENE_GENERATOR",
    "SpatialBenchmarkExample",
    "SpatialObjectTruth",
    "VisionBenchmarkExample",
    "bbox_iou",
    "build_spatial_benchmark",
    "build_spatial_example",
    "build_vision_benchmark",
    "build_vision_example",
    "evaluate_spatial_predictions",
    "evaluate_vision_predictions",
    "load_vision_examples",
    "parse_bbox_response",
    "parse_spatial_response",
]
