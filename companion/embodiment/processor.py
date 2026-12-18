"""Собственный процедурный RU+EN tokenizer и multimodal processor студента."""

from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any

from .student import StudentSpec

_BASE_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]
_IMAGE_TOKENS = ["<image>", "<video>", "<vision_start>", "<vision_end>"]


def _corpus(seed: int, examples: int) -> list[str]:
    rng = random.Random(seed)
    signatures = ["cyan_prism", "amber_plane", "violet_prism", "glass_prism"]
    ru_templates = [
        "Выбери одно действие тела по наблюдению.",
        "Наблюдение: сигнатура {signature}, расстояние {distance}.",
        "Свойства неизвестны. Сначала осмотри объект {entity}.",
        "Команда: движение влево, затем осмотр.",
        "Энергия тела {energy}; здоровье {health}.",
        "Физический исход подтверждён: {event}.",
        "Если контекст неизвестен, не угадывай.",
        "Относительное положение: x={x}, y={y}, z={z}.",
    ]
    en_templates = [
        "Choose one embodied action from the observation.",
        "Observation: signature {signature}, distance {distance}.",
        "Properties are unknown. Inspect entity {entity} first.",
        "Command: move left, then inspect.",
        "Body energy {energy}; health {health}.",
        "Physical outcome verified: {event}.",
        "Abstain when the context is unknown.",
        "Relative position: x={x}, y={y}, z={z}.",
    ]
    events = ["contact", "inspected", "energy_transferred", "lift_failed"]
    corpus: list[str] = []
    for index in range(examples):
        values = {
            "signature": signatures[index % len(signatures)],
            "distance": round(rng.uniform(0.1, 8.0), 3),
            "entity": f"entity-{index % 17}",
            "energy": round(rng.random(), 3),
            "health": round(rng.random(), 3),
            "event": events[index % len(events)],
            "x": round(rng.uniform(-6, 6), 3),
            "y": round(rng.uniform(-6, 6), 3),
            "z": 0,
        }
        template = (ru_templates if index % 2 == 0 else en_templates)[
            index % len(ru_templates)
        ]
        corpus.append(template.format(**values))
        corpus.append(
            json.dumps(
                {
                    "verb": "move",
                    "direction": {"x": values["x"], "y": values["y"], "z": 0},
                    "entity_id": values["entity"],
                    "amount": 0,
                },
                ensure_ascii=False,
            )
        )
    return corpus


def train_processor(
    output_dir: Path,
    spec: StudentSpec | None = None,
    *,
    seed: int = 1701,
    examples: int = 4000,
) -> dict[str, Any]:
    """Обучить tokenizer только на процедурных данных, без teacher output."""
    from tokenizers import ByteLevelBPETokenizer

    spec = spec or StudentSpec()
    output_dir.mkdir(parents=True, exist_ok=True)
    corpus = _corpus(seed, examples)
    tokenizer = ByteLevelBPETokenizer(add_prefix_space=False)
    tokenizer.train_from_iterator(
        corpus,
        vocab_size=spec.vocab_size - len(_IMAGE_TOKENS),
        min_frequency=2,
        special_tokens=_BASE_TOKENS,
    )
    # Маленький корпус может не набрать целевой vocab. Зарезервированные ID
    # нужны, чтобы multimodal special tokens совпали с config студента.
    target = spec.vocab_size - len(_IMAGE_TOKENS)
    missing = target - tokenizer.get_vocab_size()
    if missing < 0:
        raise ValueError("tokenizer превысил размер словаря студента")
    tokenizer.add_tokens([f"<reserved_{index}>" for index in range(missing)])
    if tokenizer.get_vocab_size() != target:
        raise ValueError("не удалось выровнять словарь студента")
    tokenizer.add_special_tokens(_IMAGE_TOKENS)
    tokenizer_path = output_dir / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))
    config = {
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
        "image_token_id": spec.image_token_id,
        "video_token_id": spec.vocab_size - 3,
        "vision_start_token_id": spec.vocab_size - 2,
        "vision_end_token_id": spec.vocab_size - 1,
        "vocab_size": spec.vocab_size,
        "patch_size": 16,
        "temporal_patch_size": 2,
        "spatial_merge_size": 2,
        "image_mean": 0.5,
        "image_std": 0.5,
    }
    (output_dir / "processor_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    digest = hashlib.sha256("\n".join(corpus).encode("utf-8")).hexdigest()
    manifest = {
        "source": "procedural_project_ru_en",
        "seed": seed,
        "examples": len(corpus),
        "corpus_sha256": digest,
        "teacher_outputs": False,
        "political_examples": 0,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (output_dir / "processor_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


class ProceduralProcessor:
    """Минимальный processor для обучения и smoke, не drop-in Qwen API."""

    def __init__(self, root: Path) -> None:
        from tokenizers import Tokenizer

        self.root = root
        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.config = json.loads((root / "processor_config.json").read_text())

    def encode(self, text: str) -> list[int]:
        return [
            int(self.config["bos_token_id"]),
            *self.tokenizer.encode(text).ids,
            int(self.config["eos_token_id"]),
        ]

    def decode(self, token_ids: list[int]) -> str:
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)

    def prepare(self, text: str, image: Any = None) -> dict[str, Any]:
        text_ids = self.encode(text)
        result: dict[str, Any] = {
            "input_ids": text_ids,
            "mm_token_type_ids": [0] * len(text_ids),
        }
        if image is None:
            return result
        pixels, grid = self.image_to_patches(image)
        image_tokens = (grid[0][1] * grid[0][2]) // 4
        ids = [int(self.config["bos_token_id"])]
        ids.extend([int(self.config["image_token_id"])] * image_tokens)
        ids.extend(text_ids[1:])
        result["input_ids"] = ids
        result["mm_token_type_ids"] = (
            [0] + [1] * image_tokens + [0] * (len(text_ids) - 1)
        )
        result["pixel_values"] = pixels
        result["image_grid_thw"] = grid
        return result

    def image_to_patches(self, image: Any) -> tuple[Any, list[list[int]]]:
        import numpy as np
        from PIL import Image

        if not isinstance(image, Image.Image):
            raise TypeError("ожидалось PIL.Image")
        rgb = image.convert("RGB")
        width = max(32, ((rgb.width + 31) // 32) * 32)
        height = max(32, ((rgb.height + 31) // 32) * 32)
        rgb = rgb.resize((width, height), Image.Resampling.BILINEAR)
        array = np.asarray(rgb, dtype=np.float32) / 255.0
        array = (array - self.config["image_mean"]) / self.config["image_std"]
        patches = []
        for top in range(0, height, 16):
            for left in range(0, width, 16):
                patch = array[top : top + 16, left : left + 16, :]
                channels_first = patch.transpose(2, 0, 1)
                temporal = np.stack([channels_first, channels_first], axis=1)
                patches.append(temporal.reshape(-1))
        grid = [[1, height // 16, width // 16]]
        return np.asarray(patches, dtype=np.float32), grid


__all__ = ["ProceduralProcessor", "train_processor"]
