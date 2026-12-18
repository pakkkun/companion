"""Проверенный JSONL → target-only text/multimodal batches студента."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .distillation import DATASET_SCHEMA
from .processor import ProceduralProcessor

IGNORE_INDEX = -100


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TrajectoryDataset:
    """Маленький JSONL читается целиком; большой corpus позже получит index/shard."""

    def __init__(self, root: Path, split: str) -> None:
        if split not in {"train", "validation", "test"}:
            raise ValueError("неизвестный split")
        self.root = root.resolve()
        self.split = split
        self.manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        data_path = root / "trajectories.jsonl"
        if _sha256(data_path) != self.manifest.get("dataset_sha256"):
            raise ValueError("dataset_sha256 не совпадает: данные изменились")
        examples = [
            json.loads(line)
            for line in data_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        episode_splits: dict[str, str] = {}
        self.examples: list[dict[str, Any]] = []
        for example in examples:
            if example.get("schema") != DATASET_SCHEMA:
                raise ValueError("неподдерживаемая schema примера")
            episode = str(example["episode_id"])
            example_split = str(example["split"])
            if episode_splits.setdefault(episode, example_split) != example_split:
                raise ValueError("эпизод попал в несколько split")
            if example_split == split:
                self.examples.append(example)
        if not self.examples:
            raise ValueError(f"split {split} пуст")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.examples[index]

    def image_path(self, example: dict[str, Any]) -> Path | None:
        relative = example.get("image_path")
        if not relative:
            return None
        path = (self.root / str(relative)).resolve()
        try:
            path.relative_to(self.root)
        except ValueError as exc:
            raise ValueError("image_path выходит за пределы dataset") from exc
        if not path.is_file():
            raise ValueError(f"изображение не найдено: {relative}")
        return path


def format_prompt(messages: list[dict[str, Any]]) -> str:
    """Единый plain-text chat format собственного processor, без чужого template."""
    parts: list[str] = []
    for message in messages:
        role = str(message.get("role", ""))
        content = message.get("content")
        if role not in {"system", "user", "assistant"} or not isinstance(content, str):
            raise ValueError("повреждённое chat message")
        parts.append(f"{role.upper()}\n{content}\n")
    parts.append("ASSISTANT\n")
    return "".join(parts)


class SequenceCollator:
    """Loss только на target; BOS, image и последний контекст сохраняются при truncation."""

    def __init__(
        self,
        processor: ProceduralProcessor,
        dataset: TrajectoryDataset,
        *,
        max_length: int,
    ) -> None:
        if max_length < 16:
            raise ValueError("max_length слишком мал")
        self.processor = processor
        self.dataset = dataset
        self.max_length = max_length

    def _load_image(self, example: dict[str, Any]) -> Any:
        from PIL import Image

        path = self.dataset.image_path(example)
        if path is None:
            return None
        with Image.open(path) as image:
            return image.convert("RGB").copy()

    def _truncate_prompt(self, prepared: dict[str, Any], budget: int) -> None:
        ids = prepared["input_ids"]
        types = prepared["mm_token_type_ids"]
        if len(ids) <= budget:
            return
        prefix_length = 1 + sum(types)
        tail_budget = budget - prefix_length
        if tail_budget < 1:
            raise ValueError("target и image tokens не оставляют места контексту")
        prepared["input_ids"] = ids[:prefix_length] + ids[prefix_length:][-tail_budget:]
        prepared["mm_token_type_ids"] = (
            types[:prefix_length] + types[prefix_length:][-tail_budget:]
        )

    def encode(self, example: dict[str, Any]) -> dict[str, Any]:
        prompt = format_prompt(example["messages"])
        prepared = self.processor.prepare(prompt, self._load_image(example))
        # prepare добавляет EOS к prompt; в обучении EOS должен следовать за target.
        prepared["input_ids"] = prepared["input_ids"][:-1]
        prepared["mm_token_type_ids"] = prepared["mm_token_type_ids"][:-1]
        target_ids = [
            *self.processor.tokenizer.encode(str(example["target"])).ids,
            int(self.processor.config["eos_token_id"]),
        ]
        budget = self.max_length - len(target_ids)
        if budget < 2:
            raise ValueError("target длиннее max_length")
        self._truncate_prompt(prepared, budget)
        prompt_length = len(prepared["input_ids"])
        prepared["labels"] = [IGNORE_INDEX] * prompt_length + target_ids
        prepared["input_ids"] = prepared["input_ids"] + target_ids
        prepared["mm_token_type_ids"] = prepared["mm_token_type_ids"] + [0] * len(
            target_ids
        )
        return prepared

    def __call__(self, examples: list[dict[str, Any]]) -> dict[str, Any]:
        import numpy as np
        import torch

        encoded = [self.encode(example) for example in examples]
        longest = max(len(item["input_ids"]) for item in encoded)
        pad_id = int(self.processor.config["pad_token_id"])

        def padded(item: dict[str, Any], key: str, value: int) -> list[int]:
            current = item[key]
            return current + [value] * (longest - len(current))

        batch: dict[str, Any] = {
            "input_ids": torch.tensor(
                [padded(item, "input_ids", pad_id) for item in encoded],
                dtype=torch.long,
            ),
            "labels": torch.tensor(
                [padded(item, "labels", IGNORE_INDEX) for item in encoded],
                dtype=torch.long,
            ),
            "mm_token_type_ids": torch.tensor(
                [padded(item, "mm_token_type_ids", 0) for item in encoded],
                dtype=torch.long,
            ),
            "attention_mask": torch.tensor(
                [
                    [1] * len(item["input_ids"])
                    + [0] * (longest - len(item["input_ids"]))
                    for item in encoded
                ],
                dtype=torch.long,
            ),
        }
        pixels = [item["pixel_values"] for item in encoded if "pixel_values" in item]
        grids = [item["image_grid_thw"][0] for item in encoded if "image_grid_thw" in item]
        if pixels:
            batch["pixel_values"] = torch.from_numpy(np.concatenate(pixels, axis=0))
            batch["image_grid_thw"] = torch.tensor(grids, dtype=torch.long)
        return batch


__all__ = [
    "IGNORE_INDEX",
    "SequenceCollator",
    "TrajectoryDataset",
    "format_prompt",
]
