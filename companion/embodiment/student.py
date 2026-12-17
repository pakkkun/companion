"""Создание fully-random multimodal студента и проверка исходного артефакта."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

ARTIFACT_VERSION = 1


@dataclass(frozen=True)
class StudentSpec:
    vocab_size: int = 32768
    text_hidden: int = 1024
    text_layers: int = 12
    text_intermediate: int = 4096
    text_heads: int = 16
    text_kv_heads: int = 8
    head_dim: int = 64
    vision_hidden: int = 512
    vision_layers: int = 8
    vision_intermediate: int = 2048
    vision_heads: int = 8
    max_context: int = 8192

    @classmethod
    def tiny(cls) -> StudentSpec:
        return cls(
            vocab_size=2048,
            text_hidden=64,
            text_layers=2,
            text_intermediate=128,
            text_heads=4,
            text_kv_heads=2,
            head_dim=16,
            vision_hidden=64,
            vision_layers=2,
            vision_intermediate=128,
            vision_heads=4,
            max_context=128,
        )

    @property
    def image_token_id(self) -> int:
        return self.vocab_size - 4


def _config(spec: StudentSpec) -> Any:
    from transformers import Qwen3VLConfig

    section = (3 * spec.head_dim // 16, 5 * spec.head_dim // 16, 5 * spec.head_dim // 16)
    return Qwen3VLConfig(
        text_config={
            "hidden_size": spec.text_hidden,
            "intermediate_size": spec.text_intermediate,
            "num_hidden_layers": spec.text_layers,
            "num_attention_heads": spec.text_heads,
            "num_key_value_heads": spec.text_kv_heads,
            "head_dim": spec.head_dim,
            "vocab_size": spec.vocab_size,
            "max_position_embeddings": spec.max_context,
            "tie_word_embeddings": True,
            "rope_scaling": {
                "mrope_interleaved": True,
                "mrope_section": list(section),
                "rope_type": "default",
            },
        },
        vision_config={
            "depth": spec.vision_layers,
            "hidden_size": spec.vision_hidden,
            "intermediate_size": spec.vision_intermediate,
            "num_heads": spec.vision_heads,
            "out_hidden_size": spec.text_hidden,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "deepstack_visual_indexes": sorted(
                {max(0, spec.vision_layers // 2), spec.vision_layers - 1}
            ),
        },
        image_token_id=spec.image_token_id,
        video_token_id=spec.vocab_size - 3,
        vision_start_token_id=spec.vocab_size - 2,
        vision_end_token_id=spec.vocab_size - 1,
        tie_word_embeddings=True,
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def create_empty_student(
    output_dir: Path, spec: StudentSpec | None = None, *, seed: int = 1701
) -> dict[str, Any]:
    """Создать веса с нуля; ни один teacher tensor/output не участвует."""
    import torch
    from transformers import Qwen3VLForConditionalGeneration

    spec = spec or StudentSpec()
    torch.manual_seed(seed)
    config = _config(spec)
    model = Qwen3VLForConditionalGeneration(config)
    model.eval()
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir, safe_serialization=True)
    weights = output_dir / "model.safetensors"
    parameters = sum(parameter.numel() for parameter in model.parameters())
    manifest = {
        "artifact_version": ARTIFACT_VERSION,
        "architecture": "Qwen3VLForConditionalGeneration",
        "training_stage": "empty_random",
        "seed": seed,
        "parameters": parameters,
        "spec": asdict(spec),
        "base_weights": None,
        "teacher_outputs": False,
        "training_examples": 0,
        "political_examples": 0,
        "weights_sha256": _sha256(weights),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "limitations": [
            "Случайные веса: осмысленной речи и зрения ещё нет.",
            "Tokenizer/processor для финального RU+EN студента будет отдельным артефактом.",
            "Контекст ограничен конфигом студента и не наследуется от учителя.",
        ],
    }
    (output_dir / "student_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def smoke_student(artifact_dir: Path) -> dict[str, Any]:
    """Проверить загрузку и оба входных канала на крошечных тензорах."""
    import torch
    from transformers import Qwen3VLForConditionalGeneration

    model = Qwen3VLForConditionalGeneration.from_pretrained(artifact_dir)
    model.eval()
    config = model.config
    with torch.no_grad():
        text = model(input_ids=torch.tensor([[1, 2, 3]], dtype=torch.long))
        image_grid = torch.tensor([[1, 2, 2]], dtype=torch.long)
        pixels = torch.zeros((4, 2 * 3 * 16 * 16), dtype=torch.float32)
        multimodal = model(
            input_ids=torch.tensor([[1, config.image_token_id, 3]], dtype=torch.long),
            pixel_values=pixels,
            image_grid_thw=image_grid,
            mm_token_type_ids=torch.tensor([[0, 1, 0]], dtype=torch.long),
        )
    return {
        "text_logits": list(text.logits.shape),
        "multimodal_logits": list(multimodal.logits.shape),
        "ok": bool(text.logits.shape[-1] and multimodal.logits.shape[-1]),
    }


__all__ = ["ARTIFACT_VERSION", "StudentSpec", "create_empty_student", "smoke_student"]
