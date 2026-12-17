"""Собственный RU+EN processor и его совместимость со случайным студентом."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from companion.embodiment.processor import ProceduralProcessor, train_processor
from companion.embodiment.student import StudentSpec, create_empty_student


def test_processor_has_no_teacher_corpus_and_supports_ru_en(tmp_path: Path):
    manifest = train_processor(tmp_path, StudentSpec.tiny(), examples=80, seed=42)
    assert manifest["teacher_outputs"] is False
    assert manifest["political_examples"] == 0
    processor = ProceduralProcessor(tmp_path)
    russian = processor.encode("Наблюдение: неизвестная сигнатура.")
    english = processor.encode("Observation: unknown signature.")
    assert len(russian) > 4
    assert len(english) > 4
    assert max(russian + english) < StudentSpec.tiny().vocab_size
    assert processor.tokenizer.token_to_id("<image>") == StudentSpec.tiny().image_token_id


def test_image_patches_and_token_types_match_model_contract(tmp_path: Path):
    train_processor(tmp_path, StudentSpec.tiny(), examples=80, seed=42)
    processor = ProceduralProcessor(tmp_path)
    image = Image.new("RGB", (32, 32), color=(20, 40, 60))
    prepared = processor.prepare("Осмотри объект.", image)
    assert prepared["image_grid_thw"] == [[1, 2, 2]]
    assert prepared["pixel_values"].shape == (4, 1536)
    assert sum(prepared["mm_token_type_ids"]) == 1
    assert prepared["input_ids"][1] == StudentSpec.tiny().image_token_id
    assert len(prepared["input_ids"]) == len(prepared["mm_token_type_ids"])


def test_processor_output_runs_inside_empty_student(tmp_path: Path):
    artifact = tmp_path / "student"
    create_empty_student(artifact, StudentSpec.tiny(), seed=42)
    train_processor(tmp_path / "processor", StudentSpec.tiny(), examples=80, seed=42)
    processor = ProceduralProcessor(tmp_path / "processor")
    prepared = processor.prepare("Inspect entity-1.", Image.new("RGB", (32, 32)))
    import torch
    from transformers import Qwen3VLForConditionalGeneration

    model = Qwen3VLForConditionalGeneration.from_pretrained(artifact)
    with torch.no_grad():
        result = model(
            input_ids=torch.tensor([prepared["input_ids"]], dtype=torch.long),
            pixel_values=torch.tensor(prepared["pixel_values"], dtype=torch.float32),
            image_grid_thw=torch.tensor(prepared["image_grid_thw"], dtype=torch.long),
            mm_token_type_ids=torch.tensor(
                [prepared["mm_token_type_ids"]], dtype=torch.long
            ),
        )
    assert result.logits.shape[:2] == (1, len(prepared["input_ids"]))
    assert result.logits.shape[-1] == StudentSpec.tiny().vocab_size
