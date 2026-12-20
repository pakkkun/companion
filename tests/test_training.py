"""Tiny training integration: native vision gradient и bitwise-resume на CPU."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from PIL import Image
from transformers import Qwen3VLForConditionalGeneration

from companion.embodiment.distillation import DATASET_SCHEMA
from companion.embodiment.processor import ProceduralProcessor, train_processor
from companion.embodiment.student import StudentSpec, create_empty_student
from companion.embodiment.training import (
    StudentTrainer,
    TrainSettings,
    load_settings,
    memory_probe,
    prune_checkpoints,
    resource_report,
)
from companion.embodiment.training_data import SequenceCollator, TrajectoryDataset


def _example(index: int, split="train"):
    return {
        "schema": DATASET_SCHEMA,
        "example_id": f"example-{index}",
        "episode_id": f"episode-{split}-{index}",
        "split": split,
        "messages": [
            {"role": "system", "content": "Выбери одно действие."},
            {"role": "user", "content": f"Наблюдение {index}: неизвестный объект."},
        ],
        "target": '{"verb":"wait","direction":{"x":0,"y":0,"z":0},"entity_id":"","amount":0}',
    }


def _artifact(tmp_path: Path):
    student = tmp_path / "student"
    manifest = create_empty_student(student, StudentSpec.tiny(), seed=42)
    train_processor(student / "processor", StudentSpec.tiny(), examples=40, seed=42)
    data = tmp_path / "data"
    data.mkdir()
    examples = [_example(0), _example(1), _example(2, "validation"), _example(3, "test")]
    payload = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in examples)
    (data / "trajectories.jsonl").write_bytes(payload.encode("utf-8"))
    dataset_manifest = {
        "dataset_sha256": hashlib.sha256(payload.encode()).hexdigest(),
        "data_gate_passed": True,
        "training_start_allowed": False,
        "split_episodes": {"train": 2, "validation": 1, "test": 1},
    }
    (data / "manifest.json").write_text(json.dumps(dataset_manifest), encoding="utf-8")
    return student, data, manifest


def _settings():
    return TrainSettings(
        max_length=128,
        batch_size=1,
        gradient_accumulation=1,
        max_steps=2,
        learning_rate=0.0001,
        warmup_steps=0,
        save_every_steps=1,
        eval_every_steps=0,
        eval_batches=1,
        gradient_checkpointing=True,
        mixed_precision=False,
        min_free_disk_gib=0,
    )


def _trainer(student, data, output, settings, source=None):
    return StudentTrainer(
        model=Qwen3VLForConditionalGeneration.from_pretrained(
            source or student, local_files_only=True
        ),
        processor=ProceduralProcessor(student / "processor"),
        train_data=TrajectoryDataset(data, "train"),
        validation_data=TrajectoryDataset(data, "validation"),
        settings=settings,
        output_dir=output,
    )


def test_resume_matches_uninterrupted_training(tmp_path: Path):
    student, data, _ = _artifact(tmp_path)
    settings = _settings()
    uninterrupted = _trainer(student, data, tmp_path / "continuous", settings)
    uninterrupted.train()
    assert uninterrupted.state.step == 2
    assert (tmp_path / "continuous" / "checkpoint-1" / "model.safetensors").is_file()

    checkpoint = tmp_path / "continuous" / "checkpoint-1"
    resumed = _trainer(
        student,
        data,
        tmp_path / "resumed",
        settings,
        source=checkpoint,
    )
    resumed.load_checkpoint(checkpoint)
    assert resumed.state.step == 1
    assert resumed.state.micro_global == 1
    resumed.train()
    assert resumed.state.step == 2
    left = uninterrupted.model.state_dict()
    right = resumed.model.state_dict()
    assert left.keys() == right.keys()
    assert all(torch.equal(left[key].cpu(), right[key].cpu()) for key in left)


def test_native_vision_receives_training_gradient(tmp_path: Path):
    student, data, _ = _artifact(tmp_path)
    examples = [dict(_example(0))]
    examples[0]["image_path"] = "image.png"
    Image.new("RGB", (32, 32), color=(30, 60, 90)).save(data / "image.png")
    payload = json.dumps(examples[0], ensure_ascii=False) + "\n"
    (data / "trajectories.jsonl").write_bytes(payload.encode("utf-8"))
    manifest = json.loads((data / "manifest.json").read_text())
    manifest["dataset_sha256"] = hashlib.sha256(payload.encode()).hexdigest()
    (data / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    dataset = TrajectoryDataset(data, "train")
    processor = ProceduralProcessor(student / "processor")
    collator = SequenceCollator(processor, dataset, max_length=128)
    model = Qwen3VLForConditionalGeneration.from_pretrained(student)
    batch = collator([dataset[0]])
    loss = model(**batch).loss
    loss.backward()
    gradient = model.model.visual.patch_embed.proj.weight.grad
    assert torch.isfinite(loss)
    assert gradient is not None
    assert torch.count_nonzero(gradient) > 0


def test_image_optimizer_probe_on_rendered_frame_restores_weights(tmp_path: Path):
    student, data, _ = _artifact(tmp_path)
    from companion.embodiment.contracts import Vec3
    from companion.embodiment.simple_world import ObjectSpec, SimpleWorld
    from companion.embodiment.vision import render_rgb

    world = SimpleWorld((ObjectSpec("entity-a", "cyan_prism", Vec3(2.0, 0.0)),))
    world.reset(seed=0)
    frame = render_rgb(world.snapshot())
    frame.image.save(data / "image.png")
    example = dict(_example(0))
    example["image_path"] = "image.png"
    example["messages"] = [
        {"role": "system", "content": "Ответь только JSON."},
        {"role": "user", "content": "Найди на кадре бирюзовую призму и верни bbox."},
    ]
    payload = json.dumps(example, ensure_ascii=False) + "\n"
    (data / "trajectories.jsonl").write_bytes(payload.encode("utf-8"))
    manifest = json.loads((data / "manifest.json").read_text())
    manifest["dataset_sha256"] = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    (data / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    dataset = TrajectoryDataset(data, "train")
    processor = ProceduralProcessor(student / "processor")
    collator = SequenceCollator(processor, dataset, max_length=128)
    batch = collator([dataset[0]])
    assert "pixel_values" in batch
    model = Qwen3VLForConditionalGeneration.from_pretrained(student)
    result = memory_probe(
        model=model,
        batch=batch,
        gradient_checkpointing=True,
        mixed_precision=False,
        include_optimizer=True,
    )
    assert result["ok"], result
    assert result["optimizer_step"] is True
    assert result["weights_restored"] is True
    assert result["weights_changed"] is False


def test_memory_probe_does_not_update_weights(tmp_path: Path):
    student, data, _ = _artifact(tmp_path)
    dataset = TrajectoryDataset(data, "train")
    processor = ProceduralProcessor(student / "processor")
    collator = SequenceCollator(processor, dataset, max_length=128)
    model = Qwen3VLForConditionalGeneration.from_pretrained(student)
    result = memory_probe(
        model=model,
        batch=collator([dataset[0]]),
        gradient_checkpointing=True,
        mixed_precision=False,
    )
    assert result["ok"]
    assert result["weights_changed"] is False
    assert result["optimizer_step"] is False


def test_optimizer_probe_allocates_adam_and_restores_every_tensor(tmp_path: Path):
    student, data, _ = _artifact(tmp_path)
    dataset = TrajectoryDataset(data, "train")
    processor = ProceduralProcessor(student / "processor")
    collator = SequenceCollator(processor, dataset, max_length=128)
    model = Qwen3VLForConditionalGeneration.from_pretrained(student)
    before = {name: value.detach().clone() for name, value in model.state_dict().items()}
    result = memory_probe(
        model=model,
        batch=collator([dataset[0]]),
        gradient_checkpointing=True,
        mixed_precision=False,
        include_optimizer=True,
    )
    assert result["ok"], result
    assert result["optimizer_step"] is True
    assert result["optimizer_step_changed_weights"] is True
    assert result["weights_restored"] is True
    assert result["weights_changed"] is False
    # Пробник переносит модель на доступное устройство (cuda при наличии GPU),
    # поэтому сверяем веса на общем для обоих снимков cpu.
    after = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    assert all(torch.equal(value, after[name]) for name, value in before.items())


def test_full_gate_fails_closed_but_tiny_cpu_smoke_is_allowed(tmp_path: Path):
    student, data, student_manifest = _artifact(tmp_path)
    settings = _settings()
    manifest = json.loads((data / "manifest.json").read_text())
    full = resource_report(
        settings,
        parameter_count=student_manifest["parameters"],
        dataset_manifest=manifest,
        output_dir=tmp_path / "full",
        smoke=False,
        probe={"ok": True, "optimizer_step": False, "weights_changed": False},
    )
    assert not full["allowed"]
    assert not next(item for item in full["checks"] if item["name"] == "pilot_approved")["ok"]
    assert not next(item for item in full["checks"] if item["name"] == "memory_probe")["ok"]
    smoke = resource_report(
        settings,
        parameter_count=student_manifest["parameters"],
        dataset_manifest=manifest,
        output_dir=tmp_path / "smoke",
        smoke=True,
    )
    assert smoke["allowed"]


def test_prune_checkpoints_keeps_newest_and_never_touches_protected(tmp_path: Path):
    for step in (10, 20, 30):
        (tmp_path / f"checkpoint-{step}").mkdir()
        (tmp_path / f"checkpoint-{step}" / "model.safetensors").write_text("x")
    (tmp_path / "checkpoint-40.tmp").mkdir()
    (tmp_path / "notes").mkdir()
    removed = prune_checkpoints(tmp_path, 1, protected=tmp_path / "checkpoint-30")
    assert [item.name for item in removed] == ["checkpoint-10", "checkpoint-20"]
    assert (tmp_path / "checkpoint-30").is_dir()
    assert (tmp_path / "checkpoint-40.tmp").is_dir()
    assert (tmp_path / "notes").is_dir()
    assert (tmp_path / "checkpoint-30" / "model.safetensors").is_file()


def test_prune_checkpoints_disabled_keeps_everything(tmp_path: Path):
    for step in (1, 2, 3):
        (tmp_path / f"checkpoint-{step}").mkdir()
    assert prune_checkpoints(tmp_path, 0) == []
    assert sorted(item.name for item in tmp_path.iterdir()) == [
        "checkpoint-1",
        "checkpoint-2",
        "checkpoint-3",
    ]


def test_training_prunes_old_checkpoints_when_limit_is_set(tmp_path: Path):
    student, data, _ = _artifact(tmp_path)
    settings = replace(_settings(), keep_last_checkpoints=1)
    output = tmp_path / "pruned"
    trainer = _trainer(student, data, output, settings)
    trainer.train()
    assert sorted(p.name for p in output.glob("checkpoint-*")) == ["checkpoint-2"]
    last = json.loads((output / "last_checkpoint.json").read_text(encoding="utf-8"))
    assert last == {"path": "checkpoint-2", "step": 2}


def test_load_settings_rejects_negative_keep_last_checkpoints(tmp_path: Path):
    config = tmp_path / "distillation.yaml"
    config.write_text("training:\n  keep_last_checkpoints: -1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="keep_last_checkpoints"):
        load_settings(config)


def test_load_settings_gpu_memory_fraction_bounds(tmp_path: Path):
    config = tmp_path / "distillation.yaml"
    for bad in (0, 1.5, -0.2):
        config.write_text(f"resource:\n  gpu_memory_fraction: {bad}\n", encoding="utf-8")
        with pytest.raises(ValueError, match="gpu_memory_fraction"):
            load_settings(config)


def test_load_settings_gpu_memory_fraction_default_and_valid(tmp_path: Path):
    config = tmp_path / "distillation.yaml"
    config.write_text("training:\n  max_steps: 1\n", encoding="utf-8")
    assert load_settings(config).gpu_memory_fraction == 1.0
    config.write_text("resource:\n  gpu_memory_fraction: 0.85\n", encoding="utf-8")
    assert load_settings(config).gpu_memory_fraction == 0.85
