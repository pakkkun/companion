"""CPU-тесты QLoRA-обучения persona-студента: settings, гейты, коллатор."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from companion.persona.training import (
    IGNORE_INDEX,
    LORA_TARGET_PATTERN,
    PersonaTrainingGateError,
    free_vision_tower,
    load_persona_examples,
    load_persona_settings,
    persona_prep_stats,
    prepare_persona_batch,
    prune_checkpoints,
    resolve_compute_dtype,
    validate_persona_example,
)


class _StubTokenizer:
    """Детерминированный токенер без зависимостей: ord-код символ mod 90."""

    eos_token_id = 2

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        add_generation_prompt: bool = True,
        tokenize: bool = False,
        **kwargs: Any,
    ) -> str:
        body = "\n".join(message["content"] for message in messages)
        return f"{body}\n<gen>" if add_generation_prompt else body

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        return {"input_ids": [ord(character) % 90 + 3 for character in text]}


def _example(**overrides: Any) -> dict[str, Any]:
    item: dict[str, Any] = {
        "schema": "persona-dialogue-v1",
        "example_id": "test-1",
        "task_id": "train-persona-000000-morning_greeting-ru",
        "split": "train",
        "scenario_id": "morning_greeting",
        "category": "greeting",
        "language": "ru",
        "seed": 700000,
        "messages": [
            {"role": "system", "content": "персона"},
            {"role": "user", "content": "доброе утро"},
        ],
        "target": "м-м. доброе.",
        "loss": "target_only",
        "context_loss_masked": True,
        "verification": {
            "teacher_ok": True,
            "non_empty": True,
            "within_length": True,
            "role_clean": True,
        },
    }
    item.update(overrides)
    return item


def _write_config(tmp_path: Path, body: dict[str, Any]) -> Path:
    import yaml

    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(body), encoding="utf-8")
    return path


def _write_dataset(
    tmp_path: Path, *, allowed: bool, examples: list[dict[str, Any]]
) -> Path:
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    manifest = {
        "training_start_allowed": allowed,
        "dataset_sha256": "0" * 64,
        "examples": len(examples),
    }
    (dataset / "manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    lines = [json.dumps(item, ensure_ascii=False) for item in examples]
    (dataset / "dialogues.jsonl").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    return dataset


# --- settings ---------------------------------------------------------------


def test_load_persona_settings_defaults(tmp_path: Path) -> None:
    settings = load_persona_settings(_write_config(tmp_path, {"training": {"max_steps": 10}}))
    assert settings.max_steps == 10
    assert settings.batch_size == 1
    assert settings.lora_r == 32
    assert settings.lora_alpha == 32


def test_load_persona_settings_checkpoint_offload(tmp_path: Path) -> None:
    # По умолчанию offload включён (входы сегментов ~1.9 ГиБ уезжают в CPU RAM).
    default = load_persona_settings(_write_config(tmp_path, {"training": {}}))
    assert default.gradient_checkpointing_offload is True
    path = _write_config(tmp_path, {"training": {"gradient_checkpointing_offload": False}})
    assert load_persona_settings(path).gradient_checkpointing_offload is False


def test_load_persona_settings_lora_section(tmp_path: Path) -> None:
    path = _write_config(tmp_path, {"lora": {"r": 16, "alpha": 32, "dropout": 0.0}})
    settings = load_persona_settings(path)
    assert settings.lora_r == 16
    assert settings.lora_alpha == 32
    assert settings.lora_dropout == 0.0


def test_load_persona_settings_rejects_unknown(tmp_path: Path) -> None:
    path = _write_config(tmp_path, {"training": {"nope": 1}})
    with pytest.raises(ValueError, match="неизвестные"):
        load_persona_settings(path)


def test_load_persona_settings_rejects_batch_size(tmp_path: Path) -> None:
    path = _write_config(tmp_path, {"training": {"batch_size": 4}})
    with pytest.raises(ValueError, match="batch_size=1"):
        load_persona_settings(path)


def test_load_persona_settings_rejects_fraction(tmp_path: Path) -> None:
    path = _write_config(tmp_path, {"training": {"gpu_memory_fraction": 1.5}})
    with pytest.raises(ValueError, match="gpu_memory_fraction"):
        load_persona_settings(path)


def test_load_persona_settings_rejects_dropout(tmp_path: Path) -> None:
    path = _write_config(tmp_path, {"lora": {"dropout": 0.9}})
    with pytest.raises(ValueError, match="lora_dropout"):
        load_persona_settings(path)


def test_load_persona_settings_compute_dtype_default(tmp_path: Path) -> None:
    settings = load_persona_settings(_write_config(tmp_path, {"training": {}}))
    assert settings.compute_dtype == "bfloat16"


def test_load_persona_settings_compute_dtype_float16(tmp_path: Path) -> None:
    path = _write_config(tmp_path, {"training": {"compute_dtype": "float16"}})
    assert load_persona_settings(path).compute_dtype == "float16"


def test_load_persona_settings_rejects_bad_compute_dtype(tmp_path: Path) -> None:
    path = _write_config(tmp_path, {"training": {"compute_dtype": "fp8"}})
    with pytest.raises(ValueError, match="compute_dtype"):
        load_persona_settings(path)


def test_load_persona_settings_amp_default(tmp_path: Path) -> None:
    settings = load_persona_settings(_write_config(tmp_path, {"training": {}}))
    assert settings.amp is False


def test_load_persona_settings_amp_true(tmp_path: Path) -> None:
    path = _write_config(tmp_path, {"training": {"amp": True}})
    assert load_persona_settings(path).amp is True


def test_load_persona_settings_rejects_amp_float16(tmp_path: Path) -> None:
    path = _write_config(
        tmp_path, {"training": {"amp": True, "compute_dtype": "float16"}}
    )
    with pytest.raises(ValueError, match="bfloat16"):
        load_persona_settings(path)


def test_load_persona_settings_optimizer_8bit_default(tmp_path: Path) -> None:
    settings = load_persona_settings(_write_config(tmp_path, {"training": {}}))
    assert settings.optimizer_8bit is False


def test_load_persona_settings_optimizer_8bit_true(tmp_path: Path) -> None:
    path = _write_config(tmp_path, {"training": {"optimizer_8bit": True}})
    assert load_persona_settings(path).optimizer_8bit is True


def test_resolve_compute_dtype() -> None:
    import torch

    assert resolve_compute_dtype("bfloat16") is torch.bfloat16
    assert resolve_compute_dtype("float16") is torch.float16
    with pytest.raises(ValueError, match="compute_dtype"):
        resolve_compute_dtype("fp8")


# --- валидация примера -------------------------------------------------------


def test_validate_example_accepts_corpus_shape() -> None:
    validate_persona_example(_example())


def test_validate_example_rejects_bad_schema() -> None:
    with pytest.raises(PersonaTrainingGateError, match="schema"):
        validate_persona_example(_example(schema="other"))


def test_validate_example_rejects_bad_loss() -> None:
    with pytest.raises(PersonaTrainingGateError, match="target_only"):
        validate_persona_example(_example(loss="full"))


def test_validate_example_rejects_unverified() -> None:
    example = _example(verification={"teacher_ok": False})
    with pytest.raises(PersonaTrainingGateError, match="teacher_ok"):
        validate_persona_example(example)


def test_validate_example_rejects_assistant_in_context() -> None:
    messages = [{"role": "system", "content": "п"}, {"role": "assistant", "content": "а"}]
    with pytest.raises(PersonaTrainingGateError, match="system/user"):
        validate_persona_example(_example(messages=messages))


def test_validate_example_rejects_empty_target() -> None:
    with pytest.raises(PersonaTrainingGateError, match="target"):
        validate_persona_example(_example(target="   "))


# --- гейт датасета -----------------------------------------------------------


def test_load_examples_rejects_unapproved_dataset(tmp_path: Path) -> None:
    dataset = _write_dataset(tmp_path, allowed=False, examples=[_example()])
    with pytest.raises(PersonaTrainingGateError, match="не одобрен"):
        load_persona_examples(dataset, "train")


def test_load_examples_filters_split(tmp_path: Path) -> None:
    examples = [
        _example(example_id="a", split="train"),
        _example(example_id="b", split="validation"),
        _example(example_id="c", split="test"),
    ]
    dataset = _write_dataset(tmp_path, allowed=True, examples=examples)
    train, manifest = load_persona_examples(dataset, "train")
    assert [item["example_id"] for item in train] == ["a"]
    assert manifest["dataset_sha256"] == "0" * 64


def test_load_examples_missing_manifest(tmp_path: Path) -> None:
    with pytest.raises(PersonaTrainingGateError, match="manifest.json"):
        load_persona_examples(tmp_path / "nope", "train")


def test_load_examples_empty_split(tmp_path: Path) -> None:
    dataset = _write_dataset(tmp_path, allowed=True, examples=[_example()])
    with pytest.raises(PersonaTrainingGateError, match="пуст"):
        load_persona_examples(dataset, "validation")


# --- коллатор ----------------------------------------------------------------


def test_prepare_batch_labels_align_with_logits_to_keep() -> None:
    tokenizer = _StubTokenizer()
    example = _example()
    prepared = prepare_persona_batch(tokenizer, example, max_length=256)
    prompt = tokenizer.apply_chat_template(
        example["messages"], add_generation_prompt=True, tokenize=False
    )
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    target_ids = tokenizer(example["target"], add_special_tokens=False)["input_ids"]
    # input_ids = prompt + target + eos
    assert prepared["input_ids"] == prompt_ids + target_ids + [tokenizer.eos_token_id]
    # labels = [-100] + target + eos; длина равна logits_to_keep (модель режет
    # hidden states до последних N, а labels передаются уже срезанными)
    assert prepared["labels"] == [IGNORE_INDEX] + target_ids + [tokenizer.eos_token_id]
    assert prepared["logits_to_keep"] == len(target_ids) + 2
    assert prepared["logits_to_keep"] == len(prepared["labels"])
    assert prepared["truncated"] is False


def test_prepare_batch_truncates_long_target() -> None:
    tokenizer = _StubTokenizer()
    example = _example(target="длинный " * 200)
    prepared = prepare_persona_batch(tokenizer, example, max_length=64)
    assert prepared["truncated"] is True
    assert len(prepared["input_ids"]) <= 64
    assert prepared["labels"][-1] == tokenizer.eos_token_id
    assert prepared["labels"][0] == IGNORE_INDEX
    assert prepared["logits_to_keep"] == len(prepared["labels"])


def test_prepare_batch_rejects_oversized_prompt() -> None:
    tokenizer = _StubTokenizer()
    example = _example(messages=[{"role": "system", "content": "п" * 500}])
    with pytest.raises(ValueError, match="не помещается"):
        prepare_persona_batch(tokenizer, example, max_length=64)


def test_persona_prep_stats_counts_truncations() -> None:
    tokenizer = _StubTokenizer()
    examples = [_example(example_id="a"), _example(example_id="b", target="х" * 500)]
    stats = persona_prep_stats(tokenizer, examples, max_length=120)
    assert stats["examples"] == 2
    assert stats["truncated"] == 1
    assert stats["min"] <= stats["p50"] <= stats["max"]


# --- LoRA-цели и prune -------------------------------------------------------


def test_lora_target_pattern_covers_text_and_skips_vision() -> None:
    text = "model.language_model.layers.3.self_attn.q_proj"
    mlp = "model.language_model.layers.3.mlp.down_proj"
    vision = "model.visual.blocks.0.attn.q_proj"
    assert re.fullmatch(LORA_TARGET_PATTERN, text)
    assert re.fullmatch(LORA_TARGET_PATTERN, mlp)
    assert re.fullmatch(LORA_TARGET_PATTERN, vision) is None


def test_free_vision_tower_removes_visual_module() -> None:
    from torch import nn

    class _Visual(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(4, 4)

    class _Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.visual = _Visual()
            self.model.text = nn.Linear(4, 4)

    model = _Model()
    assert free_vision_tower(model) is True
    assert model.model.visual is None
    assert not any("visual" in name for name, _ in model.named_modules())
    # Повторный вызов безопасен: модуля уже нет.
    assert free_vision_tower(model) is False


def test_prune_checkpoints_keeps_newest_and_protects(tmp_path: Path) -> None:
    for step in (100, 200, 300):
        (tmp_path / f"checkpoint-{step}").mkdir()
    protected = tmp_path / "checkpoint-200"
    removed = prune_checkpoints(tmp_path, 2, protected=protected)
    assert [path.name for path in removed] == ["checkpoint-100"]
    assert protected.is_dir()
    assert (tmp_path / "checkpoint-300").is_dir()


def test_prune_checkpoints_zero_keeps_nothing_but_protected(tmp_path: Path) -> None:
    (tmp_path / "checkpoint-1").mkdir()
    assert prune_checkpoints(tmp_path, 0) == []
    assert (tmp_path / "checkpoint-1").is_dir()