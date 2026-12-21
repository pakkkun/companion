"""QLoRA persona-студента: dry-run по умолчанию; явный --execute только после гейтов.

Порядок запуска (та же дисциплина, что у embodiment-трека):
1. dry-run — отчёт гейтов (dataset gate, VRAM, диск, база, probe);
2. --optimizer-probe — forward+backward+шаг AdamW с откатом и замером пика;
3. --execute — обучение; требует совпадающий resource_probe.json.

Перезапуск без --resume при существующем last_checkpoint.json запрещён:
либо явный --resume, либо новый --output (урок Colab runbook §93).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

# Fragmentation-killer для Windows: без него аллокатор рвёт крупные блоки
# линейного внимания и OOM приходит раньше, чем заканчивается память
# (то же требование, что у embodiment-трека на RTX 4060).
# garbage_collection_threshold пробовали (0.8 и 0.5): stale-блоки под
# expandable_segments не освобождаются (770 -> 797 МиБ), эффекта нет — убрали.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from companion.persona.int8_embeddings import apply_int8_embeddings
from companion.persona.training import (
    LORA_TARGET_PATTERN,
    PersonaTrainer,
    PersonaTrainingGateError,
    PersonaTrainSettings,
    enable_efficient_gqa_fallback,
    free_vision_tower,
    load_persona_examples,
    load_persona_settings,
    persona_base_sha256,
    persona_memory_probe,
    persona_prep_stats,
    prepare_persona_batch,
    resolve_compute_dtype,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Persona student QLoRA trainer")
    parser.add_argument("--base", type=Path, required=True, help="HF-база (каталог весов)")
    parser.add_argument("--dataset", type=Path, required=True, help="persona-датасет")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--probe", action="store_true", help="forward+backward без optimizer step")
    parser.add_argument(
        "--optimizer-probe",
        action="store_true",
        help="AdamW step на CPU-бэкапе с полным восстановлением весов",
    )
    parser.add_argument("--execute", action="store_true")
    return parser


def _seed_everything(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _matching_probe(
    path: Path, settings: PersonaTrainSettings, dataset_sha256: str, base_sha256: str
) -> dict | None:
    if not path.is_file():
        return None
    candidate = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "settings": asdict(settings),
        "dataset_sha256": dataset_sha256,
        "base_sha256": base_sha256,
    }
    return (
        candidate
        if all(candidate.get(key) == value for key, value in expected.items())
        else None
    )


def _build_model(
    base: Path, settings: PersonaTrainSettings, resume: Path | None
) -> tuple[Any, Any]:
    """Загружает 4-bit базу и навешивает (или восстанавливает) LoRA-адаптер."""
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoTokenizer, BitsAndBytesConfig, Qwen3_5ForConditionalGeneration

    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    compute_dtype = resolve_compute_dtype(settings.compute_dtype)
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    base_model = Qwen3_5ForConditionalGeneration.from_pretrained(
        base,
        quantization_config=quantization,
        dtype=compute_dtype,
        device_map="auto",
        local_files_only=True,
    )
    if settings.int8_embeddings:
        # int8-эмбеддинги: последний крупный bf16-блок VRAM (tied nn.Embedding
        # не покрыт bnb 4-bit). Замена tied-пары — см. companion/persona/int8_embeddings.py.
        print(
            json.dumps(
                {"int8_embeddings": apply_int8_embeddings(base_model)}, ensure_ascii=False
            )
        )
    if resume is not None:
        # Checkpoint хранит только адаптер; база перечитывается заново.
        model = PeftModel.from_pretrained(base_model, resume)
    else:
        lora = LoraConfig(
            r=settings.lora_r,
            lora_alpha=settings.lora_alpha,
            lora_dropout=settings.lora_dropout,
            target_modules=LORA_TARGET_PATTERN,
        )
        model = get_peft_model(base_model, lora)
    trainable = [
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    ]
    if not trainable:
        raise ValueError("нет обучаемых параметров: проверьте LORA_TARGET_PATTERN")
    if any("visual" in name for name in trainable):
        raise ValueError("LoRA задела зрение: проверьте LORA_TARGET_PATTERN")
    return model, tokenizer


def _tensors_for(prepared: dict[str, Any], device: Any) -> dict[str, Any]:
    import torch

    input_ids = torch.tensor([prepared["input_ids"]], dtype=torch.long, device=device)
    labels = torch.tensor([prepared["labels"]], dtype=torch.long, device=device)
    # Без attention_mask: see PersonaTrainer._batch_tensors (flash-ядро SDPA).
    return {
        "input_ids": input_ids,
        "labels": labels,
        "logits_to_keep": prepared["logits_to_keep"],
    }


def _run_probe(
    args: argparse.Namespace,
    settings: PersonaTrainSettings,
    train_examples: list[dict[str, Any]],
    dataset_sha256: str,
    base_sha256: str,
) -> int:
    import torch

    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(settings.gpu_memory_fraction)
    _seed_everything(settings.seed)
    model, tokenizer = _build_model(args.base, settings, None)
    if settings.free_vision and not free_vision_tower(model):
        print(json.dumps({"warning": "free_vision: модуль .visual не найден"}))
    # Probe обязан повторять условия обучения: без gradient checkpointing
    # 12k-секвенция даёт пик activations, которого в training не будет.
    if settings.gradient_checkpointing:
        model.gradient_checkpointing_enable(
            offload=settings.gradient_checkpointing_offload
        )
        model.enable_input_require_grads()
    prepared = prepare_persona_batch(tokenizer, train_examples[0], settings.max_length)
    device = next(model.parameters()).device
    measured = persona_memory_probe(
        model=model,
        tensors=_tensors_for(prepared, device),
        include_optimizer=args.optimizer_probe,
        learning_rate=settings.learning_rate,
        max_grad_norm=settings.max_grad_norm,
        amp=settings.amp,
        optimizer_8bit=settings.optimizer_8bit,
    )
    measured.update(
        {
            "settings": asdict(settings),
            "dataset_sha256": dataset_sha256,
            "base_sha256": base_sha256,
        }
    )
    probe_path = args.output / "resource_probe.json"
    temporary = probe_path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(measured, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(probe_path)
    print(json.dumps({"probe": measured}, ensure_ascii=False, indent=2))
    return 0 if measured["ok"] else 2


def main() -> int:
    args = _parser().parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    settings = load_persona_settings(args.config)
    # Баг GQA@hd256 на Windows-сборке torch — см. enable_efficient_gqa_fallback.
    enable_efficient_gqa_fallback()
    if args.smoke_test:
        settings = replace(
            settings,
            max_steps=1,
            warmup_steps=0,
            gradient_accumulation=1,
            save_every_steps=1,
            eval_every_steps=0,
        )
    try:
        train_examples, manifest = load_persona_examples(args.dataset, "train")
        validation_examples, _ = load_persona_examples(args.dataset, "validation")
        test_examples, _ = load_persona_examples(args.dataset, "test")
    except PersonaTrainingGateError as error:
        print(json.dumps({"gate_error": str(error)}, ensure_ascii=False))
        return 2
    dataset_sha256 = str(manifest["dataset_sha256"])
    base_sha256 = persona_base_sha256(args.base)

    import torch

    checks: list[dict[str, Any]] = []
    cuda_ok = torch.cuda.is_available()
    checks.append({"name": "cuda", "ok": cuda_ok, "detail": cuda_ok})
    if cuda_ok:
        free, total = torch.cuda.mem_get_info()
        free_gib = free / 1024**3
        checks.append(
            {
                "name": "vram_free",
                "ok": free_gib >= settings.min_free_vram_gib,
                "detail": {
                    "free_gib": round(free_gib, 2),
                    "required_gib": settings.min_free_vram_gib,
                    "total_gib": round(total / 1024**3, 2),
                },
            }
        )
    disk = shutil.disk_usage(args.output)
    checks.append(
        {
            "name": "disk_free",
            "ok": disk.free / 1024**3 >= settings.min_free_disk_gib,
            "detail": {
                "free_gib": round(disk.free / 1024**3, 2),
                "required_gib": settings.min_free_disk_gib,
            },
        }
    )
    base_files = sorted(path.name for path in args.base.glob("*.safetensors"))
    checks.append(
        {
            "name": "base_files",
            "ok": bool(base_files) and (args.base / "config.json").is_file(),
            "detail": {"files": base_files, "base_sha256": base_sha256[:16]},
        }
    )
    checks.append(
        {
            "name": "dataset_gate",
            "ok": True,
            "detail": {
                "training_start_allowed": True,
                "train": len(train_examples),
                "validation": len(validation_examples),
                "test": len(test_examples),
                "dataset_sha256": dataset_sha256[:16],
            },
        }
    )
    probe_path = args.output / "resource_probe.json"
    probe = _matching_probe(probe_path, settings, dataset_sha256, base_sha256)
    checks.append(
        {
            "name": "memory_probe",
            "ok": probe is not None,
            "detail": {"present": probe is not None, "path": str(probe_path)},
        }
    )
    core_ok = cuda_ok and all(
        check["ok"] for check in checks if check["name"] != "memory_probe"
    )
    report = {
        "gate": {
            "allowed": core_ok and probe is not None,
            "mode": "smoke" if args.smoke_test else "pilot",
            "checks": checks,
        }
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.probe or args.optimizer_probe:
        if args.execute:
            raise ValueError("probe и --execute выбираются отдельно")
        return _run_probe(args, settings, train_examples, dataset_sha256, base_sha256)
    if not args.execute:
        print("Dry-run: обучение не запускалось.")
        return 0
    if not core_ok:
        print("Запуск запрещён: гейты не пройдены.")
        return 2
    if not args.smoke_test and probe is None:
        print(
            "Запуск запрещён: нет совпадающего resource_probe.json "
            "(сначала --optimizer-probe)."
        )
        return 2
    if (
        args.resume is None
        and not args.smoke_test
        and (args.output / "last_checkpoint.json").is_file()
    ):
        print(
            "Запуск запрещён: в output уже есть last_checkpoint.json; "
            "нужен явный --resume или новый --output."
        )
        return 2
    # Лимит VRAM выставляется ДО загрузки модели: процесс обучения никогда
    # не займёт всю карту, запас остаётся другим приложениям (GPU общий).
    if cuda_ok:
        torch.cuda.set_per_process_memory_fraction(settings.gpu_memory_fraction)
    _seed_everything(settings.seed)
    model, tokenizer = _build_model(args.base, settings, args.resume)
    if settings.free_vision and not free_vision_tower(model):
        print(json.dumps({"warning": "free_vision: модуль .visual не найден"}))
    trainer = PersonaTrainer(
        model=model,
        tokenizer=tokenizer,
        train_examples=train_examples,
        validation_examples=validation_examples,
        settings=settings,
        output_dir=args.output,
        dataset_sha256=dataset_sha256,
        base_sha256=base_sha256,
    )
    if args.resume:
        trainer.load_checkpoint(args.resume)
    print(
        json.dumps(
            {
                "trainable_parameters": sum(
                    parameter.numel()
                    for parameter in model.parameters()
                    if parameter.requires_grad
                ),
                "prep": persona_prep_stats(
                    tokenizer, train_examples, settings.max_length
                ),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    history = trainer.train()
    print(
        json.dumps(
            {
                "completed_step": trainer.state.step,
                "checkpoint": f"checkpoint-{trainer.state.step}",
                "history_entries": len(history),
                "peak_allocated_gib": (
                    round(torch.cuda.max_memory_allocated() / 1024**3, 3)
                    if cuda_ok
                    else None
                ),
                "quality_claimed": False,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())