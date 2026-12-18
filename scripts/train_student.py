"""Dry-run по умолчанию; явный --execute только после resource/data/pilot gates."""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, replace
from pathlib import Path

from companion.embodiment.processor import ProceduralProcessor
from companion.embodiment.training import (
    StudentTrainer,
    TrainSettings,
    load_settings,
    memory_probe,
    resource_report,
)
from companion.embodiment.training_data import SequenceCollator, TrajectoryDataset


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Companion distillation trainer")
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--processor", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("distillation.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--probe", action="store_true", help="forward+backward без optimizer step")
    parser.add_argument(
        "--optimizer-probe",
        action="store_true",
        help="AdamW step на CPU backup с полным восстановлением весов",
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
    path: Path, settings: TrainSettings, dataset_sha256: str, weights_sha256: str
) -> dict | None:
    if not path.is_file():
        return None
    candidate = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "settings": asdict(settings),
        "dataset_sha256": dataset_sha256,
        "weights_sha256": weights_sha256,
    }
    return candidate if all(candidate.get(key) == value for key, value in expected.items()) else None


def main() -> int:
    args = _parser().parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    settings = load_settings(args.config)
    if args.smoke_test:
        settings = replace(
            settings,
            max_steps=1,
            warmup_steps=0,
            gradient_accumulation=1,
            save_every_steps=1,
            eval_every_steps=0,
        )
    train_data = TrajectoryDataset(args.data, "train")
    validation_data = TrajectoryDataset(args.data, "validation")
    student_manifest = json.loads(
        (args.student / "student_manifest.json").read_text(encoding="utf-8")
    )
    parameters = int(student_manifest["parameters"])
    probe_path = args.output / "resource_probe.json"
    probe = _matching_probe(
        probe_path,
        settings,
        train_data.manifest["dataset_sha256"],
        student_manifest["weights_sha256"],
    )
    report = resource_report(
        settings,
        parameter_count=parameters,
        dataset_manifest=train_data.manifest,
        output_dir=args.output,
        smoke=args.smoke_test,
        probe=probe,
    )
    print(json.dumps({"gate": report}, ensure_ascii=False, indent=2))
    if args.probe or args.optimizer_probe:
        if args.execute:
            raise ValueError("probe и --execute выбираются отдельно")
        import torch
        from transformers import Qwen3VLForConditionalGeneration

        _seed_everything(settings.seed)
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            args.student, local_files_only=True
        )
        collator = SequenceCollator(
            ProceduralProcessor(args.processor), train_data, max_length=settings.max_length
        )
        try:
            measured = memory_probe(
                model=model,
                batch=collator([train_data[0]]),
                gradient_checkpointing=settings.gradient_checkpointing,
                mixed_precision=settings.mixed_precision,
                include_optimizer=args.optimizer_probe,
                learning_rate=settings.learning_rate,
                weight_decay=settings.weight_decay,
                max_grad_norm=settings.max_grad_norm,
            )
        except torch.cuda.OutOfMemoryError:
            measured = {"ok": False, "error": "cuda_out_of_memory", "weights_changed": False}
        measured.update(
            {
                "settings": asdict(settings),
                "dataset_sha256": train_data.manifest["dataset_sha256"],
                "weights_sha256": student_manifest["weights_sha256"],
            }
        )
        temporary = probe_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(measured, indent=2), encoding="utf-8")
        temporary.replace(probe_path)
        print(json.dumps({"probe": measured}, ensure_ascii=False, indent=2))
        return 0 if measured["ok"] else 2
    if not args.execute:
        print("Dry-run: обучение не запускалось.")
        return 0
    if not report["allowed"]:
        print("Запуск запрещён: gates не пройдены.")
        return 2

    from transformers import Qwen3VLForConditionalGeneration

    _seed_everything(settings.seed)
    source = args.resume or args.student
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        source, local_files_only=True
    )
    trainer = StudentTrainer(
        model=model,
        processor=ProceduralProcessor(args.processor),
        train_data=train_data,
        validation_data=validation_data,
        settings=settings,
        output_dir=args.output,
    )
    if args.resume:
        trainer.load_checkpoint(args.resume)
    history = trainer.train()
    print(
        json.dumps(
            {
                "completed_step": trainer.state.step,
                "checkpoint": f"checkpoint-{trainer.state.step}",
                "history_entries": len(history),
                "quality_claimed": False,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
