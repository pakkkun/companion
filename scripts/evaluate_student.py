"""Запустить held-out physical evaluation без teacher history и внешних API."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml
from transformers import Qwen3VLForConditionalGeneration

from companion.embodiment.evaluation import (
    StudentActionGenerator,
    evaluate_generated_episodes,
)
from companion.embodiment.processor import ProceduralProcessor
from companion.embodiment.training import load_settings
from companion.embodiment.training_data import TrajectoryDataset


def main() -> int:
    parser = argparse.ArgumentParser(description="Physical student evaluation")
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--processor", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("distillation.yaml"))
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    settings = load_settings(args.config)
    raw = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    evaluation = raw.get("evaluation") or {}
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.student, local_files_only=True
    )
    dataset = TrajectoryDataset(args.data, args.split)
    generator = StudentActionGenerator(
        model=model,
        processor=ProceduralProcessor(args.processor),
        max_length=settings.max_length,
        max_new_tokens=int(evaluation["max_new_tokens"]),
        action_format=str(dataset.manifest.get("action_format", "json")),
    )
    report = evaluate_generated_episodes(
        generator,
        dataset,
        max_steps=int(evaluation["max_steps_per_episode"]),
        max_episodes=int(evaluation["max_episodes"]),
    )
    report["split"] = args.split
    report["student"] = str(args.student)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(args.output)
    summary = {key: value for key, value in report.items() if key != "results"}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
