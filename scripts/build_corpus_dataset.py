"""Собрать train/validation/test stores и пропустить их через физический data gate."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from companion.embodiment.corpus import (
    ResultStore,
    successful_episode_ids,
)
from companion.embodiment.distillation import build_dataset, write_dataset
from companion.embodiment.teacher import write_report


def main() -> int:
    parser = argparse.ArgumentParser(description="Build verified curriculum dataset")
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--action-format",
        choices=["json", "compact"],
        default="json",
        help="формат target'ов: JSON-объект или компактная строка действия",
    )
    args = parser.parse_args()
    stores = {
        "train": ResultStore(args.train),
        "validation": ResultStore(args.validation),
        "test": ResultStore(args.test),
    }
    rows = {split: store.results() for split, store in stores.items()}
    validation = successful_episode_ids(rows["validation"])
    test = successful_episode_ids(rows["test"])
    all_rows = [item for items in rows.values() for item in items]
    recipes = sorted({str(item.get("world_recipe", "legacy")) for item in all_rows})
    curriculum_version = recipes[0] if len(recipes) == 1 else "mixed"
    report = {
        "verified_only": True,
        "results": all_rows,
        "provenance": {
            "source": "simple-3d-v1",
            "personal_data": False,
            "native_vision_evaluated": False,
            "acceptance": "physical_goal_only",
            "curriculum_version": curriculum_version,
            "world_recipes": recipes,
        },
    }
    write_report(report, args.report)
    dataset = build_dataset(
        report,
        validation_episodes=validation,
        test_episodes=test,
        action_format=args.action_format,
    )
    dataset["manifest"].update(
        {
            "training_start_allowed": False,
            "curriculum_version": curriculum_version,
            "attempts": {split: len(items) for split, items in rows.items()},
            "verified": {
                split: sum(item["success"] for item in items)
                for split, items in rows.items()
            },
            "objectives": dict(Counter(item["objective"] for item in all_rows)),
            "approval": "требуется стратифицированный аудит и optimizer-inclusive probe",
        }
    )
    manifest = write_dataset(dataset, args.out, source_report=args.report)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
