"""Упаковать exact student+processor+dataset для ручной загрузки в Google Drive."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from companion.embodiment.training_bundle import create_training_bundle


def main() -> int:
    parser = argparse.ArgumentParser(description="Package Colab training bundle")
    parser.add_argument(
        "--student", type=Path, default=Path("data/students/empty-qwen3vl-pilot")
    )
    parser.add_argument("--data", type=Path, default=Path("data/distillation/pilot-smoke"))
    parser.add_argument("--config", type=Path, default=Path("distillation.yaml"))
    parser.add_argument(
        "--output", type=Path, default=Path("data/distillation/training-bundle.zip")
    )
    args = parser.parse_args()
    result = create_training_bundle(
        student=args.student, data=args.data, config=args.config, output=args.output
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
