"""Обучить собственный RU+EN processor на процедурном корпусе."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from companion.embodiment.processor import train_processor
from companion.embodiment.student import StudentSpec


def main() -> int:
    parser = argparse.ArgumentParser(description="Train procedural RU+EN processor")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/students/empty-qwen3vl-pilot/processor"),
    )
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--examples", type=int, default=4000)
    parser.add_argument("--tiny", action="store_true")
    args = parser.parse_args()
    if args.examples < 1:
        raise ValueError("examples должен быть положительным")
    manifest = train_processor(
        args.out,
        StudentSpec.tiny() if args.tiny else StudentSpec(),
        seed=args.seed,
        examples=args.examples,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
