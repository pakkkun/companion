"""Собрать детерминированный RGB-бенчмарк pointing/bbox для SimpleWorld."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from companion.embodiment.vision import DEFAULT_HEIGHT, DEFAULT_WIDTH
from companion.embodiment.vision_benchmark import build_vision_benchmark


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build RGB vision benchmark")
    parser.add_argument("--train", type=int, default=8)
    parser.add_argument("--validation", type=int, default=4)
    parser.add_argument("--test", type=int, default=4)
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    parser.add_argument("--out", type=Path, required=True)
    return parser


def main() -> int:
    args = _parser().parse_args()
    manifest = build_vision_benchmark(
        args.out,
        counts={
            "train": args.train,
            "validation": args.validation,
            "test": args.test,
        },
        width=args.width,
        height=args.height,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
