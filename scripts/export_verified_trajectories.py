"""Повторить teacher-траектории и экспортировать episode-disjoint JSONL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from companion.embodiment.distillation import build_dataset, write_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description="Verified trajectory data gate")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument(
        "--out", type=Path, default=Path("data/distillation/pilot-smoke")
    )
    parser.add_argument("--validation-episode", action="append", required=True)
    parser.add_argument("--test-episode", action="append", required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    dataset = build_dataset(
        report,
        validation_episodes=set(args.validation_episode),
        test_episodes=set(args.test_episode),
    )
    manifest = write_dataset(dataset, args.out, source_report=args.report)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"JSONL: {args.out / 'trajectories.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
