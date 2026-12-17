"""Создать и проверить fully-random студента без загрузки чужих весов."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from companion.embodiment.student import StudentSpec, create_empty_student, smoke_student


def main() -> int:
    parser = argparse.ArgumentParser(description="Create fully-random multimodal student")
    parser.add_argument("--out", type=Path, default=Path("data/students/empty-qwen3vl-pilot"))
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--skip-smoke", action="store_true")
    args = parser.parse_args()
    manifest = create_empty_student(
        args.out, StudentSpec.tiny() if args.tiny else StudentSpec(), seed=args.seed
    )
    result = {"manifest": manifest}
    if not args.skip_smoke:
        result["smoke"] = smoke_student(args.out)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
