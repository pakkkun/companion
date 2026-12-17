"""Запустить небольшой teacher bakeoff без личных данных и живой БД."""

from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import replace
from pathlib import Path

from companion.config import load_config, load_env
from companion.embodiment.teacher import (
    bakeoff,
    build_teacher,
    default_tasks,
    extended_tasks,
    write_report,
)
from companion.llm.router import Router


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Verified teacher bakeoff")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["llm-qwen4", "llm-minimax", "llm-vl"],
    )
    parser.add_argument("--max-steps", type=int, default=6)
    parser.add_argument("--extended", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("data/simulation/teacher-bakeoff.json"))
    return parser


async def main() -> int:
    args = _parser().parse_args()
    if args.max_steps < 1:
        raise ValueError("max-steps должен быть положительным")
    load_env()
    router = Router(load_config())
    teachers = [build_teacher(router, alias) for alias in args.models]
    source = extended_tasks() if args.extended else default_tasks()
    tasks = tuple(replace(task, max_steps=args.max_steps) for task in source)
    report = await bakeoff(teachers, tasks)
    report["provenance"] = {
        "source": "simple-3d-v1",
        "personal_data": False,
        "native_vision_evaluated": False,
        "acceptance": "physical_goal_only",
        "training_use": "только results с success=true после отдельного data gate",
    }
    write_report(report, args.out)
    print(json.dumps(report["models"], ensure_ascii=False, indent=2))
    print(f"Отчёт: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
