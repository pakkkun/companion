"""Возобновляемая генерация RU/EN teacher-опыта без живой БД и обучения."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from companion.config import load_config, load_env
from companion.embodiment.corpus import ResultStore, curriculum_tasks, generate_results
from companion.embodiment.teacher import build_teacher
from companion.llm.router import Router


async def main() -> int:
    parser = argparse.ArgumentParser(description="Verified resumable teacher corpus")
    parser.add_argument("--split", choices=["train", "validation", "test"], required=True)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--model", default="llm-vl")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--timeout-ms", type=int, default=120000)
    args = parser.parse_args()
    load_env()
    teacher = build_teacher(Router(load_config()), args.model, timeout_ms=args.timeout_ms)
    tasks = curriculum_tasks(args.split, offset=args.offset, count=args.count)
    report = await generate_results(
        teacher=teacher,
        tasks=tasks,
        store=ResultStore(args.out),
        concurrency=args.concurrency,
    )
    report["split"] = args.split
    report["model"] = args.model
    print(json.dumps({"summary": report}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
