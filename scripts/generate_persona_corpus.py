"""Возобновляемая генерация persona-корпуса отдельной моделью-учителем."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from companion.config import load_config, load_env
from companion.core.persona import load_persona
from companion.llm.router import Router
from companion.persona.corpus import (
    CORPUS_VERSION,
    SPLITS,
    PersonaResultStore,
    RouterPersonaTeacher,
    generate_persona_results,
    load_persona_corpus_settings,
    load_scenarios,
    persona_tasks,
)


async def main() -> int:
    parser = argparse.ArgumentParser(description="Verified resumable persona corpus")
    parser.add_argument("--split", choices=list(SPLITS), required=True)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--role", default=None)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    load_env()
    config = load_config()
    settings = load_persona_corpus_settings(config.root)
    persona = load_persona(config)
    catalog = load_scenarios(config.root / settings.scenarios_file)
    tasks = persona_tasks(
        args.split, offset=args.offset, count=args.count, catalog=catalog
    )
    role = args.role or settings.role
    teacher = RouterPersonaTeacher(role, Router(config), settings.request_params())
    report = await generate_persona_results(
        teacher=teacher,
        tasks=tasks,
        store=PersonaResultStore(args.out),
        persona=persona,
        catalog=catalog,
        settings=settings,
        concurrency=args.concurrency,
        retry_failed=args.retry_failed,
    )
    report["split"] = args.split
    report["role"] = role
    report["corpus_version"] = CORPUS_VERSION
    print(json.dumps({"summary": report}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
