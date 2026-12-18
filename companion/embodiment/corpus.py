"""Возобновляемый RU/EN curriculum и атомарное хранилище teacher-результатов."""

from __future__ import annotations

import asyncio
import json
import math
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

from .simple_world import ObjectSpec, SimpleWorld
from .teacher import Teacher, TeacherResult, TeacherTask, run_teacher

CURRICULUM_VERSION = "simple-3d-curriculum-v2"
_OBJECTIVES = ("energy_transfer", "inspect", "lift", "drop", "throw")
_SPLIT_SEEDS = {"train": 100000, "validation": 500000, "test": 600000}


def _position(radius: float, angle: float) -> Any:
    from .contracts import Vec3

    return Vec3(radius * math.cos(angle), radius * math.sin(angle))


def curriculum_world(seed: int) -> SimpleWorld:
    """Повернуть объекты вокруг тела; hidden properties остаются у мира."""
    rng = random.Random(seed)
    rotation = rng.uniform(-math.pi, math.pi)
    specs = (
        ("entity-a", "cyan_prism", 2.0, 0.0, 0.2, True, False, 0.0, False),
        ("entity-b", "gray_prism", 2.5, 2.1, 1.0, False, False, 0.0, False),
        ("entity-c", "violet_prism", 3.0, 4.2, 8.0, False, False, 0.0, False),
        ("entity-d", "amber_plane", 3.5, 1.0, 1.0, False, False, 0.2, False),
        ("entity-e", "glass_prism", 2.0, 3.1, 0.5, False, True, 0.0, False),
        ("entity-f", "pulse_signature", 4.0, 5.2, 1.0, False, False, 0.0, True),
    )
    objects = []
    for entity_id, signature, radius, angle, mass, edible, fragile, hazard, audible in specs:
        varied_radius = radius + rng.uniform(-0.2, 0.2)
        objects.append(
            ObjectSpec(
                entity_id=entity_id,
                signature=signature,
                position=_position(varied_radius, rotation + angle),
                mass=mass,
                edible=edible,
                fragile=fragile,
                hazard=hazard,
                audible=audible,
            )
        )
    return SimpleWorld(tuple(objects))


def curriculum_tasks(split: str, *, offset: int, count: int) -> tuple[TeacherTask, ...]:
    if split not in _SPLIT_SEEDS:
        raise ValueError("split должен быть train/validation/test")
    if offset < 0 or count < 1:
        raise ValueError("offset/count некорректны")
    tasks = []
    for index in range(offset, offset + count):
        seed = _SPLIT_SEEDS[split] + index
        objective = _OBJECTIVES[index % len(_OBJECTIVES)]
        language = "ru" if index % 2 == 0 else "en"
        tasks.append(
            TeacherTask(
                task_id=f"{split}-{index:06d}-{objective}-{language}",
                objective=objective,
                world=curriculum_world(seed),
                seed=seed,
                max_steps=8,
                language=language,
                world_recipe=CURRICULUM_VERSION,
            )
        )
    return tuple(tasks)


class ResultStore:
    """Один завершённый result = один atomic JSON, без повторов при resume."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, task: TeacherTask, alias: str) -> Path:
        return self.root / f"{task.task_id}-{alias}.json"

    def has(self, task: TeacherTask, alias: str) -> bool:
        return self._path(task, alias).is_file()

    def save(self, result: TeacherResult, task: TeacherTask) -> None:
        path = self._path(task, result.alias)
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(result.to_dict(), ensure_ascii=False), encoding="utf-8"
        )
        temporary.replace(path)

    def results(self) -> list[dict[str, Any]]:
        rows = []
        for path in sorted(self.root.glob("*.json")):
            rows.append(json.loads(path.read_text(encoding="utf-8")))
        return rows


async def generate_results(
    *,
    teacher: Teacher,
    tasks: tuple[TeacherTask, ...],
    store: ResultStore,
    concurrency: int,
) -> dict[str, Any]:
    if concurrency < 1:
        raise ValueError("concurrency должен быть положительным")
    semaphore = asyncio.Semaphore(concurrency)
    started = time.perf_counter()

    async def worker(task: TeacherTask) -> dict[str, Any] | None:
        if store.has(task, teacher.alias):
            return None
        async with semaphore:
            result = await run_teacher(teacher, task)
            store.save(result, task)
            print(
                json.dumps(
                    {
                        "task_id": task.task_id,
                        "success": result.success,
                        "steps": len(result.transitions),
                        "latency_ms": result.latency_ms,
                        "error": result.error,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            return result.to_dict()

    completed = await asyncio.gather(*(worker(task) for task in tasks))
    attempted = [item for item in completed if item is not None]
    all_results = store.results()
    return {
        "new_attempts": len(attempted),
        "new_successes": sum(item["success"] for item in attempted),
        "skipped_existing": len(tasks) - len(attempted),
        "stored_results": len(all_results),
        "stored_successes": sum(item["success"] for item in all_results),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "objectives": dict(Counter(item["objective"] for item in all_results)),
        "languages": dict(Counter(item.get("language", "ru") for item in all_results)),
    }


def successful_episode_ids(rows: list[dict[str, Any]]) -> set[str]:
    episodes = set()
    for row in rows:
        if row.get("success") and row.get("transitions"):
            episodes.add(str(row["transitions"][0]["before"]["episode_id"]))
    return episodes


__all__ = [
    "CURRICULUM_VERSION",
    "ResultStore",
    "curriculum_tasks",
    "curriculum_world",
    "generate_results",
    "successful_episode_ids",
]
