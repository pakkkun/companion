"""Генерация дополнительных эпизодов скиптованной политикой — без LLM-учителя.

Политика видит только наблюдения (тот же контракт, что у LLM-учителя): выбирает
цель среди видимых сущностей, сближается, поднимает/инспектирует. Действия
квантуются до world.step (ACTION_DECIMALS), поэтому каждая траектория
воспроизводится physical replay'ем — гейтом build_dataset/data_audit.

Назначение: усилить цели, на которых студент проваливается, не трогая GPU
и квоту шлюза. Поддерживаемые цели: drop, inspect (pilot-03), energy_transfer
и lift (pilot-05: зацикливание на inspect вместо consume, фиксация не на entity-a).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from companion.embodiment.action_format import quantize_vector
from companion.embodiment.contracts import BodyAction, Vec3
from companion.embodiment.corpus import CURRICULUM_V3
from companion.embodiment.distillation import (
    DataGateError,
    replay_teacher_result,
    reset_world_recipe,
)
from companion.embodiment.teacher import TeacherTransition, goal_succeeded

_ALIAS = "scripted"
# Цель v3-рецепта: ресурс guaranteed в начальном FOV, масса 0.2 — всегда поднимается.
_TARGET_ID = "entity-a"
# Сближаемся с запасом до _INTERACTION_RANGE (1.6), чтобы lift/inspect прошли.
_APPROACH_RANGE = 1.45
_MAX_STEPS = 10
_TURN_STEP = 0.9
# Нулевой сдвиг — движение к цели; остальные — обход при contact-отклонениях.
_OBSTACLE_OFFSETS = (0.0, 0.35, -0.35, 0.7, -0.7)


def _rotate(vector: Vec3, angle: float) -> Vec3:
    cos = math.cos(angle)
    sin = math.sin(angle)
    return Vec3(vector.x * cos - vector.y * sin, vector.x * sin + vector.y * cos)


def _move_toward(perform: Any, transitions: list[TeacherTransition], relative: Vec3) -> bool:
    """Шаг к цели; при contact-отклонении пробуем обходные углы."""
    for offset in _OBSTACLE_OFFSETS:
        direction = quantize_vector(_rotate(relative, offset))
        perform(BodyAction("move", direction, _TARGET_ID, 1.0))
        if transitions[-1].result.accepted:
            return True
    return False


def _act_in_range(
    objective: str,
    perform: Any,
    transitions: list[TeacherTransition],
    initial: Any,
    target: Any,
) -> bool:
    """Действие в зоне досягаемости; True — цель достигнута, эпизод завершён."""
    if objective == "inspect":
        perform(
            BodyAction("inspect", quantize_vector(target.relative), _TARGET_ID, 0.0)
        )
    elif objective == "energy_transfer":
        perform(
            BodyAction("consume", quantize_vector(target.relative), _TARGET_ID, 0.0)
        )
    else:
        perform(
            BodyAction("lift", quantize_vector(target.relative), _TARGET_ID, 1.0)
        )
    return goal_succeeded(objective, initial, transitions)


def generate_episode(
    objective: str, seed: int, episode_id: str
) -> tuple[list[TeacherTransition], str]:
    """Прогнать политику до цели; вернуть траекторию и исход эпизода."""
    world, frame = reset_world_recipe(CURRICULUM_V3, seed, episode_id)
    initial = frame
    transitions: list[TeacherTransition] = []

    def perform(action: BodyAction) -> None:
        nonlocal frame
        result = world.step(action)
        transitions.append(TeacherTransition(frame, action, result))
        frame = result.observation

    def visible_target() -> Any:
        for item in frame.visible:
            if item.entity_id == _TARGET_ID:
                return item
        return None

    for _ in range(_MAX_STEPS):
        holding = frame.held_entity_id == _TARGET_ID
        if objective == "drop" and holding:
            perform(BodyAction("drop", Vec3(), _TARGET_ID, 1.0))
            if goal_succeeded(objective, initial, transitions):
                return transitions, "goal"
            continue
        target = visible_target()
        if target is None:
            perform(BodyAction("turn", Vec3(), "", _TURN_STEP))
            continue
        if target.relative.length > _APPROACH_RANGE:
            if not _move_toward(perform, transitions, target.relative):
                return transitions, "blocked"
            continue
        if _act_in_range(objective, perform, transitions, initial, target):
            return transitions, "goal"
        # drop: lift уже выполнен, на следующей итерации сработает ветка drop;
        # неудавшееся действие просто повторяется на следующем шаге.
    return transitions, "steps_exhausted"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Сгенерировать scripted-эпизоды для слабых целей (без LLM)"
    )
    parser.add_argument("--out", type=Path, required=True, help="каталог corpus'а")
    parser.add_argument("--per-objective", type=int, default=120)
    parser.add_argument("--objectives", default="drop,inspect")
    parser.add_argument("--seed-base", type=int, default=700000)
    parser.add_argument(
        "--index-offset",
        type=int,
        default=0,
        help="смещение счётчика task_id/seed: добавление эпизодов к уже созданному корпусу",
    )
    parser.add_argument("--alias", default=_ALIAS)
    args = parser.parse_args()
    objectives = [item.strip() for item in args.objectives.split(",") if item.strip()]
    if not objectives or args.per_objective < 1:
        raise SystemExit("нужны непустые objectives и per_objective >= 1")
    train_dir = args.out / "train"
    train_dir.mkdir(parents=True, exist_ok=True)

    expected = args.per_objective * len(objectives)
    summary: dict[str, Any] = {
        "alias": args.alias,
        "world_recipe": CURRICULUM_V3,
        "seed_base": args.seed_base,
        "expected": expected,
        "written": 0,
        "discarded": {},
        "steps_total": 0,
        "steps_rejected": 0,
        "objectives": {},
    }
    counter = 0
    for objective in objectives:
        per_objective = 0
        for index in range(args.per_objective):
            number = args.index_offset + counter
            seed = args.seed_base + number
            language = "ru" if index % 2 == 0 else "en"
            task_id = f"train-v4x-{number:06d}-{objective}-{language}"
            episode_id = f"teacher-{task_id}-{args.alias}"
            transitions, outcome = generate_episode(objective, seed, episode_id)
            counter += 1
            if outcome != "goal":
                summary["discarded"][outcome] = summary["discarded"].get(outcome, 0) + 1
                continue
            result = {
                "alias": args.alias,
                "task_id": task_id,
                "objective": objective,
                "success": True,
                "reason": "verified",
                "latency_ms": 0.0,
                "error": "",
                "seed": seed,
                "world_id": "simple-3d-v1",
                "language": language,
                "world_recipe": CURRICULUM_V3,
                "transitions": [item.to_dict() for item in transitions],
            }
            try:
                replay_teacher_result(result)
            except DataGateError as exc:
                summary["discarded"]["replay_failed"] = (
                    summary["discarded"].get("replay_failed", 0) + 1
                )
                print(f"replay_failed {task_id}: {exc}", flush=True)
                continue
            _write_json(train_dir / f"{task_id}-{args.alias}.json", result)
            per_objective += 1
            summary["written"] += 1
            summary["steps_total"] += len(transitions)
            summary["steps_rejected"] += sum(
                1 for item in transitions if not item.result.accepted
            )
    summary["objectives"] = {
        objective: {
            "written": sum(
                1
                for path in train_dir.glob(f"*{objective}*.json")
            ),
        }
        for objective in objectives
    }
    _write_json(args.out / "generation-summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["written"] == expected else 1


if __name__ == "__main__":
    raise SystemExit(main())
