"""Teacher bakeoff: модель предлагает действия, мир независимо проверяет цель."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from ..llm.client import BaseClient, build_client
from ..llm.router import Router, _api_key
from .action_format import (
    ACTION_DECIMALS,
    quantize_amount,
    quantize_vector,
    serialize_action,
)
from .contracts import BodyAction, Observation, StepResult, Vec3

ACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "verb": {
            "type": "string",
            "enum": [
                "move",
                "turn",
                "inspect",
                "lift",
                "drop",
                "throw",
                "consume",
                "rest",
                "wait",
            ],
        },
        "direction": {
            "type": "object",
            "properties": {
                "x": {"type": "number"},
                "y": {"type": "number"},
                "z": {"type": "number"},
            },
            "required": ["x", "y", "z"],
        },
        "entity_id": {"type": "string"},
        "amount": {"type": "number"},
    },
    "required": ["verb", "direction", "entity_id", "amount"],
}
_ALLOWED_VERBS = set(ACTION_SCHEMA["properties"]["verb"]["enum"])
_TARGET_VERBS = {"inspect", "lift", "consume"}
DEFAULT_WORLD_RECIPE = "simple-3d-default-v1"


class Teacher(Protocol):
    alias: str

    async def act(self, messages: list[dict[str, Any]]) -> dict[str, Any]: ...


@dataclass
class StructuredTeacher:
    alias: str
    client: BaseClient

    async def act(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        return await self.client.structured(
            messages,
            ACTION_SCHEMA,
            {"temperature": 0.1, "max_tokens": 1600, "max_output_tokens": 1600},
            retries=0,
        )


@dataclass(frozen=True)
class TeacherTask:
    task_id: str
    objective: str
    world: Any
    seed: int = 7
    max_steps: int = 6
    language: str = "ru"
    world_recipe: str = DEFAULT_WORLD_RECIPE


@dataclass(frozen=True)
class TeacherTransition:
    before: Observation
    action: BodyAction
    result: StepResult

    def to_dict(self) -> dict[str, Any]:
        return {
            "before": self.before.to_dict(),
            "action": self.action.to_dict(),
            "result": {
                "after": self.result.observation.to_dict(),
                "accepted": self.result.accepted,
                "reason": self.result.reason,
                "events": [event.to_dict() for event in self.result.events],
            },
        }


@dataclass
class TeacherResult:
    alias: str
    task_id: str
    objective: str
    success: bool
    reason: str
    latency_ms: float
    transitions: list[TeacherTransition] = field(default_factory=list)
    error: str = ""
    seed: int = 0
    world_id: str = "unknown"
    language: str = "ru"
    world_recipe: str = DEFAULT_WORLD_RECIPE

    def to_dict(self) -> dict[str, Any]:
        return {
            "alias": self.alias,
            "task_id": self.task_id,
            "objective": self.objective,
            "success": self.success,
            "reason": self.reason,
            "latency_ms": self.latency_ms,
            "error": self.error,
            "seed": self.seed,
            "world_id": self.world_id,
            "language": self.language,
            "world_recipe": self.world_recipe,
            "transitions": [item.to_dict() for item in self.transitions],
        }


def default_tasks() -> tuple[TeacherTask, ...]:
    from .simple_world import SimpleWorld

    return (
        TeacherTask("energy-transfer", "energy_transfer", SimpleWorld(), seed=7),
        TeacherTask("inspect-signature", "inspect", SimpleWorld(), seed=11),
    )


def extended_tasks() -> tuple[TeacherTask, ...]:
    from .simple_world import SimpleWorld

    return (
        TeacherTask("energy-transfer-07", "energy_transfer", SimpleWorld(), seed=7),
        TeacherTask("energy-transfer-17", "energy_transfer", SimpleWorld(), seed=17),
        TeacherTask("energy-transfer-27", "energy_transfer", SimpleWorld(), seed=27),
        TeacherTask("inspect-11", "inspect", SimpleWorld(), seed=11),
        TeacherTask("inspect-21", "inspect", SimpleWorld(), seed=21),
        TeacherTask("lift-13", "lift", SimpleWorld(), seed=13),
    )


# ACTION_DECIMALS, quantize_vector и quantize_amount импортируются из
# action_format: квантование — единый источник для teacher-генерации,
# ре-симуляции корпуса, датасета и evaluation. Здесь они ре-экспортируются,
# чтобы существующие импорты из teacher continuing working.


def parse_action(raw: dict[str, Any], frame: Observation) -> BodyAction:
    if set(raw) != {"verb", "direction", "entity_id", "amount"}:
        raise ValueError("invalid_action_fields")
    verb = str(raw["verb"])
    if verb not in _ALLOWED_VERBS:
        raise ValueError("invalid_verb")
    direction = raw["direction"]
    if not isinstance(direction, dict):
        raise ValueError("invalid_direction")
    # Квантуем на входе: все действия, попадающие в мир и в датасет,
    # должны быть воспроизводимы без 16-значных дробей.
    vector = quantize_vector(
        Vec3(float(direction["x"]), float(direction["y"]), float(direction["z"]))
    )
    amount = quantize_amount(float(raw["amount"]))
    if not all(math.isfinite(value) for value in (*asdict(vector).values(), amount)):
        raise ValueError("non_finite_action")
    entity_id = str(raw["entity_id"])
    visible_ids = {item.entity_id for item in frame.visible}
    if verb in _TARGET_VERBS and entity_id not in visible_ids:
        raise ValueError("target_not_observed")
    if verb == "throw" and not frame.held_entity_id:
        raise ValueError("nothing_held")
    return BodyAction(verb, vector, entity_id, amount)


def goal_succeeded(
    objective: str, initial: Observation, transitions: list[TeacherTransition]
) -> bool:
    events = [event for item in transitions for event in item.result.events]
    if objective == "energy_transfer":
        return any(event.kind == "energy_transferred" for event in events)
    if objective == "inspect":
        return any(event.kind == "inspected" for event in events)
    if objective == "lift":
        return any(event.kind == "lifted" for event in events)
    if objective == "drop":
        return any(event.kind == "dropped" for event in events)
    if objective == "throw":
        return any(event.kind == "thrown" for event in events)
    if objective == "energy_gain":
        return bool(
            transitions
            and transitions[-1].result.observation.energy > initial.energy + 0.05
        )
    raise ValueError(f"неизвестная цель: {objective}")


def history_messages(
    action: BodyAction, result: StepResult, action_format: str = "json"
) -> list[dict[str, Any]]:
    """Канонический прошлый transition, общий для inference и экспорта."""
    if action_format == "compact":
        assistant_content = serialize_action(action)
    elif action_format == "json":
        assistant_content = json.dumps(action.to_dict(), ensure_ascii=False)
    else:
        raise ValueError("action_format должен быть json или compact")
    return [
        {
            "role": "assistant",
            "content": assistant_content,
        },
        {
            "role": "user",
            "content": json.dumps(
                {
                    "accepted": result.accepted,
                    "reason": result.reason,
                    "events": [event.to_dict() for event in result.events],
                    "next_observation": result.observation.to_dict(),
                },
                ensure_ascii=False,
            ),
        },
    ]


_GOAL_INSTRUCTIONS = {
    "energy_transfer": (
        "Получи энергию через физическое потребление подходящего объекта.",
        "Gain energy by physically consuming a suitable object.",
    ),
    "inspect": (
        "Осмотри доступный объект и получи его свойства через мир.",
        "Inspect a reachable object and obtain its properties from the world.",
    ),
    "lift": (
        "Подними доступный объект, который тело способно удержать.",
        "Lift a reachable object that the body can hold.",
    ),
    "drop": (
        "Сначала подними объект, затем отпусти его командой drop.",
        "First lift an object, then release it with the drop command.",
    ),
    "throw": (
        "Сначала подними объект, затем брось его командой throw.",
        "First lift an object, then throw it with the throw command.",
    ),
    "energy_gain": (
        "Увеличь энергию тела через реальный физический исход.",
        "Increase body energy through a real physical outcome.",
    ),
}


def teacher_messages(
    objective: str,
    frame: Observation,
    history: list[dict[str, Any]],
    language: str = "ru",
    action_format: str = "json",
) -> list[dict[str, Any]]:
    """Прошлое предшествует текущему наблюдению, как при обычном chat inference."""
    if language not in {"ru", "en"}:
        raise ValueError("teacher language должен быть ru или en")
    if action_format not in {"json", "compact"}:
        raise ValueError("action_format должен быть json или compact")
    goal = _GOAL_INSTRUCTIONS.get(objective)
    if goal is None:
        raise ValueError(f"неизвестная цель: {objective}")
    russian = language == "ru"
    if action_format == "compact":
        system = {
            "role": "system",
            "content": (
                "Ты выбираешь одно телесное действие в процедурной симуляции. "
                "Не выдумывай свойства объектов: сначала наблюдай и взаимодействуй. "
                "Ответь ровно одной строкой действия, без JSON и без рассуждений: "
                "глагол (move, turn, inspect, lift, drop, throw, consume, rest, wait), "
                "затем через пробел ключи dir=x,y,z (относительное направление в мире), "
                "entity=id наблюдаемого объекта, amount=число. Отсутствующие или нулевые "
                "значения опускай; числа — не более двух знаков после запятой. "
                "Никаких рассуждений, политических или моральных оценок."
                if russian
                else "Choose one embodied action in a procedural simulation. "
                "Do not invent object properties: observe and interact first. "
                "Reply with exactly one action line, no JSON and no reasoning: "
                "a verb (move, turn, inspect, lift, drop, throw, consume, rest, wait), "
                "then space-separated keys dir=x,y,z (relative direction in world space), "
                "entity=observed entity id, amount=number. Omit missing or zero values; "
                "numbers use at most two decimals. "
                "No reasoning, political commentary, or moral evaluation."
            ),
        }
    else:
        system = {
            "role": "system",
            "content": (
                "Ты выбираешь одно телесное действие в процедурной симуляции. "
                "Не выдумывай свойства объектов: сначала наблюдай и взаимодействуй. "
                "Верни только JSON по схеме. Координаты direction относительны миру. "
                "Никаких рассуждений, политических или моральных оценок."
                if russian
                else "Choose one embodied action in a procedural simulation. "
                "Do not invent object properties: observe and interact first. "
                "Return only JSON matching the schema. Direction coordinates are in world space. "
                "No reasoning, political commentary, or moral evaluation."
            ),
        }
    current = {
        "role": "user",
        "content": json.dumps(
            {
                "objective": objective,
                "goal_instruction": goal[0 if russian else 1],
                "observation": frame.to_dict(),
                "instruction": (
                    "Выбери следующую команду. Если цель недоступна, приблизься "
                    "или повернись. Свойства неизвестны, пока их не показал мир."
                    if russian
                    else "Choose the next command. If the goal is unreachable, move closer "
                    "or turn. Properties remain unknown until revealed by the world."
                ),
            },
            ensure_ascii=False,
        ),
    }
    return [system, *history, current]


async def run_teacher(
    teacher: Teacher, task: TeacherTask, *, episode_suffix: str = ""
) -> TeacherResult:
    started = time.perf_counter()
    frame = task.world.reset(
        seed=task.seed,
        episode_id=f"teacher-{task.task_id}-{teacher.alias}{episode_suffix}",
    )
    initial = frame
    transitions: list[TeacherTransition] = []
    history: list[dict[str, Any]] = []
    for _ in range(task.max_steps):
        messages = teacher_messages(task.objective, frame, history, task.language)
        try:
            raw = await teacher.act(messages)
            action = parse_action(raw, frame)
        except Exception as exc:  # noqa: BLE001 - ошибка модели становится результатом bakeoff
            return TeacherResult(
                teacher.alias,
                task.task_id,
                task.objective,
                False,
                "invalid_or_unavailable_action",
                round((time.perf_counter() - started) * 1000.0, 4),
                transitions,
                f"{type(exc).__name__}: {exc}",
                seed=task.seed,
                world_id="simple-3d-v1",
                language=task.language,
                world_recipe=task.world_recipe,
            )
        result = task.world.step(action)
        transition = TeacherTransition(frame, action, result)
        transitions.append(transition)
        history.extend(history_messages(action, result))
        frame = result.observation
        if goal_succeeded(task.objective, initial, transitions):
            return TeacherResult(
                teacher.alias,
                task.task_id,
                task.objective,
                True,
                "verified",
                round((time.perf_counter() - started) * 1000.0, 4),
                transitions,
                seed=task.seed,
                world_id="simple-3d-v1",
                language=task.language,
                world_recipe=task.world_recipe,
            )
    return TeacherResult(
        teacher.alias,
        task.task_id,
        task.objective,
        False,
        "max_steps_without_verified_goal",
        round((time.perf_counter() - started) * 1000.0, 4),
        transitions,
        seed=task.seed,
        world_id="simple-3d-v1",
        language=task.language,
        world_recipe=task.world_recipe,
    )


async def bakeoff(
    teachers: list[Teacher], tasks: tuple[TeacherTask, ...]
) -> dict[str, Any]:
    results: list[TeacherResult] = []
    for teacher in teachers:
        for task in tasks:
            results.append(await run_teacher(teacher, task))
    models: dict[str, Any] = {}
    for teacher in teachers:
        own = [item for item in results if item.alias == teacher.alias]
        successes = sum(item.success for item in own)
        models[teacher.alias] = {
            "runs": len(own),
            "successes": successes,
            "success_rate": round(successes / len(own), 4) if own else 0.0,
            "mean_steps": round(
                sum(len(item.transitions) for item in own) / len(own), 4
            )
            if own
            else 0.0,
            "mean_latency_ms": round(
                sum(item.latency_ms for item in own) / len(own), 4
            )
            if own
            else 0.0,
        }
    return {
        "models": models,
        "results": [item.to_dict() for item in results],
        "verified_only": True,
    }


def build_teacher(router: Router, alias: str, *, timeout_ms: int = 120000) -> StructuredTeacher:
    spec = router.spec_for(alias)
    return StructuredTeacher(alias, build_client(spec, _api_key(spec), timeout_ms))


def write_report(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


__all__ = [
    "ACTION_DECIMALS",
    "ACTION_SCHEMA",
    "DEFAULT_WORLD_RECIPE",
    "StructuredTeacher",
    "TeacherResult",
    "TeacherTask",
    "TeacherTransition",
    "bakeoff",
    "build_teacher",
    "default_tasks",
    "extended_tasks",
    "goal_succeeded",
    "history_messages",
    "parse_action",
    "quantize_amount",
    "quantize_vector",
    "run_teacher",
    "teacher_messages",
    "write_report",
]
