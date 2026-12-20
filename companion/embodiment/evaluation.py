"""Held-out evaluation: студент генерирует действия, мир проверяет физическую цель."""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Any, Protocol

from .action_format import parse_action_text
from .action_format import repair_action_text as repair_compact_action_text
from .action_repair import repair_action_text
from .distillation import reset_world_recipe
from .teacher import (
    TeacherTransition,
    goal_succeeded,
    history_messages,
    parse_action,
    teacher_messages,
)
from .training_data import TrajectoryDataset, format_prompt


class ActionGenerator(Protocol):
    # Сырой текст последнего вывода: нужен для диагностики, когда parse_action
    # отклоняет действие, а GeneratedTextError при этом не возникает.
    last_raw_text: str

    def generate(self, messages: list[dict[str, Any]]) -> dict[str, Any]: ...


class GeneratedTextError(ValueError):
    """Разбор ответа студента не удался; сырой текст нужен для диагностики формата."""

    def __init__(self, message: str, raw_text: str) -> None:
        super().__init__(message)
        self.raw_text = raw_text


class StudentActionGenerator:
    def __init__(
        self,
        *,
        model: Any,
        processor: Any,
        max_length: int,
        max_new_tokens: int,
        action_format: str = "json",
    ) -> None:
        import torch

        if action_format not in {"json", "compact"}:
            raise ValueError("action_format должен быть json или compact")
        self.model = model
        self.processor = processor
        self.max_length = max_length
        self.max_new_tokens = max_new_tokens
        self.action_format = action_format
        self.last_raw_text = ""
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()
        self.model.config.use_cache = True
        self.model.generation_config.use_cache = True

    def _inputs(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        import torch

        prepared = self.processor.prepare(format_prompt(messages))
        ids = prepared["input_ids"][:-1]
        types = prepared["mm_token_type_ids"][:-1]
        budget = self.max_length - self.max_new_tokens
        if budget < 2:
            raise ValueError("max_new_tokens не оставляет места prompt")
        ids = [ids[0], *ids[1:][-(budget - 1) :]] if len(ids) > budget else ids
        types = (
            [types[0], *types[1:][-(budget - 1) :]] if len(types) > budget else types
        )
        return {
            "input_ids": torch.tensor([ids], dtype=torch.long, device=self.device),
            "mm_token_type_ids": torch.tensor(
                [types], dtype=torch.long, device=self.device
            ),
            "attention_mask": torch.ones((1, len(ids)), dtype=torch.long, device=self.device),
        }

    @staticmethod
    def _json_object(text: str) -> dict[str, Any]:
        start = text.find("{")
        if start < 0:
            raise ValueError("generated_text_without_json")
        value, end = json.JSONDecoder().raw_decode(text[start:])
        if not isinstance(value, dict) or text[start + end :].strip():
            raise ValueError("generated_action_is_not_single_json_object")
        return value

    def generate(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        import torch

        inputs = self._inputs(messages)
        prompt_length = inputs["input_ids"].shape[1]
        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=int(self.processor.config["pad_token_id"]),
                eos_token_id=int(self.processor.config["eos_token_id"]),
            )
        text = self.processor.decode(output[0][prompt_length:].tolist()).strip()
        self.last_raw_text = text
        try:
            if self.action_format == "compact":
                return parse_action_text(text)
            return self._json_object(text)
        except ValueError as exc:
            # Сырой текст сохраняем: без него нельзя понять, где ломается формат.
            raise GeneratedTextError(str(exc), text) from exc


def _episodes(dataset: TrajectoryDataset) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for example in dataset.examples:
        grouped[str(example["episode_id"])].append(example)
    episodes: list[dict[str, Any]] = []
    for episode_id, examples in sorted(grouped.items()):
        examples.sort(key=lambda item: int(item["step"]))
        first = examples[0]
        episodes.append(
            {
                "episode_id": episode_id,
                "objective": str(first["objective"]),
                "seed": int(first["seed"]),
                "world_id": str(first["world_id"]),
                "language": str(first.get("language", "ru")),
                "world_recipe": str(first.get("world_recipe", "simple-3d-default-v1")),
            }
        )
    return episodes


def _repair_for_format(action_format: str) -> Any:
    if action_format == "compact":
        return repair_compact_action_text
    if action_format == "json":
        return repair_action_text
    raise ValueError("action_format в манифесте датасета неизвестен")


def _episode_record(
    generator: ActionGenerator,
    task: dict[str, Any],
    repair: Any,
    action_format: str,
    max_steps: int,
) -> dict[str, Any]:
    """Один эпизод: генерация, физика и сырые выводы для диагностики провалов."""
    world, frame = reset_world_recipe(
        task["world_recipe"], task["seed"], task["episode_id"]
    )
    initial = frame
    history: list[dict[str, Any]] = []
    transitions: list[TeacherTransition] = []
    trace: list[dict[str, Any]] = []
    error = ""
    raw_output = ""
    raw_outputs: list[str] = []
    repaired_steps = 0
    for _ in range(max_steps):
        step_repaired = False
        try:
            raw = generator.generate(
                teacher_messages(
                    task["objective"],
                    frame,
                    history,
                    task["language"],
                    action_format=action_format,
                )
            )
        except GeneratedTextError as exc:
            # Строгий разбор не прошёл: пробуем мягкий, но помечаем шаг как repaired.
            raw_output = exc.raw_text
            if exc.raw_text:
                raw_outputs.append(exc.raw_text)
            try:
                raw = repair(exc.raw_text)
            except ValueError as repair_exc:
                error = f"invalid_action: {repair_exc}"
                break
            repaired_steps += 1
            step_repaired = True
        except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
            error = f"invalid_action: {exc}"
            break
        else:
            # Успешный вывод тоже пишем: если действие отклонит parse_action
            # (например nothing_held), сырой текст всё равно нужен для разбора.
            step_text = str(getattr(generator, "last_raw_text", ""))
            if step_text:
                raw_outputs.append(step_text)
        try:
            action = parse_action(raw, frame)
        except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
            error = f"invalid_action: {exc}"
            break
        result = world.step(action)
        transitions.append(TeacherTransition(frame, action, result))
        trace.append(
            {
                "action": action.to_dict(),
                "accepted": result.accepted,
                "reason": result.reason,
                "repaired": step_repaired,
                "events": [event.to_dict() for event in result.events],
            }
        )
        history.extend(history_messages(action, result, action_format))
        frame = result.observation
        if goal_succeeded(task["objective"], initial, transitions):
            break
    success = goal_succeeded(task["objective"], initial, transitions)
    record: dict[str, Any] = {
        "success": success,
        "success_strict": success and repaired_steps == 0,
        "repaired_steps": repaired_steps,
        "steps": len(transitions),
        "error": error,
        "trace": trace,
    }
    if raw_output:
        record["raw_output"] = raw_output
    if raw_outputs:
        record["raw_outputs"] = raw_outputs
    return record


def evaluate_generated_episodes(
    generator: ActionGenerator,
    dataset: TrajectoryDataset,
    *,
    max_steps: int,
    max_episodes: int = 0,
) -> dict[str, Any]:
    """Каждый episode начинается с reset; teacher history не подсовывается.

    Две метрики честности: `successes` — только строгий вывод модели без починки;
    `successes_repaired` — с мягким разбором формата (action_repair).
    """
    episodes = _episodes(dataset)
    action_format = str(dataset.manifest.get("action_format", "json"))
    repair = _repair_for_format(action_format)
    if max_episodes > 0:
        episodes = episodes[:max_episodes]
    results: list[dict[str, Any]] = []
    for task in episodes:
        if task["world_id"] != "simple-3d-v1":
            raise ValueError("evaluation поддерживает только simple-3d-v1")
        results.append(
            {
                **task,
                **_episode_record(
                    generator, task, repair, action_format, max_steps
                ),
            }
        )
    strict_successes = sum(item["success_strict"] for item in results)
    successes = sum(item["success"] for item in results)
    reasons: dict[str, int] = defaultdict(int)
    for item in results:
        if item["error"]:
            reasons[item["error"]] += 1
    return {
        "episodes": len(results),
        "successes": strict_successes,
        "success_rate": round(strict_successes / len(results), 6) if results else 0.0,
        "successes_repaired": successes,
        "success_rate_repaired": round(successes / len(results), 6) if results else 0.0,
        "repaired_episodes": sum(item["repaired_steps"] > 0 for item in results),
        "invalid_action_episodes": sum(bool(item["error"]) for item in results),
        "invalid_action_reasons": dict(sorted(reasons.items())),
        "mean_steps": round(sum(item["steps"] for item in results) / len(results), 6)
        if results
        else 0.0,
        "teacher_history_supplied": False,
        "physical_goal_required": True,
        "results": results,
    }


__all__ = [
    "GeneratedTextError",
    "StudentActionGenerator",
    "evaluate_generated_episodes",
]
