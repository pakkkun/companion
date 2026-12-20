"""Перезапуск записанных teacher-траекторий с квантованными действиями — без LLM-запросов.

Решения LLM-учителя (глагол, сущность, направление) сохраняются как есть. Перед
world.step действие округляется до ACTION_DECIMALS, физика пересчитывается
заново: новый отчёт остаётся честным — transitions это ровно то, что мир
произвёл из записанных действий, а не округлённая копия чужого результата.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from companion.embodiment.contracts import BodyAction, Vec3
from companion.embodiment.distillation import DataGateError, reset_world_recipe
from companion.embodiment.teacher import (
    TeacherTransition,
    goal_succeeded,
    quantize_amount,
    quantize_vector,
)


def _quantized_action(raw: dict[str, Any]) -> BodyAction:
    value = raw["action"]
    direction = value["direction"]
    return BodyAction(
        verb=str(value["verb"]),
        direction=quantize_vector(
            Vec3(
                float(direction["x"]),
                float(direction["y"]),
                float(direction["z"]),
            )
        ),
        entity_id=str(value["entity_id"]),
        amount=quantize_amount(float(value["amount"])),
    )


def _same_json(left: Any, right: Any) -> bool:
    return json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


def resimulate_result(raw: dict[str, Any]) -> dict[str, Any]:
    """Успешный эпизод перезапускается с квантованными действиями; остальные как есть."""
    if not raw.get("success") or raw.get("reason") != "verified":
        return raw
    rows = raw.get("transitions")
    if not isinstance(rows, list) or not rows:
        raise ValueError("пустая успешная траектория")
    episode_id = str(rows[0]["before"]["episode_id"])
    world, frame = reset_world_recipe(
        str(raw.get("world_recipe", "")), int(raw["seed"]), episode_id
    )
    if not _same_json(frame.to_dict(), rows[0]["before"]):
        raise ValueError("initial_observation_mismatch")
    initial = frame
    transitions: list[TeacherTransition] = []
    for row in rows:
        before = frame
        action = _quantized_action(row)
        result = world.step(action)
        transitions.append(TeacherTransition(before, action, result))
        frame = result.observation
    success = goal_succeeded(str(raw["objective"]), initial, transitions)
    new_result = dict(raw)
    new_result["transitions"] = [item.to_dict() for item in transitions]
    new_result["success"] = success
    new_result["reason"] = "verified" if success else "resimulation_lost_goal"
    return new_result


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Resimulate teacher corpus with quantized actions"
    )
    parser.add_argument(
        "--src", type=Path, required=True, help="родительский каталог с каталогами split"
    )
    parser.add_argument("--dst", type=Path, required=True)
    parser.add_argument("--splits", default="train,validation,test")
    args = parser.parse_args()
    summary: dict[str, Any] = {}
    for split in [item.strip() for item in args.splits.split(",") if item.strip()]:
        source_dir = args.src / split
        if not source_dir.is_dir():
            raise SystemExit(f"нет каталога split: {source_dir}")
        target_dir = args.dst / split
        target_dir.mkdir(parents=True, exist_ok=True)
        stats: dict[str, Any] = {
            "passed_through": 0,
            "resimulated": 0,
            "lost_goal": 0,
            "errors": 0,
        }
        errors: list[str] = []
        for path in sorted(source_dir.glob("*.json")):
            raw = json.loads(path.read_text(encoding="utf-8"))
            was_verified = bool(raw.get("success")) and raw.get("reason") == "verified"
            try:
                new_result = resimulate_result(raw)
            except (DataGateError, KeyError, TypeError, ValueError, OverflowError) as exc:
                stats["errors"] += 1
                errors.append(f"{path.name}: {exc}")
                continue
            if not was_verified:
                stats["passed_through"] += 1
            elif new_result["success"]:
                stats["resimulated"] += 1
            else:
                stats["lost_goal"] += 1
            _write_json(target_dir / path.name, new_result)
        summary[split] = stats
        if errors:
            summary[split]["error_samples"] = errors[:10]
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 1 if any(item["errors"] for item in summary.values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())