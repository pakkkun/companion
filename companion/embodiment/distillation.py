"""Data gate: независимый replay и экспорт проверенных teacher-последовательностей."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from .action_format import serialize_action
from .contracts import (
    AuditoryCue,
    BodyAction,
    Observation,
    StepResult,
    Vec3,
    VisibleEntity,
    WorldEvent,
)
from .simple_world import SimpleWorld
from .teacher import (
    DEFAULT_WORLD_RECIPE,
    TeacherTransition,
    goal_succeeded,
    history_messages,
    teacher_messages,
)

DATASET_SCHEMA = "verified-sequence-v1"


class DataGateError(ValueError):
    """Отчёт нельзя считать воспроизводимым физическим опытом."""


def _canonical(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise DataGateError(f"{name} должен быть объектом")
    return value


def _vec(raw: Any) -> Vec3:
    values = _mapping(raw, "vector")
    return Vec3(float(values["x"]), float(values["y"]), float(values["z"]))


def _observation(raw: Any) -> Observation:
    value = _mapping(raw, "observation")
    return Observation(
        world_id=str(value["world_id"]),
        episode_id=str(value["episode_id"]),
        tick=int(value["tick"]),
        sim_time=float(value["sim_time"]),
        position=_vec(value["position"]),
        velocity=_vec(value["velocity"]),
        heading=float(value["heading"]),
        energy=float(value["energy"]),
        health=float(value["health"]),
        held_entity_id=str(value["held_entity_id"]),
        visible=tuple(
            VisibleEntity(
                str(item["entity_id"]),
                str(item["kind"]),
                _vec(item["relative"]),
                float(item["distance"]),
            )
            for item in value["visible"]
        ),
        sounds=tuple(
            AuditoryCue(
                str(item["entity_id"]),
                str(item["kind"]),
                _vec(item["relative"]),
                float(item["loudness"]),
            )
            for item in value["sounds"]
        ),
        contacts=tuple(str(item) for item in value["contacts"]),
        unavailable=tuple(str(item) for item in value["unavailable"]),
    )


def _action(raw: Any) -> BodyAction:
    value = _mapping(raw, "action")
    return BodyAction(
        verb=str(value["verb"]),
        direction=_vec(value["direction"]),
        entity_id=str(value["entity_id"]),
        amount=float(value["amount"]),
    )


def _transition(raw: Any) -> TeacherTransition:
    value = _mapping(raw, "transition")
    result = _mapping(value["result"], "result")
    if type(result["accepted"]) is not bool:
        raise DataGateError("accepted должен быть boolean")
    events = tuple(
        WorldEvent(
            kind=str(item["kind"]),
            detail=str(item["detail"]),
            entity_id=str(item["entity_id"]),
            data=_mapping(item["data"], "event.data"),
        )
        for item in result["events"]
    )
    return TeacherTransition(
        before=_observation(value["before"]),
        action=_action(value["action"]),
        result=StepResult(
            observation=_observation(result["after"]),
            accepted=result["accepted"],
            reason=str(result["reason"]),
            events=events,
        ),
    )


def _same(left: Any, right: Any) -> bool:
    return _canonical(left) == _canonical(right)


def _result_provenance(raw: dict[str, Any]) -> tuple[int, str, str]:
    if raw.get("success") is not True or raw.get("reason") != "verified":
        raise DataGateError("траектория не подтверждена целью")
    seed = raw.get("seed")
    if type(seed) is not int:
        raise DataGateError("отсутствует точный seed")
    world_id = str(raw["world_id"])
    if world_id != "simple-3d-v1":
        raise DataGateError("неподдерживаемый world_id")
    language = str(raw.get("language", "ru"))
    if language not in {"ru", "en"}:
        raise DataGateError("language должен быть ru или en")
    return seed, world_id, language


def reset_world_recipe(recipe: str, seed: int, episode_id: str) -> tuple[Any, Observation]:
    if recipe == DEFAULT_WORLD_RECIPE:
        world = SimpleWorld()
    elif recipe in {
        "simple-3d-curriculum-v2",
        "simple-3d-curriculum-v3-visible-resource",
    }:
        from .corpus import curriculum_world, curriculum_world_v3

        world = (
            curriculum_world(seed)
            if recipe == "simple-3d-curriculum-v2"
            else curriculum_world_v3(seed)
        )
    else:
        raise DataGateError("неподдерживаемый world_recipe")
    return world, world.reset(seed=seed, episode_id=episode_id)


def replay_teacher_result(raw: dict[str, Any]) -> dict[str, Any]:
    """Повторить каждый action в новом мире и сверить весь физический результат."""
    try:
        seed, world_id, language = _result_provenance(raw)
        rows = raw["transitions"]
        if not isinstance(rows, list) or not rows:
            raise DataGateError("пустая успешная траектория")
        transitions = [_transition(row) for row in rows]
        episode_id = transitions[0].before.episode_id
        if not episode_id:
            raise DataGateError("отсутствует episode_id")
        requested_recipe = str(raw.get("world_recipe", ""))
        recipes = [requested_recipe] if requested_recipe else [
            DEFAULT_WORLD_RECIPE,
            "simple-3d-curriculum-v2",
        ]
        world = None
        initial = None
        actual_recipe = ""
        for recipe in recipes:
            candidate_world, candidate_initial = reset_world_recipe(recipe, seed, episode_id)
            if _same(candidate_initial.to_dict(), transitions[0].before.to_dict()):
                world = candidate_world
                initial = candidate_initial
                actual_recipe = recipe
                break
        if world is None or initial is None:
            raise DataGateError("initial_observation_mismatch")
        for index, transition in enumerate(transitions):
            if transition.before.episode_id != episode_id:
                raise DataGateError("episode_changed_inside_trajectory")
            if not _same(world.observe().to_dict(), transition.before.to_dict()):
                raise DataGateError(f"before_observation_mismatch:{index}")
            actual = world.step(transition.action)
            expected = transition.result
            if not (
                actual.accepted == expected.accepted
                and actual.reason == expected.reason
                and actual.events == expected.events
                and _same(
                    actual.observation.to_dict(), expected.observation.to_dict()
                )
            ):
                raise DataGateError(f"physical_result_mismatch:{index}")
        if not goal_succeeded(str(raw["objective"]), initial, transitions):
            raise DataGateError("physical_goal_not_reproduced")
        return {
            "alias": str(raw["alias"]),
            "task_id": str(raw["task_id"]),
            "objective": str(raw["objective"]),
            "seed": seed,
            "world_id": world_id,
            "language": language,
            "world_recipe": actual_recipe,
            "episode_id": episode_id,
            "transitions": transitions,
        }
    except DataGateError:
        raise
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise DataGateError(f"повреждённая provenance: {exc}") from exc


def _validate_report(report: dict[str, Any]) -> None:
    provenance = report.get("provenance")
    if report.get("verified_only") is not True or not isinstance(provenance, dict):
        raise DataGateError("отчёт не содержит обязательную provenance")
    if (
        provenance.get("source") != "simple-3d-v1"
        or provenance.get("personal_data") is not False
        or provenance.get("acceptance") != "physical_goal_only"
        or provenance.get("native_vision_evaluated") is not False
    ):
        raise DataGateError("provenance не соответствует simulation-only data gate")


def _collect_verified(rows: list[Any]) -> dict[str, Any]:
    verified: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    seen_episodes: dict[str, str] = {}
    duplicates = 0
    skipped_unverified = 0
    for index, raw in enumerate(rows):
        if not isinstance(raw, dict):
            rejected.append({"index": index, "error": "result_not_object"})
            continue
        if raw.get("success") is not True:
            skipped_unverified += 1
            continue
        try:
            item = replay_teacher_result(raw)
            fingerprint = _canonical(raw)
            previous = seen_episodes.get(item["episode_id"])
            if previous == fingerprint:
                duplicates += 1
                continue
            if previous is not None:
                raise DataGateError("conflicting_duplicate_episode")
            seen_episodes[item["episode_id"]] = fingerprint
            verified.append(item)
        except DataGateError as exc:
            rejected.append(
                {
                    "index": index,
                    "alias": str(raw.get("alias", "")),
                    "task_id": str(raw.get("task_id", "")),
                    "error": str(exc),
                }
            )
    return {
        "verified": verified,
        "rejected": rejected,
        "duplicates": duplicates,
        "skipped_unverified": skipped_unverified,
    }


def _sequence_examples(
    item: dict[str, Any], split: str, action_format: str = "json"
) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []
    for step, transition in enumerate(item["transitions"]):
        if transition.result.accepted:
            messages = teacher_messages(
                item["objective"],
                transition.before,
                history,
                item["language"],
                action_format=action_format,
            )
            target = (
                serialize_action(transition.action)
                if action_format == "compact"
                else _canonical(transition.action.to_dict())
            )
            example_id = hashlib.sha256(
                _canonical(
                    {
                        "episode_id": item["episode_id"],
                        "step": step,
                        "messages": messages,
                        "target": target,
                    }
                ).encode("utf-8")
            ).hexdigest()
            examples.append(
                {
                    "schema": DATASET_SCHEMA,
                    "example_id": example_id,
                    "split": split,
                    "teacher": item["alias"],
                    "task_id": item["task_id"],
                    "objective": item["objective"],
                    "seed": item["seed"],
                    "world_id": item["world_id"],
                    "language": item["language"],
                    "world_recipe": item["world_recipe"],
                    "episode_id": item["episode_id"],
                    "step": step,
                    "messages": messages,
                    "target": target,
                    "loss": "target_only",
                    "context_loss_masked": True,
                    "verification": {
                        "physical_replay": True,
                        "goal_reproduced": True,
                        "transition_accepted": True,
                    },
                }
            )
        history.extend(
            history_messages(transition.action, transition.result, action_format)
        )
    return examples


def build_dataset(
    report: dict[str, Any],
    *,
    validation_episodes: set[str],
    test_episodes: set[str],
    action_format: str = "json",
) -> dict[str, Any]:
    """Экспортировать accepted targets; split назначается только целым эпизодам."""
    if action_format not in {"json", "compact"}:
        raise DataGateError("action_format должен быть json или compact")
    _validate_report(report)
    if not validation_episodes or not test_episodes:
        raise DataGateError("нужны непустые validation и test episode IDs")
    if validation_episodes & test_episodes:
        raise DataGateError("validation и test пересекаются")
    rows = report.get("results")
    if not isinstance(rows, list):
        raise DataGateError("results должен быть списком")
    collected = _collect_verified(rows)
    verified = collected["verified"]
    available = {item["episode_id"] for item in verified}
    missing = (validation_episodes | test_episodes) - available
    if missing:
        raise DataGateError(f"holdout episodes не подтверждены: {sorted(missing)}")

    examples: list[dict[str, Any]] = []
    for item in verified:
        split = "train"
        if item["episode_id"] in validation_episodes:
            split = "validation"
        elif item["episode_id"] in test_episodes:
            split = "test"
        examples.extend(_sequence_examples(item, split, action_format))

    if not examples:
        raise DataGateError("после replay не осталось accepted targets")
    split_examples = Counter(item["split"] for item in examples)
    split_episodes = {
        split: len({item["episode_id"] for item in examples if item["split"] == split})
        for split in ("train", "validation", "test")
    }
    if not all(split_episodes.values()):
        raise DataGateError("один из split не содержит accepted targets")
    manifest = {
        "schema": DATASET_SCHEMA,
        "action_format": action_format,
        "data_gate_passed": True,
        "training_start_allowed": False,
        "remaining_gates": ["resource_gate", "pilot_gate"],
        "examples": len(examples),
        "verified_trajectories": len(verified),
        "skipped_unverified": collected["skipped_unverified"],
        "duplicates": collected["duplicates"],
        "rejected": collected["rejected"],
        "split_examples": dict(split_examples),
        "split_episodes": split_episodes,
        "languages": dict(Counter(item["language"] for item in examples)),
        "world_recipes": dict(Counter(item["world_recipe"] for item in examples)),
        "validation_episodes": sorted(validation_episodes),
        "test_episodes": sorted(test_episodes),
        "native_vision_evaluated": False,
        "personal_data": False,
        "teacher_reasoning_used": False,
        "accepted_targets_only": True,
        "context_loss_masked": True,
    }
    return {"examples": examples, "manifest": manifest}


def write_dataset(
    dataset: dict[str, Any], output_dir: Path, *, source_report: Path | None = None
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    lines = "".join(
        json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n"
        for item in dataset["examples"]
    ).encode("utf-8")
    data_path = output_dir / "trajectories.jsonl"
    temporary = data_path.with_suffix(".jsonl.tmp")
    temporary.write_bytes(lines)
    temporary.replace(data_path)
    manifest = dict(dataset["manifest"])
    manifest["dataset_sha256"] = hashlib.sha256(lines).hexdigest()
    if source_report is not None:
        manifest["source_report_sha256"] = hashlib.sha256(
            source_report.read_bytes()
        ).hexdigest()
    manifest_path = output_dir / "manifest.json"
    temporary_manifest = manifest_path.with_suffix(".json.tmp")
    temporary_manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary_manifest.replace(manifest_path)
    return manifest


__all__ = [
    "DATASET_SCHEMA",
    "DataGateError",
    "build_dataset",
    "replay_teacher_result",
    "reset_world_recipe",
    "write_dataset",
]
