"""Маленький direct-label corpus для телефона/Colab smoke, не для pilot-обучения."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .contracts import BodyAction, Vec3
from .distillation import build_dataset, write_dataset
from .simple_world import SimpleWorld
from .teacher import (
    TeacherResult,
    TeacherTransition,
    goal_succeeded,
)


def _result(task_id: str, objective: str, seed: int) -> dict[str, Any]:
    episode_id = f"smoke-{task_id}"
    world = SimpleWorld()
    frame = world.reset(seed=seed, episode_id=episode_id)
    initial = frame
    target_verb = {
        "energy_transfer": "consume",
        "inspect": "inspect",
        "lift": "lift",
    }[objective]
    actions = [
        BodyAction("move", direction=Vec3(1, 0)),
        BodyAction(target_verb, entity_id="entity-a"),
    ]
    transitions: list[TeacherTransition] = []
    for action in actions:
        outcome = world.step(action)
        transitions.append(TeacherTransition(frame, action, outcome))
        frame = outcome.observation
    if not goal_succeeded(objective, initial, transitions):
        raise ValueError("smoke oracle не достиг физической цели")
    return TeacherResult(
        alias="procedural-smoke-oracle",
        task_id=task_id,
        objective=objective,
        success=True,
        reason="verified",
        latency_ms=0.0,
        transitions=transitions,
        seed=seed,
        world_id="simple-3d-v1",
    ).to_dict()


def create_smoke_dataset(output_dir: Path) -> dict[str, Any]:
    """Технические labels проверяются тем же replay gate; teacher здесь не вызывался."""
    report = {
        "verified_only": True,
        "results": [
            _result("energy", "energy_transfer", 7),
            _result("inspect", "inspect", 11),
            _result("lift", "lift", 13),
        ],
        "provenance": {
            "source": "simple-3d-v1",
            "personal_data": False,
            "native_vision_evaluated": False,
            "acceptance": "physical_goal_only",
        },
    }
    dataset = build_dataset(
        report,
        validation_episodes={"smoke-inspect"},
        test_episodes={"smoke-lift"},
    )
    dataset["manifest"].update(
        {
            "training_start_allowed": False,
            "smoke_only": True,
            "teacher": "procedural_direct_labels_not_hosted_teacher",
        }
    )
    return write_dataset(dataset, output_dir)


__all__ = ["create_smoke_dataset"]
