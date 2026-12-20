"""Независимая проверка teacher-траекторий физическим миром."""

from __future__ import annotations

import json
import math
from pathlib import Path

from companion.embodiment import SimpleWorld
from companion.embodiment.teacher import (
    TeacherTask,
    bakeoff,
    default_tasks,
    extended_tasks,
    parse_action,
    run_teacher,
    write_report,
)


def _action(verb, entity_id="", x=0.0, y=0.0, z=0.0, amount=0.0):
    return {
        "verb": verb,
        "direction": {"x": x, "y": y, "z": z},
        "entity_id": entity_id,
        "amount": amount,
    }


class QueueTeacher:
    def __init__(self, alias, actions):
        self.alias = alias
        self.actions = list(actions)
        self.messages = []

    async def act(self, messages):
        self.messages.append(messages)
        if self.actions:
            return self.actions.pop(0)
        return _action("wait")


async def test_physical_success_is_required_for_energy_trajectory():
    teacher = QueueTeacher(
        "good",
        [_action("move", x=1), _action("consume", entity_id="entity-a")],
    )
    result = await run_teacher(
        teacher, TeacherTask("energy", "energy_transfer", SimpleWorld(), max_steps=3)
    )
    assert result.success
    assert result.reason == "verified"
    assert len(result.transitions) == 2
    events = result.transitions[-1].result.events
    assert any(event.kind == "energy_transferred" for event in events)
    first_prompt = json.dumps(teacher.messages[0], ensure_ascii=False)
    assert "edible" not in first_prompt
    assert "hazard" not in first_prompt


async def test_unobserved_target_is_rejected_without_advancing_world():
    teacher = QueueTeacher("bad", [_action("consume", entity_id="entity-z")])
    world = SimpleWorld()
    result = await run_teacher(
        teacher, TeacherTask("energy", "energy_transfer", world, max_steps=3)
    )
    assert not result.success
    assert result.transitions == []
    assert "target_not_observed" in result.error
    assert world.observe().tick == 0


async def test_waiting_is_not_reported_as_verified_success():
    result = await run_teacher(
        QueueTeacher("slow", [_action("wait"), _action("wait")]),
        TeacherTask("energy", "energy_transfer", SimpleWorld(), max_steps=2),
    )
    assert not result.success
    assert result.reason == "max_steps_without_verified_goal"


async def test_bakeoff_measures_models_separately(tmp_path: Path):
    task = TeacherTask("energy", "energy_transfer", SimpleWorld(), max_steps=2)
    good = QueueTeacher(
        "good",
        [_action("move", x=1), _action("consume", entity_id="entity-a")],
    )
    bad = QueueTeacher("bad", [_action("wait"), _action("wait")])
    report = await bakeoff([good, bad], (task,))
    assert report["models"]["good"]["success_rate"] == 1.0
    assert report["models"]["bad"]["success_rate"] == 0.0
    assert len(report["results"]) == 2
    successful = [item for item in report["results"] if item["success"]]
    assert len(successful) == 1
    assert successful[0]["alias"] == "good"
    path = tmp_path / "report.json"
    write_report(report, path)
    assert json.loads(path.read_text(encoding="utf-8"))["verified_only"] is True
    assert not path.with_suffix(".json.tmp").exists()


def test_default_tasks_cover_both_resource_and_observation():
    assert {task.objective for task in default_tasks()} == {"energy_transfer", "inspect"}
    extended = extended_tasks()
    assert len(extended) == 6
    assert {task.objective for task in extended} == {"energy_transfer", "inspect", "lift"}
    assert len({task.seed for task in extended}) == len(extended)


def test_parse_action_quantizes_vectors_and_amount():
    world = SimpleWorld()
    frame = world.reset(seed=7, episode_id="quantize-check")
    raw = {
        "verb": "move",
        "direction": {
            "x": 1.9880053962313662,
            "y": -0.0000000001,
            "z": 0.2881986014456976,
        },
        "entity_id": "",
        "amount": 0.9999999999,
    }
    action = parse_action(raw, frame)
    assert action.direction.x == 1.99
    assert action.direction.y == 0.0
    assert math.copysign(1.0, action.direction.y) == 1.0
    assert action.direction.z == 0.29
    assert action.amount == 1.0
