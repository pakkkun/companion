"""RU/EN curriculum, multi-step goals и atomic resume teacher generation."""

from __future__ import annotations

import json
from pathlib import Path

from companion.embodiment import SimpleWorld
from companion.embodiment.corpus import (
    CURRICULUM_V3,
    CURRICULUM_VERSION,
    ResultStore,
    curriculum_tasks,
    curriculum_world,
    curriculum_world_v3,
    generate_results,
)
from companion.embodiment.distillation import replay_teacher_result
from companion.embodiment.teacher import TeacherTask, run_teacher


def _raw(verb, entity_id=""):
    return {
        "verb": verb,
        "direction": {"x": 1 if verb in {"move", "throw"} else 0, "y": 0, "z": 0},
        "entity_id": entity_id,
        "amount": 0,
    }


class QueueTeacher:
    alias = "queue"

    def __init__(self, actions):
        self.actions = list(actions)
        self.messages = []

    async def act(self, messages):
        self.messages.append(messages)
        return self.actions.pop(0)


async def test_english_drop_goal_requires_real_lift_then_drop():
    teacher = QueueTeacher([_raw("move"), _raw("lift", "entity-a"), _raw("drop")])
    result = await run_teacher(
        teacher,
        TeacherTask(
            "english-drop",
            "drop",
            SimpleWorld(),
            seed=0,
            max_steps=4,
            language="en",
        ),
    )
    assert result.success
    assert result.language == "en"
    assert result.to_dict()["language"] == "en"
    assert len(result.transitions) == 3
    assert result.transitions[-1].result.events[0].kind == "dropped"
    first_user = teacher.messages[0][-1]["content"]
    assert "First lift an object" in first_user
    assert teacher.messages[0][0]["content"].startswith("Choose one embodied action")


async def test_throw_goal_is_verified_by_thrown_event():
    teacher = QueueTeacher([_raw("move"), _raw("lift", "entity-a"), _raw("throw")])
    result = await run_teacher(
        teacher,
        TeacherTask("throw", "throw", SimpleWorld(), seed=0, max_steps=4, language="en"),
    )
    assert result.success
    assert result.transitions[-1].result.events[0].kind == "thrown"


def test_curriculum_is_bilingual_varied_and_split_disjoint():
    train = curriculum_tasks("train", offset=0, count=10)
    validation = curriculum_tasks("validation", offset=0, count=10)
    assert {task.objective for task in train} == {
        "energy_transfer",
        "inspect",
        "lift",
        "drop",
        "throw",
    }
    assert {task.language for task in train} == {"ru", "en"}
    assert len({task.task_id for task in train + validation}) == 20
    assert not {task.seed for task in train} & {task.seed for task in validation}
    assert train[0].world.snapshot()["objects"] != train[1].world.snapshot()["objects"]


async def test_result_store_resumes_without_repeating_teacher(tmp_path: Path):
    task = TeacherTask("resume", "inspect", SimpleWorld(), seed=0, max_steps=2)
    teacher = QueueTeacher([_raw("move"), _raw("inspect", "entity-a")])
    store = ResultStore(tmp_path)
    first = await generate_results(
        teacher=teacher, tasks=(task,), store=store, concurrency=1
    )
    assert first["new_successes"] == 1
    second = await generate_results(
        teacher=teacher, tasks=(task,), store=store, concurrency=1
    )
    assert second["new_attempts"] == 0
    assert second["skipped_existing"] == 1
    assert second["stored_results"] == 1
    assert len(store.results()) == 1


class AdaptiveTeacher:
    alias = "adaptive"

    async def act(self, messages):
        observation = json.loads(messages[-1]["content"])["observation"]
        if not observation["visible"]:
            return {**_raw("turn"), "amount": 1.0}
        entity = observation["visible"][0]
        if entity["distance"] > 1.4:
            relative = entity["relative"]
            length = max(entity["distance"], 0.001)
            return {
                **_raw("move"),
                "direction": {
                    "x": relative["x"] / length,
                    "y": relative["y"] / length,
                    "z": 0,
                },
            }
        return _raw("inspect", entity["entity_id"])


async def test_curriculum_recipe_replays_with_and_without_legacy_field():
    seed = 100001
    result = await run_teacher(
        AdaptiveTeacher(),
        TeacherTask(
            "curriculum-inspect",
            "inspect",
            curriculum_world(seed),
            seed=seed,
            max_steps=8,
            language="en",
            world_recipe=CURRICULUM_VERSION,
        ),
    )
    assert result.success
    raw = result.to_dict()
    replayed = replay_teacher_result(raw)
    assert replayed["world_recipe"] == CURRICULUM_VERSION
    del raw["world_recipe"]
    legacy = replay_teacher_result(raw)
    assert legacy["world_recipe"] == CURRICULUM_VERSION


def test_v3_resource_is_visible_without_revealing_edibility():
    for seed in (100000, 100005, 500000, 600005):
        observation = curriculum_world_v3(seed).reset(seed=seed)
        resource = next(item for item in observation.visible if item.entity_id == "entity-a")
        raw_resource = next(
            item for item in observation.to_dict()["visible"] if item["entity_id"] == "entity-a"
        )
        assert "edible" not in raw_resource
        assert resource.kind == "cyan_prism"
    tasks = curriculum_tasks("train", offset=0, count=2, recipe=CURRICULUM_V3)
    assert all(task.world_recipe == CURRICULUM_V3 for task in tasks)
    assert all("-v3-" in task.task_id for task in tasks)


async def test_v3_recipe_is_replayable():
    seed = 100001
    result = await run_teacher(
        AdaptiveTeacher(),
        TeacherTask(
            "v3-inspect",
            "inspect",
            curriculum_world_v3(seed),
            seed=seed,
            max_steps=8,
            language="en",
            world_recipe=CURRICULUM_V3,
        ),
    )
    assert result.success
    assert replay_teacher_result(result.to_dict())["world_recipe"] == CURRICULUM_V3


async def test_failed_episode_retry_preserves_original_failure(tmp_path: Path):
    task = TeacherTask("retry", "inspect", SimpleWorld(), seed=0, max_steps=2)
    teacher = QueueTeacher([{}, _raw("move"), _raw("inspect", "entity-a")])
    store = ResultStore(tmp_path)
    first = await generate_results(
        teacher=teacher, tasks=(task,), store=store, concurrency=1
    )
    assert first["new_successes"] == 0
    second = await generate_results(
        teacher=teacher, tasks=(task,), store=store, concurrency=1, retry_failed=True
    )
    assert second["new_retries"] == 1
    assert second["new_successes"] == 1
    assert second["stored_results"] == 2
    rows = store.results()
    assert sum(row["success"] for row in rows) == 1
    assert any(row["task_id"].endswith("-retry1") for row in rows)
    third = await generate_results(
        teacher=teacher, tasks=(task,), store=store, concurrency=1, retry_failed=True
    )
    assert third["new_attempts"] == 0
