"""Data gate допускает только физически воспроизведённые sequence targets."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from companion.embodiment import SimpleWorld
from companion.embodiment.action_format import parse_action_text
from companion.embodiment.distillation import (
    DataGateError,
    build_dataset,
    replay_teacher_result,
    write_dataset,
)
from companion.embodiment.teacher import TeacherTask, bakeoff


def _action(verb, entity_id="", x=0.0):
    return {
        "verb": verb,
        "direction": {"x": x, "y": 0.0, "z": 0.0},
        "entity_id": entity_id,
        "amount": 0.0,
    }


class QueueTeacher:
    alias = "good"

    def __init__(self):
        self.actions = [
            _action("move", x=1),
            _action("consume", "entity-a"),
            _action("move", x=1),
            _action("inspect", "entity-a"),
            _action("move", x=1),
            _action("lift", "entity-a"),
        ]

    async def act(self, messages):
        return self.actions.pop(0)


async def _report():
    tasks = (
        TeacherTask("energy", "energy_transfer", SimpleWorld(), seed=7),
        TeacherTask("inspect", "inspect", SimpleWorld(), seed=11, language="en"),
        TeacherTask("lift", "lift", SimpleWorld(), seed=13),
    )
    report = await bakeoff([QueueTeacher()], tasks)
    report["provenance"] = {
        "source": "simple-3d-v1",
        "personal_data": False,
        "native_vision_evaluated": False,
        "acceptance": "physical_goal_only",
    }
    return report


def _holdouts():
    return {
        "validation_episodes": {"teacher-inspect-good"},
        "test_episodes": {"teacher-lift-good"},
    }


async def test_replay_exports_accepted_targets_with_episode_disjoint_splits():
    dataset = build_dataset(await _report(), **_holdouts())
    examples = dataset["examples"]
    assert len(examples) == 6
    assert dataset["manifest"]["data_gate_passed"] is True
    assert dataset["manifest"]["training_start_allowed"] is False
    assert dataset["manifest"]["split_episodes"] == {
        "train": 1,
        "validation": 1,
        "test": 1,
    }
    assert dataset["manifest"]["split_examples"] == {
        "train": 2,
        "validation": 2,
        "test": 2,
    }
    assert dataset["manifest"]["languages"] == {"ru": 4, "en": 2}
    english = next(item for item in examples if item["language"] == "en")
    assert english["messages"][0]["content"].startswith("Choose one embodied action")
    episode_splits = {}
    for example in examples:
        episode = example["episode_id"]
        assert episode_splits.setdefault(episode, example["split"]) == example["split"]
        assert example["verification"]["physical_replay"] is True
        assert example["context_loss_masked"] is True
        assert json.loads(example["target"])["verb"] in {"consume", "inspect", "lift", "move"}
    second = next(item for item in examples if item["step"] == 1)
    assert [message["role"] for message in second["messages"]] == [
        "system",
        "assistant",
        "user",
        "user",
    ]
    current = json.loads(second["messages"][-1]["content"])
    assert current["observation"]["tick"] == 1


async def test_build_dataset_compact_format_targets():
    dataset = build_dataset(await _report(), **_holdouts(), action_format="compact")
    assert dataset["manifest"]["action_format"] == "compact"
    examples = dataset["examples"]
    assert examples
    for example in examples:
        parsed = parse_action_text(example["target"])
        assert parsed["verb"] in {"consume", "inspect", "lift", "move"}
        assert not example["target"].startswith("{")
    second = next(item for item in examples if item["step"] == 1)
    assistant = second["messages"][1]
    assert assistant["role"] == "assistant"
    assert assistant["content"].split()[0] in {"consume", "inspect", "lift", "move"}
    assert not assistant["content"].startswith("{")


async def test_build_dataset_rejects_unknown_action_format():
    with pytest.raises(DataGateError, match="action_format"):
        build_dataset(await _report(), **_holdouts(), action_format="xml")


async def test_duplicate_report_rows_are_deduplicated(tmp_path: Path):
    report = await _report()
    report["results"].append(copy.deepcopy(report["results"][0]))
    dataset = build_dataset(report, **_holdouts())
    assert len(dataset["examples"]) == 6
    assert dataset["manifest"]["duplicates"] == 1
    source = tmp_path / "report.json"
    source.write_text(json.dumps(report), encoding="utf-8")
    manifest = write_dataset(dataset, tmp_path / "out", source_report=source)
    payload = (tmp_path / "out" / "trajectories.jsonl").read_bytes()
    assert manifest["dataset_sha256"] == hashlib.sha256(payload).hexdigest()
    assert manifest["source_report_sha256"] == hashlib.sha256(
        source.read_bytes()
    ).hexdigest()
    assert len(payload.decode("utf-8").splitlines()) == 6
    assert not (tmp_path / "out" / "trajectories.jsonl.tmp").exists()
    assert not (tmp_path / "out" / "manifest.json.tmp").exists()


async def test_tampered_physical_outcome_is_rejected():
    report = await _report()
    tampered = copy.deepcopy(report["results"][0])
    tampered["transitions"][-1]["result"]["after"]["energy"] += 0.1
    with pytest.raises(DataGateError, match="physical_result_mismatch"):
        replay_teacher_result(tampered)


async def test_success_flag_cannot_replace_the_goal_event():
    report = await _report()
    fake = copy.deepcopy(report["results"][0])
    fake["transitions"][-1]["result"]["events"] = []
    with pytest.raises(DataGateError, match="physical_result_mismatch"):
        replay_teacher_result(fake)


async def test_replayed_actions_must_reproduce_the_declared_goal():
    report = await _report()
    wrong_goal = copy.deepcopy(report["results"][0])
    wrong_goal["objective"] = "lift"
    with pytest.raises(DataGateError, match="physical_goal_not_reproduced"):
        replay_teacher_result(wrong_goal)


async def test_missing_seed_and_unknown_holdout_fail_closed():
    report = await _report()
    missing_seed = copy.deepcopy(report["results"][0])
    del missing_seed["seed"]
    with pytest.raises(DataGateError, match="seed"):
        replay_teacher_result(missing_seed)
    holdouts = _holdouts()
    holdouts["test_episodes"] = {"unknown-episode"}
    with pytest.raises(DataGateError, match="holdout"):
        build_dataset(report, **holdouts)


async def test_invalid_provenance_and_overlapping_splits_fail_closed():
    report = await _report()
    report["provenance"]["personal_data"] = True
    with pytest.raises(DataGateError, match="provenance"):
        build_dataset(report, **_holdouts())
    report = await _report()
    holdouts = _holdouts()
    holdouts["validation_episodes"] = set(holdouts["test_episodes"])
    with pytest.raises(DataGateError, match="пересекаются"):
        build_dataset(report, **holdouts)
