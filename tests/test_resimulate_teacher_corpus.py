"""Ре-симуляция corpora: решения teacher'а сохраняются, действия квантуются, цель проверяется миром."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from companion.embodiment import SimpleWorld
from companion.embodiment.contracts import BodyAction, Vec3
from companion.embodiment.teacher import TeacherTransition

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def script():
    path = REPO_ROOT / "scripts" / "resimulate_teacher_corpus.py"
    spec = importlib.util.spec_from_file_location("resimulate_teacher_corpus", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _messy_result() -> dict:
    """Успешный energy_transfer эпизод с 'грязными' float'ами в действиях."""
    world = SimpleWorld()
    frame = world.reset(seed=7, episode_id="resim-test")
    transitions = []
    for action in (
        BodyAction("move", Vec3(1.0000000000001, 0.0, 0.0), "", 0.0),
        BodyAction("consume", Vec3(0.0, 0.0, 0.0), "entity-a", 0.0),
    ):
        result = world.step(action)
        transitions.append(TeacherTransition(frame, action, result))
        frame = result.observation
    return {
        "alias": "llm-vl",
        "task_id": "resim-test",
        "objective": "energy_transfer",
        "success": True,
        "reason": "verified",
        "latency_ms": 123.0,
        "error": "",
        "seed": 7,
        "world_id": "simple-3d-v1",
        "language": "ru",
        "world_recipe": "simple-3d-default-v1",
        "transitions": [item.to_dict() for item in transitions],
    }


def test_resimulation_quantizes_actions_and_keeps_goal(script):
    raw = _messy_result()
    new = script.resimulate_result(raw)
    assert new["success"] is True
    assert new["reason"] == "verified"
    first_action = new["transitions"][0]["action"]
    assert first_action["direction"]["x"] == 1.0
    assert "1.0000000000001" not in json.dumps(new)
    # Метаданные решения teacher'а сохранены
    assert new["alias"] == "llm-vl"
    assert new["seed"] == 7
    assert new["objective"] == "energy_transfer"


def test_failed_episode_passes_through_unchanged(script):
    raw = _messy_result()
    raw["success"] = False
    raw["reason"] = "max_steps_without_verified_goal"
    assert script.resimulate_result(raw) is raw


def test_resimulation_rejects_wrong_initial_observation(script):
    raw = _messy_result()
    # Другой seed — другая стартовая расстановка, наблюдение не сойдётся
    raw["seed"] = 8
    with pytest.raises(ValueError, match="initial_observation_mismatch"):
        script.resimulate_result(raw)