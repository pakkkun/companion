"""Student evaluator не получает teacher trajectory и обязан достичь цели сам."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from companion.embodiment.distillation import DATASET_SCHEMA
from companion.embodiment.evaluation import GeneratedTextError, evaluate_generated_episodes
from companion.embodiment.training_data import TrajectoryDataset


def _dataset(tmp_path: Path):
    example = {
        "schema": DATASET_SCHEMA,
        "example_id": "test-0",
        "episode_id": "held-out-energy",
        "split": "test",
        "step": 0,
        "objective": "energy_transfer",
        "seed": 7,
        "world_id": "simple-3d-v1",
        "messages": [],
        "target": "{}",
    }
    payload = json.dumps(example) + "\n"
    (tmp_path / "trajectories.jsonl").write_bytes(payload.encode())
    (tmp_path / "manifest.json").write_text(
        json.dumps({"dataset_sha256": hashlib.sha256(payload.encode()).hexdigest()}),
        encoding="utf-8",
    )
    return TrajectoryDataset(tmp_path, "test")


def _action(verb, entity_id=""):
    return {
        "verb": verb,
        "direction": {"x": 1 if verb == "move" else 0, "y": 0, "z": 0},
        "entity_id": entity_id,
        "amount": 0,
    }


class QueueGenerator:
    def __init__(self, actions):
        self.actions = list(actions)
        self.messages = []

    def generate(self, messages):
        self.messages.append(messages)
        return self.actions.pop(0)


def test_generated_actions_are_executed_without_teacher_history(tmp_path: Path):
    generator = QueueGenerator([_action("move"), _action("consume", "entity-a")])
    report = evaluate_generated_episodes(generator, _dataset(tmp_path), max_steps=2)
    assert report["successes"] == 1
    assert report["success_rate"] == 1.0
    assert report["teacher_history_supplied"] is False
    assert len(generator.messages[0]) == 2
    assert len(generator.messages[1]) == 4
    assert report["results"][0]["trace"][-1]["events"][0]["kind"] == "energy_transferred"


def test_invalid_generated_action_is_not_counted_as_success(tmp_path: Path):
    generator = QueueGenerator([{}])
    report = evaluate_generated_episodes(generator, _dataset(tmp_path), max_steps=2)
    assert report["successes"] == 0
    assert report["invalid_action_episodes"] == 1
    assert "invalid_action_fields" in report["results"][0]["error"]
    assert report["results"][0]["steps"] == 0


class BrokenTextGenerator:
    """Генератор, который «печатает» не JSON — как настоящий студент на инвалидном действии."""

    def __init__(self, raw_text: str):
        self.raw_text = raw_text

    def generate(self, messages):
        raise GeneratedTextError("generated_text_without_json", self.raw_text)


def test_invalid_generation_records_raw_output_and_reasons(tmp_path: Path):
    generator = BrokenTextGenerator("Подхожу к блоку и нажимаю кнопку.")
    report = evaluate_generated_episodes(generator, _dataset(tmp_path), max_steps=2)
    result = report["results"][0]
    assert result["raw_output"] == "Подхожу к блоку и нажимаю кнопку."
    assert report["invalid_action_reasons"] == {
        "invalid_action: generated_text_without_json": 1
    }
