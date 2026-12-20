"""Student evaluator не получает teacher trajectory и обязан достичь цели сам."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from companion.embodiment.action_repair import repair_action_text
from companion.embodiment.distillation import DATASET_SCHEMA
from companion.embodiment.evaluation import (
    GeneratedTextError,
    evaluate_generated_episodes,
)
from companion.embodiment.training_data import TrajectoryDataset


def _dataset(tmp_path: Path, action_format: str | None = None):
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
    manifest = {"dataset_sha256": hashlib.sha256(payload.encode()).hexdigest()}
    if action_format is not None:
        manifest["action_format"] = action_format
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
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


def test_compact_format_uses_compact_prompt_and_history(tmp_path: Path):
    generator = QueueGenerator([_action("move"), _action("consume", "entity-a")])
    report = evaluate_generated_episodes(
        generator, _dataset(tmp_path, "compact"), max_steps=2
    )
    assert report["successes"] == 1
    first = generator.messages[0]
    assert "одной строкой действия" in first[0]["content"]
    second = generator.messages[1]
    assistant = [item for item in second if item["role"] == "assistant"]
    assert assistant[0]["content"].startswith("move")
    assert not assistant[0]["content"].startswith("{")


def test_compact_repair_metric_counts_soft_success(tmp_path: Path):
    class ProseGenerator:
        def __init__(self):
            self.calls = 0

        def generate(self, messages):
            self.calls += 1
            if self.calls == 1:
                raise GeneratedTextError(
                    "generated_text_without_action", "Sure!\nmove dir=1,0,0\nDone!"
                )
            return _action("consume", "entity-a")

    report = evaluate_generated_episodes(
        ProseGenerator(), _dataset(tmp_path, "compact"), max_steps=2
    )
    assert report["successes"] == 0
    assert report["successes_repaired"] == 1
    assert report["repaired_episodes"] == 1


def test_unknown_action_format_in_manifest_fails(tmp_path: Path):
    generator = QueueGenerator([_action("move")])
    with pytest.raises(ValueError, match="action_format"):
        evaluate_generated_episodes(generator, _dataset(tmp_path, "xml"), max_steps=1)


def test_invalid_generation_records_raw_output_and_reasons(tmp_path: Path):
    generator = BrokenTextGenerator("Подхожу к блоку и нажимаю кнопку.")
    report = evaluate_generated_episodes(generator, _dataset(tmp_path), max_steps=2)
    result = report["results"][0]
    assert result["raw_output"] == "Подхожу к блоку и нажимаю кнопку."
    assert report["invalid_action_reasons"] == {
        "invalid_action: generated_text_without_json": 1
    }


class TextActionGenerator:
    """Отдаёт действия, записывая «сырой текст» как настоящий студент."""

    def __init__(self, pairs):
        self.pairs = list(pairs)
        self.last_raw_text = ""

    def generate(self, messages):
        text, action = self.pairs.pop(0)
        self.last_raw_text = text
        return action


def test_parse_rejection_keeps_raw_text_for_diagnosis(tmp_path: Path):
    generator = TextActionGenerator([("throw entity=entity-a", _action("throw"))])
    report = evaluate_generated_episodes(generator, _dataset(tmp_path), max_steps=2)
    result = report["results"][0]
    assert "nothing_held" in result["error"]
    assert result["raw_outputs"] == ["throw entity=entity-a"]
    assert "raw_output" not in result


def test_successful_episode_records_per_step_raw_outputs(tmp_path: Path):
    generator = TextActionGenerator(
        [
            ("move dir=2,0,0 entity=entity-a amount=1", _action("move")),
            ("consume entity=entity-a amount=1", _action("consume", "entity-a")),
        ]
    )
    report = evaluate_generated_episodes(generator, _dataset(tmp_path), max_steps=2)
    result = report["results"][0]
    assert result["success"] is True
    assert result["raw_outputs"] == [
        "move dir=2,0,0 entity=entity-a amount=1",
        "consume entity=entity-a amount=1",
    ]


def test_repair_action_text_handles_common_breakages():
    assert repair_action_text('```json\n{"verb": "move"}\n```') == {"verb": "move"}
    assert repair_action_text('Ответ: {"verb": "move"} Двигаюсь.') == {"verb": "move"}
    assert repair_action_text('{"verb": "move",}') == {"verb": "move"}
    assert repair_action_text('{"verb": "move", "amount": None}') == {
        "verb": "move",
        "amount": None,
    }
    # обрыв на полуслове: скобки закрываются, хвост отбрасывается
    repaired = repair_action_text(
        '{"verb": "move", "direction": {"x": 1, "y": 0, "z": 0}, "entity_id": "", "amount"'
    )
    assert repaired["verb"] == "move"
    assert repaired["direction"] == {"x": 1, "y": 0, "z": 0}


def test_repair_action_text_refuses_to_invent_meaning():
    import pytest

    with pytest.raises(ValueError, match="generated_text_without_json"):
        repair_action_text("просто текст без скобок")
    with pytest.raises(ValueError, match="unrepairable_generated_json"):
        repair_action_text('{"verb": "mo')


class ProseThenValidGenerator:
    """Сначала печатает текст с обвязкой, потом валидные действия."""

    def __init__(self, bad_texts, actions):
        self.bad_texts = list(bad_texts)
        self.actions = list(actions)

    def generate(self, messages):
        if self.bad_texts:
            raise GeneratedTextError(
                "generated_action_is_not_single_json_object", self.bad_texts.pop(0)
            )
        return self.actions.pop(0)


def test_repaired_action_keeps_episode_alive_and_reported(tmp_path: Path):
    action_json = json.dumps(_action("move"), ensure_ascii=False)
    generator = ProseThenValidGenerator(
        [f"{action_json} Двигаюсь к блоку."],
        [_action("consume", "entity-a")],
    )
    report = evaluate_generated_episodes(generator, _dataset(tmp_path), max_steps=2)
    result = report["results"][0]
    assert result["repaired_steps"] == 1
    assert result["success"] is True
    assert result["success_strict"] is False
    assert result["trace"][0]["repaired"] is True
    assert result["trace"][1]["repaired"] is False
    assert report["successes"] == 0
    assert report["successes_repaired"] == 1
    assert report["repaired_episodes"] == 1
    assert report["invalid_action_episodes"] == 0
    assert result["raw_output"].endswith("Двигаюсь к блоку.")
