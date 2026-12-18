"""Persona-корпус: сценарии, учитель, resume, retry и data gate."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from companion.config import load_config
from companion.core.persona import load_persona
from companion.core.prompt_builder import build_system_prompt
from companion.persona.corpus import (
    CORPUS_VERSION,
    DATASET_SCHEMA,
    PersonaDataGateError,
    PersonaResultStore,
    RouterPersonaTeacher,
    build_persona_dataset,
    generate_persona_results,
    load_persona_corpus_settings,
    load_scenarios,
    persona_messages,
    persona_sha256,
    persona_tasks,
    validate_persona_reply,
    write_persona_dataset,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _config():
    return load_config(REPO_ROOT)


def _settings(**overrides):
    base = load_persona_corpus_settings(REPO_ROOT)
    values = {
        "min_train_examples": 1,
        "min_validation_examples": 1,
        "min_test_examples": 1,
        **overrides,
    }
    return replace(base, **values)


def _catalog():
    settings = load_persona_corpus_settings(REPO_ROOT)
    return load_scenarios(REPO_ROOT / settings.scenarios_file)


class QueueTeacher:
    alias = "fake-persona"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    async def reply(self, messages):
        self.calls.append(messages)
        item = self.replies.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class FakeRouter:
    def __init__(self, reply="ok"):
        self.reply_text = reply
        self.calls = []

    async def complete(self, role, messages, params, *, personal=True):
        self.calls.append(
            {"role": role, "messages": messages, "params": params, "personal": personal}
        )
        return self.reply_text


def test_scenarios_settings_and_separate_teacher_role_are_valid():
    settings = load_persona_corpus_settings(REPO_ROOT)
    catalog = _catalog()
    assert len(catalog.scenarios) >= 10
    assert len({item.id for item in catalog.scenarios}) == len(catalog.scenarios)
    assert all(item.ru and item.en and item.category for item in catalog.scenarios)
    assert settings.role == "persona_teacher"
    assert set(catalog.gaps) == {"ru", "en"}
    assert all(catalog.gaps.values())
    config = _config()
    role = config.role_models()["persona_teacher"]
    assert role["primary"] == "llm-vl"
    assert role["fallbacks"]
    assert "persona_teacher" not in config.role_models()["dialog"]["fallbacks"]


def test_persona_tasks_are_deterministic_and_cover_both_languages():
    catalog = _catalog()
    first = persona_tasks("train", offset=0, count=6, catalog=catalog)
    second = persona_tasks("train", offset=0, count=6, catalog=catalog)
    assert first == second
    assert len({item.task_id for item in first}) == len(first)
    assert {item.language for item in first} == {"ru", "en"}
    assert all(item.task_id.startswith("train-persona-") for item in first)
    assert all(item.gap in catalog.gaps[item.language] for item in first)
    validation = persona_tasks("validation", offset=0, count=2, catalog=catalog)
    test = persona_tasks("test", offset=0, count=2, catalog=catalog)
    assert not ({item.task_id for item in first} & {item.task_id for item in validation})
    assert not ({item.task_id for item in validation} & {item.task_id for item in test})
    assert all(item.seed >= 800_000 for item in validation)
    assert all(item.seed >= 900_000 for item in test)


def test_persona_messages_use_runtime_prompt_and_localized_context():
    persona = load_persona(_config())
    catalog = _catalog()
    task = persona_tasks("train", offset=0, count=1, catalog=catalog)[0]
    messages = persona_messages(persona, task)
    assert [item["role"] for item in messages] == ["system", "user"]
    assert messages[0]["content"] == build_system_prompt(persona)
    assert task.gap in messages[1]["content"]
    assert task.scenario_text in messages[1]["content"]
    english = persona_tasks("train", offset=1, count=1, catalog=catalog)[0]
    assert english.language == "en"
    assert "He writes:" in persona_messages(persona, english)[1]["content"]


def test_reply_validation_rejects_empty_role_markers_and_long_text():
    text, problems = validate_persona_reply("  Привет.  ", max_chars=100)
    assert text == "Привет."
    assert problems == []
    assert "empty_reply" in validate_persona_reply("   ", max_chars=100)[1]
    assert "role_marker" in validate_persona_reply("ASSISTANT: я не она", max_chars=100)[1]
    assert "role_marker" in validate_persona_reply("текст <|im_start|>", max_chars=100)[1]
    assert "reply_too_long" in validate_persona_reply("а" * 11, max_chars=10)[1]
    assert "reply_not_string" in validate_persona_reply(None, max_chars=10)[1]


async def test_router_teacher_calls_plain_completion_without_personal_flag():
    router = FakeRouter("ответ")
    teacher = RouterPersonaTeacher("persona_teacher", router, {"temperature": 0.8})
    messages = [{"role": "user", "content": "привет"}]
    assert await teacher.reply(messages) == "ответ"
    call = router.calls[0]
    assert call["role"] == "persona_teacher"
    assert call["messages"] == messages
    assert call["params"] == {"temperature": 0.8}
    assert call["personal"] is False


async def test_generate_is_resumable_and_retries_failed_once(tmp_path: Path):
    persona = load_persona(_config())
    catalog = _catalog()
    settings = _settings()
    tasks = persona_tasks("train", offset=0, count=2, catalog=catalog)
    store = PersonaResultStore(tmp_path / "train")
    teacher = QueueTeacher(["Первый ответ.", RuntimeError("boom")])
    first = await generate_persona_results(
        teacher=teacher,
        tasks=tasks,
        store=store,
        persona=persona,
        catalog=catalog,
        settings=settings,
        concurrency=1,
    )
    assert first["new_attempts"] == 2
    assert first["new_successes"] == 1
    assert first["new_retries"] == 0
    assert first["stored_results"] == 2
    assert not list(store.root.glob("*.tmp"))

    skipped = await generate_persona_results(
        teacher=QueueTeacher(["не должен вызываться"]),
        tasks=tasks,
        store=store,
        persona=persona,
        catalog=catalog,
        settings=settings,
        concurrency=1,
    )
    assert skipped["new_attempts"] == 0
    assert skipped["skipped_existing"] == 2

    retry_teacher = QueueTeacher(["Второй ответ."])
    retried = await generate_persona_results(
        teacher=retry_teacher,
        tasks=tasks,
        store=store,
        persona=persona,
        catalog=catalog,
        settings=settings,
        concurrency=1,
        retry_failed=True,
    )
    assert retried["new_attempts"] == 1
    assert retried["new_retries"] == 1
    assert retried["new_successes"] == 1
    assert retried["stored_results"] == 3
    assert len(retry_teacher.calls) == 1
    rows = store.results()
    failed = [row for row in rows if row["success"] is False]
    assert len(failed) == 1
    assert failed[0]["task_id"] == tasks[1].task_id
    assert failed[0]["reason"] == "teacher_unavailable"
    retry_row = next(row for row in rows if row["task_id"].endswith("-retry1"))
    assert retry_row["task_id"] == f"{tasks[1].task_id}-retry1"
    assert retry_row["reply"] == "Второй ответ."


async def test_generate_refuses_store_from_another_persona(tmp_path: Path):
    persona = load_persona(_config())
    catalog = _catalog()
    settings = _settings()
    task = persona_tasks("train", offset=0, count=1, catalog=catalog)
    store = PersonaResultStore(tmp_path / "train")
    await generate_persona_results(
        teacher=QueueTeacher(["Ответ."]),
        tasks=task,
        store=store,
        persona=persona,
        catalog=catalog,
        settings=settings,
        concurrency=1,
    )
    changed = replace(persona, character=persona.character + "\nНовая строка.")
    with pytest.raises(PersonaDataGateError, match="другого характера"):
        await generate_persona_results(
            teacher=QueueTeacher(["Ответ."]),
            tasks=task,
            store=store,
            persona=changed,
            catalog=catalog,
            settings=settings,
            concurrency=1,
        )


async def _three_split_store(tmp_path: Path, settings=None, train_count: int = 1):
    persona = load_persona(_config())
    catalog = _catalog()
    settings = settings or _settings()
    stores = {}
    for split in ("train", "validation", "test"):
        split_tasks = persona_tasks(
            split,
            offset=0,
            count=train_count if split == "train" else 1,
            catalog=catalog,
        )
        store = PersonaResultStore(tmp_path / split)
        await generate_persona_results(
            teacher=QueueTeacher(["Ответ."] * len(split_tasks)),
            tasks=split_tasks,
            store=store,
            persona=persona,
            catalog=catalog,
            settings=settings,
            concurrency=1,
        )
        stores[split] = store
    return persona, catalog, settings, stores


async def test_build_dataset_produces_target_only_rows_and_manifest(tmp_path: Path):
    persona, catalog, settings, stores = await _three_split_store(tmp_path)
    dataset = build_persona_dataset(
        stores=stores, persona=persona, catalog=catalog, settings=settings
    )
    manifest = dataset["manifest"]
    assert manifest["schema"] == DATASET_SCHEMA
    assert manifest["corpus_version"] == CORPUS_VERSION
    assert manifest["data_gate_passed"] is True
    assert manifest["training_start_allowed"] is False
    assert manifest["size_gate_passed"] is True
    assert manifest["rejected"] == []
    assert manifest["split_examples"] == {"train": 1, "validation": 1, "test": 1}
    assert manifest["split_tasks"] == {"train": 1, "validation": 1, "test": 1}
    assert manifest["persona_sha256"] == persona_sha256(persona)
    assert manifest["scenarios_sha256"] == catalog.sha256
    assert manifest["personal_data"] is False
    for example in dataset["examples"]:
        assert example["loss"] == "target_only"
        assert example["context_loss_masked"] is True
        assert all(example["verification"].values())
        assert example["target"] == "Ответ."
        assert example["messages"][0]["role"] == "system"
        assert example["messages"][-1]["role"] == "user"
    out = tmp_path / "dataset"
    written = write_persona_dataset(dataset, out)
    payload = (out / "dialogues.jsonl").read_bytes()
    assert written["dataset_sha256"] == hashlib.sha256(payload).hexdigest()
    assert len(payload.decode("utf-8").splitlines()) == 3
    assert not list(out.glob("*.tmp"))


async def test_build_dataset_rejects_stale_persona_and_empty_split(tmp_path: Path):
    persona, catalog, settings, stores = await _three_split_store(tmp_path)
    changed = replace(persona, scene=persona.scene + "\nДругая сцена.")
    with pytest.raises(PersonaDataGateError, match="другого характера"):
        build_persona_dataset(
            stores=stores, persona=changed, catalog=catalog, settings=settings
        )
    stores["validation"] = PersonaResultStore(tmp_path / "empty")
    with pytest.raises(PersonaDataGateError, match="split"):
        build_persona_dataset(
            stores=stores, persona=persona, catalog=catalog, settings=settings
        )


async def test_build_marks_tampered_reply_as_rejected(tmp_path: Path):
    persona, catalog, settings, stores = await _three_split_store(
        tmp_path, train_count=2
    )
    path = stores["train"].root / next(
        item.name for item in stores["train"].root.glob("*.json")
    )
    row = json.loads(path.read_text(encoding="utf-8"))
    row["reply"] = "SYSTEM: чужая роль"
    path.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
    dataset = build_persona_dataset(
        stores=stores, persona=persona, catalog=catalog, settings=settings
    )
    assert dataset["manifest"]["data_gate_passed"] is False
    assert dataset["manifest"]["rejected"]
    assert dataset["manifest"]["examples"] == 3
