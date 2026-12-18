"""Persona-корпус: отдельный учитель, возобновляемая генерация и data gate.

Это не продолжение embodiment-корпуса. Здесь нет физического replay: характер
нельзя проверить симуляцией, поэтому механический gate проверяет только
происхождение, структуру и формат ответа, а смысл проходит через ручной
стратифицированный аудит.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import re
import time
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol

import yaml

from ..core.persona import Persona
from ..core.prompt_builder import build_system_prompt

CORPUS_VERSION = "persona-corpus-v1"
RESULT_SCHEMA = "persona-teacher-result-v1"
DATASET_SCHEMA = "persona-dialogue-v1"
SCENARIO_SCHEMA = "persona-scenarios-v1"
SPLITS = ("train", "validation", "test")
_LANGUAGES = ("ru", "en")
_SPLIT_SEEDS = {"train": 700_000, "validation": 800_000, "test": 900_000}
_VERIFICATION_FLAGS = ("teacher_ok", "non_empty", "within_length", "role_clean")
_ROLE_MARKER = re.compile(r"(?im)^\s*(system|user|assistant)\s*:")
_SPECIAL_TOKEN = re.compile(r"<\|[^|>]+\|>")


class PersonaDataGateError(ValueError):
    """Persona-датасет нельзя считать пригодным для обучения."""


@dataclass(frozen=True)
class PersonaCorpusSettings:
    role: str
    scenarios_file: str
    min_train_examples: int
    min_validation_examples: int
    min_test_examples: int
    max_reply_chars: int
    temperature: float
    max_output_tokens: int

    def request_params(self) -> dict[str, Any]:
        return {
            "temperature": self.temperature,
            "max_output_tokens": self.max_output_tokens,
        }

    def minimums(self) -> dict[str, int]:
        return {
            "train": self.min_train_examples,
            "validation": self.min_validation_examples,
            "test": self.min_test_examples,
        }


def load_persona_corpus_settings(root: Path) -> PersonaCorpusSettings:
    """Прочитать отдельный конфиг persona-корпуса, не смешивая его с config.yaml."""
    root = Path(root)
    path = root / "persona_corpus.yaml"
    if not path.is_file():
        raise PersonaDataGateError("persona_corpus.yaml не найден")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise PersonaDataGateError(f"persona_corpus.yaml повреждён: {exc}") from exc
    if not isinstance(raw, dict):
        raise PersonaDataGateError("persona_corpus.yaml должен быть объектом")
    if raw.get("version") != 1:
        raise PersonaDataGateError("persona_corpus.yaml: поддерживается только version: 1")
    settings = PersonaCorpusSettings(
        role=str(raw.get("role") or "").strip(),
        scenarios_file=str(raw.get("scenarios_file") or "").strip(),
        min_train_examples=_positive_int(raw, "min_train_examples"),
        min_validation_examples=_positive_int(raw, "min_validation_examples"),
        min_test_examples=_positive_int(raw, "min_test_examples"),
        max_reply_chars=_positive_int(raw, "max_reply_chars"),
        temperature=_temperature(raw),
        max_output_tokens=_positive_int(raw, "max_output_tokens"),
    )
    if not settings.role:
        raise PersonaDataGateError("persona_corpus.yaml: role не задан")
    if not settings.scenarios_file:
        raise PersonaDataGateError("persona_corpus.yaml: scenarios_file не задан")
    scenarios_path = (root / settings.scenarios_file).resolve()
    try:
        scenarios_path.relative_to(root.resolve())
    except ValueError as exc:
        raise PersonaDataGateError("scenarios_file выходит за пределы репозитория") from exc
    return settings


def _positive_int(raw: dict[str, Any], key: str) -> int:
    value = raw.get(key)
    if type(value) is not int or value < 1:
        raise PersonaDataGateError(f"persona_corpus.yaml: {key} должен быть целым >= 1")
    return value


def _temperature(raw: dict[str, Any]) -> float:
    value = raw.get("temperature")
    if type(value) not in {int, float} or not 0.0 <= float(value) <= 2.0:
        raise PersonaDataGateError("persona_corpus.yaml: temperature должен быть в [0, 2]")
    return float(value)


@dataclass(frozen=True)
class Scenario:
    id: str
    category: str
    ru: str
    en: str

    def text(self, language: str) -> str:
        if language == "ru":
            return self.ru
        if language == "en":
            return self.en
        raise PersonaDataGateError(f"неизвестный язык сценария: {language}")


@dataclass(frozen=True)
class ScenarioCatalog:
    scenarios: tuple[Scenario, ...]
    gaps: dict[str, tuple[str, ...]]
    sha256: str

    def scenario(self, scenario_id: str) -> Scenario:
        for item in self.scenarios:
            if item.id == scenario_id:
                return item
        raise PersonaDataGateError(f"сценарий не найден: {scenario_id}")


def load_scenarios(path: Path) -> ScenarioCatalog:
    """Загрузить нейтральные ситуации для корпуса и зафиксировать их SHA256."""
    path = Path(path)
    try:
        payload = path.read_bytes()
        raw = json.loads(payload.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PersonaDataGateError(f"сценарии persona-корпуса повреждены: {exc}") from exc
    if not isinstance(raw, dict) or raw.get("schema") != SCENARIO_SCHEMA:
        raise PersonaDataGateError("неподдерживаемая schema сценариев")
    gaps_raw = raw.get("gaps")
    if not isinstance(gaps_raw, dict):
        raise PersonaDataGateError("в сценариях нет gaps")
    gaps: dict[str, tuple[str, ...]] = {}
    for language in _LANGUAGES:
        values = gaps_raw.get(language)
        if (
            not isinstance(values, list)
            or not values
            or any(not isinstance(item, str) or not item.strip() for item in values)
        ):
            raise PersonaDataGateError(f"gaps[{language}] должен быть непустым списком строк")
        gaps[language] = tuple(item.strip() for item in values)
    rows = raw.get("scenarios")
    if not isinstance(rows, list) or not rows:
        raise PersonaDataGateError("в сценариях нет scenarios")
    scenarios: list[Scenario] = []
    seen_ids: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            raise PersonaDataGateError("сценарий должен быть объектом")
        scenario_id = str(row.get("id") or "").strip()
        category = str(row.get("category") or "").strip()
        ru = str(row.get("ru") or "").strip()
        en = str(row.get("en") or "").strip()
        if not scenario_id or not category or not ru or not en:
            raise PersonaDataGateError("у сценария должны быть id, category, ru и en")
        if scenario_id in seen_ids:
            raise PersonaDataGateError(f"дублирующийся scenario id: {scenario_id}")
        seen_ids.add(scenario_id)
        scenarios.append(Scenario(scenario_id, category, ru, en))
    return ScenarioCatalog(
        scenarios=tuple(scenarios),
        gaps=gaps,
        sha256=hashlib.sha256(payload).hexdigest(),
    )


@dataclass(frozen=True)
class PersonaTask:
    task_id: str
    split: str
    scenario_id: str
    category: str
    language: str
    seed: int
    gap: str
    scenario_text: str


def persona_tasks(
    split: str, *, offset: int, count: int, catalog: ScenarioCatalog
) -> tuple[PersonaTask, ...]:
    """Детерминированно собрать задачи: пары RU/EN на каждый сценарий."""
    if split not in _SPLIT_SEEDS:
        raise PersonaDataGateError("split должен быть train/validation/test")
    if offset < 0 or count < 1:
        raise PersonaDataGateError("offset/count некорректны")
    tasks: list[PersonaTask] = []
    for index in range(offset, offset + count):
        seed = _SPLIT_SEEDS[split] + index
        scenario = catalog.scenarios[(index // 2) % len(catalog.scenarios)]
        language = _LANGUAGES[index % 2]
        rng = random.Random(seed)
        gap_options = catalog.gaps[language]
        gap = gap_options[rng.randrange(len(gap_options))]
        tasks.append(
            PersonaTask(
                task_id=f"{split}-persona-{index:06d}-{scenario.id}-{language}",
                split=split,
                scenario_id=scenario.id,
                category=scenario.category,
                language=language,
                seed=seed,
                gap=gap,
                scenario_text=scenario.text(language),
            )
        )
    return tuple(tasks)


def _canonical(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def persona_sha256(persona: Persona) -> str:
    """Отпечаток личности: корпус нельзя смешивать после правки характера."""
    payload = _canonical(
        {
            "name": persona.name,
            "instructions": persona.instructions,
            "character": persona.character,
            "scene": persona.scene,
            "examples": persona.examples,
        }
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _user_message(task: PersonaTask) -> str:
    if task.language == "ru":
        return f"{task.gap}\nОн пишет: «{task.scenario_text}»"
    return f'{task.gap}\nHe writes: "{task.scenario_text}"'


def persona_messages(persona: Persona, task: PersonaTask) -> list[dict[str, str]]:
    """Те же system-инструкции, что видит студент в живом диалоге, плюс ситуация."""
    return [
        {"role": "system", "content": build_system_prompt(persona)},
        {"role": "user", "content": _user_message(task)},
    ]


def validate_persona_reply(reply: Any, *, max_chars: int) -> tuple[str, list[str]]:
    if not isinstance(reply, str):
        return "", ["reply_not_string"]
    text = reply.strip()
    problems: list[str] = []
    if not text:
        problems.append("empty_reply")
    if len(text) > max_chars:
        problems.append("reply_too_long")
    if "\x00" in text:
        problems.append("null_byte")
    if _ROLE_MARKER.search(text) or _SPECIAL_TOKEN.search(text):
        problems.append("role_marker")
    return text, problems


def _verification_from_problems(problems: list[str]) -> dict[str, bool]:
    return {
        "teacher_ok": True,
        "non_empty": "empty_reply" not in problems and "reply_not_string" not in problems,
        "within_length": "reply_too_long" not in problems
        and "reply_not_string" not in problems,
        "role_clean": "role_marker" not in problems
        and "null_byte" not in problems
        and "reply_not_string" not in problems,
    }


class PersonaTeacher(Protocol):
    alias: str

    async def reply(self, messages: list[dict[str, str]]) -> str: ...


@dataclass
class RouterPersonaTeacher:
    """Отдельная роль модели для содержания persona-корпуса."""

    alias: str
    router: Any
    params: dict[str, Any] = field(default_factory=dict)

    async def reply(self, messages: list[dict[str, str]]) -> str:
        return await self.router.complete(
            self.alias,
            messages,
            self.params,
            personal=False,
        )


@dataclass
class PersonaResult:
    alias: str
    task_id: str
    split: str
    scenario_id: str
    category: str
    language: str
    seed: int
    gap: str
    persona_sha256: str
    scenarios_sha256: str
    success: bool
    reason: str
    latency_ms: float
    messages: list[dict[str, str]]
    reply: str = ""
    error: str = ""
    verification: dict[str, bool] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": RESULT_SCHEMA,
            "corpus_version": CORPUS_VERSION,
            "alias": self.alias,
            "task_id": self.task_id,
            "split": self.split,
            "scenario_id": self.scenario_id,
            "category": self.category,
            "language": self.language,
            "seed": self.seed,
            "gap": self.gap,
            "persona_sha256": self.persona_sha256,
            "scenarios_sha256": self.scenarios_sha256,
            "success": self.success,
            "reason": self.reason,
            "latency_ms": self.latency_ms,
            "error": self.error,
            "messages": self.messages,
            "reply": self.reply,
            "verification": self.verification,
        }


class PersonaResultStore:
    """Один завершённый ответ учителя = один атомарный JSON."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, task: PersonaTask, alias: str) -> Path:
        return self.root / f"{task.task_id}-{alias}.json"

    def has(self, task: PersonaTask, alias: str) -> bool:
        return self._path(task, alias).is_file()

    def get(self, task: PersonaTask, alias: str) -> dict[str, Any] | None:
        path = self._path(task, alias)
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def save(self, result: PersonaResult, task: PersonaTask) -> None:
        path = self._path(task, result.alias)
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(
            json.dumps(result.to_dict(), ensure_ascii=False), encoding="utf-8"
        )
        temporary.replace(path)

    def results(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for path in sorted(self.root.glob("*.json")):
            rows.append(json.loads(path.read_text(encoding="utf-8")))
        return rows


async def run_persona_teacher(
    teacher: PersonaTeacher,
    task: PersonaTask,
    persona: Persona,
    *,
    persona_digest: str,
    scenarios_digest: str,
    max_reply_chars: int,
) -> PersonaResult:
    started = time.perf_counter()
    messages = persona_messages(persona, task)

    def _result(
        *,
        success: bool,
        reason: str,
        reply: str = "",
        error: str = "",
        verification: dict[str, bool] | None = None,
    ) -> PersonaResult:
        return PersonaResult(
            alias=teacher.alias,
            task_id=task.task_id,
            split=task.split,
            scenario_id=task.scenario_id,
            category=task.category,
            language=task.language,
            seed=task.seed,
            gap=task.gap,
            persona_sha256=persona_digest,
            scenarios_sha256=scenarios_digest,
            success=success,
            reason=reason,
            latency_ms=round((time.perf_counter() - started) * 1000.0, 4),
            messages=messages,
            reply=reply,
            error=error,
            verification=verification or dict.fromkeys(_VERIFICATION_FLAGS, False),
        )

    try:
        raw = await teacher.reply(messages)
    except Exception as exc:  # noqa: BLE001 - ошибка модели остаётся результатом, а не падением
        return _result(
            success=False,
            reason="teacher_unavailable",
            error=f"{type(exc).__name__}: {exc}",
        )
    text, problems = validate_persona_reply(raw, max_chars=max_reply_chars)
    verification = _verification_from_problems(problems)
    if problems:
        return _result(
            success=False,
            reason="invalid_reply",
            reply=text,
            error=",".join(problems),
            verification=verification,
        )
    return _result(success=True, reason="verified", reply=text, verification=verification)


def _assert_store_matches(
    store: PersonaResultStore, persona_digest: str, scenarios_digest: str
) -> None:
    for row in store.results():
        if not isinstance(row, dict) or row.get("success") is not True:
            continue
        if (
            row.get("persona_sha256") != persona_digest
            or row.get("scenarios_sha256") != scenarios_digest
        ):
            raise PersonaDataGateError(
                "в store есть результаты от другого характера или сценариев; "
                "нужен новый output-каталог"
            )


async def generate_persona_results(
    *,
    teacher: PersonaTeacher,
    tasks: tuple[PersonaTask, ...],
    store: PersonaResultStore,
    persona: Persona,
    catalog: ScenarioCatalog,
    settings: PersonaCorpusSettings,
    concurrency: int,
    retry_failed: bool = False,
) -> dict[str, Any]:
    if concurrency < 1:
        raise PersonaDataGateError("concurrency должен быть положительным")
    persona_digest = persona_sha256(persona)
    scenarios_digest = catalog.sha256
    _assert_store_matches(store, persona_digest, scenarios_digest)
    semaphore = asyncio.Semaphore(concurrency)
    started = time.perf_counter()

    async def worker(task: PersonaTask) -> tuple[PersonaResult, bool] | None:
        existing = store.get(task, teacher.alias)
        retry = bool(existing and not existing.get("success") and retry_failed)
        if existing and not retry:
            return None
        if retry:
            task = replace(task, task_id=f"{task.task_id}-retry1")
            if store.has(task, teacher.alias):
                return None
        async with semaphore:
            result = await run_persona_teacher(
                teacher,
                task,
                persona,
                persona_digest=persona_digest,
                scenarios_digest=scenarios_digest,
                max_reply_chars=settings.max_reply_chars,
            )
            store.save(result, task)
            print(
                json.dumps(
                    {
                        "task_id": task.task_id,
                        "success": result.success,
                        "latency_ms": result.latency_ms,
                        "error": result.error,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            return result, retry

    completed = await asyncio.gather(*(worker(task) for task in tasks))
    attempted = [item[0] for item in completed if item is not None]
    all_results = store.results()
    return {
        "new_attempts": len(attempted),
        "new_retries": sum(item[1] for item in completed if item is not None),
        "new_successes": sum(item.success for item in attempted),
        "skipped_existing": len(tasks) - len(attempted),
        "stored_results": len(all_results),
        "stored_successes": sum(item.get("success") is True for item in all_results),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "categories": dict(Counter(item.get("category") for item in all_results)),
        "languages": dict(Counter(item.get("language") for item in all_results)),
    }


def _task_from_result(
    row: dict[str, Any], split: str, catalog: ScenarioCatalog
) -> PersonaTask:
    if row.get("split") != split:
        raise PersonaDataGateError("split результата не совпадает с каталогом store")
    scenario_id = str(row.get("scenario_id") or "")
    scenario = catalog.scenario(scenario_id)
    language = str(row.get("language") or "")
    if language not in _LANGUAGES:
        raise PersonaDataGateError("language должен быть ru или en")
    if row.get("category") != scenario.category:
        raise PersonaDataGateError("category не совпадает со сценарием")
    seed = row.get("seed")
    if type(seed) is not int:
        raise PersonaDataGateError("seed должен быть целым")
    gap = str(row.get("gap") or "")
    if gap not in catalog.gaps[language]:
        raise PersonaDataGateError("gap не из текущего каталога сценариев")
    task_id = str(row.get("task_id") or "")
    if not task_id or not task_id.startswith(f"{split}-"):
        raise PersonaDataGateError("task_id не принадлежит split")
    return PersonaTask(
        task_id=task_id,
        split=split,
        scenario_id=scenario.id,
        category=scenario.category,
        language=language,
        seed=seed,
        gap=gap,
        scenario_text=scenario.text(language),
    )


def _valid_digest(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


def _result_to_example(
    row: dict[str, Any],
    *,
    split: str,
    persona: Persona,
    catalog: ScenarioCatalog,
    expected_persona: str,
    settings: PersonaCorpusSettings,
) -> dict[str, Any]:
    if row.get("schema") != RESULT_SCHEMA:
        raise PersonaDataGateError("неверная schema результата")
    if row.get("corpus_version") != CORPUS_VERSION:
        raise PersonaDataGateError("неподдерживаемая corpus_version")
    if row.get("persona_sha256") != expected_persona:
        raise PersonaDataGateError("persona_sha256 не совпадает с текущим характером")
    if row.get("scenarios_sha256") != catalog.sha256:
        raise PersonaDataGateError("scenarios_sha256 не совпадает с текущими сценариями")
    task = _task_from_result(row, split, catalog)
    expected_messages = persona_messages(persona, task)
    if row.get("messages") != expected_messages:
        raise PersonaDataGateError("messages не совпадают с текущим character/ситуацией")
    reply, problems = validate_persona_reply(
        row.get("reply"), max_chars=settings.max_reply_chars
    )
    if problems:
        raise PersonaDataGateError("invalid_reply:" + ",".join(problems))
    verification = row.get("verification")
    if not isinstance(verification, dict) or any(
        verification.get(flag) is not True for flag in _VERIFICATION_FLAGS
    ):
        raise PersonaDataGateError("не все verification-флаги подтверждены")
    example_id = hashlib.sha256(
        _canonical(
            {
                "persona_sha256": expected_persona,
                "task_id": task.task_id,
                "messages": expected_messages,
                "target": reply,
            }
        ).encode("utf-8")
    ).hexdigest()
    return {
        "schema": DATASET_SCHEMA,
        "example_id": example_id,
        "task_id": task.task_id,
        "split": split,
        "scenario_id": task.scenario_id,
        "category": task.category,
        "language": task.language,
        "seed": task.seed,
        "messages": expected_messages,
        "target": reply,
        "loss": "target_only",
        "context_loss_masked": True,
        "persona_sha256": expected_persona,
        "scenarios_sha256": catalog.sha256,
        "corpus_version": CORPUS_VERSION,
        "verification": {
            "teacher_ok": True,
            "non_empty": True,
            "within_length": True,
            "role_clean": True,
        },
    }


def _collect_examples(
    stores: dict[str, PersonaResultStore],
    *,
    persona: Persona,
    catalog: ScenarioCatalog,
    expected_persona: str,
    settings: PersonaCorpusSettings,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int, int]:
    examples: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    seen_tasks: dict[str, str] = {}
    seen_splits: dict[str, str] = {}
    duplicates = 0
    skipped_unverified = 0
    for split in SPLITS:
        for index, row in enumerate(stores[split].results()):
            if not isinstance(row, dict):
                rejected.append({"index": index, "split": split, "error": "result_not_object"})
                continue
            if row.get("success") is not True:
                skipped_unverified += 1
                continue
            try:
                example = _result_to_example(
                    row,
                    split=split,
                    persona=persona,
                    catalog=catalog,
                    expected_persona=expected_persona,
                    settings=settings,
                )
                task_id = example["task_id"]
                fingerprint = _canonical(row)
                previous = seen_tasks.get(task_id)
                if previous == fingerprint:
                    duplicates += 1
                    continue
                if previous is not None:
                    raise PersonaDataGateError("conflicting_duplicate_task")
                previous_split = seen_splits.get(task_id)
                if previous_split is not None and previous_split != split:
                    raise PersonaDataGateError("task попал в несколько split")
                seen_tasks[task_id] = fingerprint
                seen_splits[task_id] = split
                examples.append(example)
            except PersonaDataGateError as exc:
                rejected.append(
                    {
                        "index": index,
                        "split": split,
                        "task_id": str(row.get("task_id", "")),
                        "error": str(exc),
                    }
                )
    return examples, rejected, duplicates, skipped_unverified


def build_persona_dataset(
    *,
    stores: dict[str, PersonaResultStore],
    persona: Persona,
    catalog: ScenarioCatalog,
    settings: PersonaCorpusSettings,
) -> dict[str, Any]:
    """Собрать target-only диалоги; stale-результаты и конфликты закрывают gate."""
    if set(stores) != set(SPLITS):
        raise PersonaDataGateError("нужны stores для train, validation и test")
    expected_persona = persona_sha256(persona)
    for store in stores.values():
        _assert_store_matches(store, expected_persona, catalog.sha256)

    examples, rejected, duplicates, skipped_unverified = _collect_examples(
        stores,
        persona=persona,
        catalog=catalog,
        expected_persona=expected_persona,
        settings=settings,
    )
    if not examples:
        raise PersonaDataGateError("после проверки не осталось ни одного persona-примера")
    split_examples = Counter(item["split"] for item in examples)
    split_tasks = {
        split: len({item["task_id"] for item in examples if item["split"] == split})
        for split in SPLITS
    }
    if not all(split_examples.get(split, 0) > 0 for split in SPLITS):
        raise PersonaDataGateError("один из split не содержит persona-примеров")
    minimums = settings.minimums()
    size_gate_passed = all(
        split_examples.get(split, 0) >= minimums[split] for split in SPLITS
    )
    remaining_gates = ["persona_audit", "persona_training_gate"]
    if not size_gate_passed:
        remaining_gates.insert(0, "size_gate")
    manifest = {
        "schema": DATASET_SCHEMA,
        "corpus_version": CORPUS_VERSION,
        "data_gate_passed": not rejected,
        "training_start_allowed": False,
        "size_gate_passed": size_gate_passed,
        "minimum_examples": minimums,
        "remaining_gates": remaining_gates,
        "examples": len(examples),
        "skipped_unverified": skipped_unverified,
        "duplicates": duplicates,
        "rejected": rejected,
        "split_examples": dict(split_examples),
        "split_tasks": split_tasks,
        "languages": dict(Counter(item["language"] for item in examples)),
        "categories": dict(Counter(item["category"] for item in examples)),
        "scenarios": dict(Counter(item["scenario_id"] for item in examples)),
        "persona_sha256": expected_persona,
        "scenarios_sha256": catalog.sha256,
        "max_reply_chars": settings.max_reply_chars,
        "personal_data": False,
        "teacher_reasoning_used": False,
        "accepted_targets_only": True,
        "context_loss_masked": True,
        "approval": "требуется стратифицированный аудит и ручной просмотр sample",
    }
    return {"examples": examples, "manifest": manifest}


def write_persona_dataset(dataset: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    lines = "".join(
        json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n"
        for item in dataset["examples"]
    ).encode("utf-8")
    data_path = output_dir / "dialogues.jsonl"
    temporary = data_path.with_name(data_path.name + ".tmp")
    temporary.write_bytes(lines)
    temporary.replace(data_path)
    manifest = dict(dataset["manifest"])
    manifest["dataset_sha256"] = hashlib.sha256(lines).hexdigest()
    manifest_path = output_dir / "manifest.json"
    temporary_manifest = manifest_path.with_name(manifest_path.name + ".tmp")
    temporary_manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary_manifest.replace(manifest_path)
    return manifest


__all__ = [
    "CORPUS_VERSION",
    "DATASET_SCHEMA",
    "RESULT_SCHEMA",
    "SCENARIO_SCHEMA",
    "SPLITS",
    "PersonaCorpusSettings",
    "PersonaDataGateError",
    "PersonaResult",
    "PersonaResultStore",
    "PersonaTask",
    "PersonaTeacher",
    "RouterPersonaTeacher",
    "Scenario",
    "ScenarioCatalog",
    "build_persona_dataset",
    "generate_persona_results",
    "load_persona_corpus_settings",
    "load_scenarios",
    "persona_messages",
    "persona_sha256",
    "persona_tasks",
    "run_persona_teacher",
    "validate_persona_reply",
    "write_persona_dataset",
]
