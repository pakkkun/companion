"""Стратифицированный аудит и явное одобрение persona-датасета.

Build всегда пишет `training_start_allowed=false`. Аудит проверяет целостность,
происхождение и размер split, а approval открывает data gate только по явному
`--confirm` после ручного просмотра sample и при совпадении SHA256.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from .corpus import (
    CORPUS_VERSION,
    DATASET_SCHEMA,
    SPLITS,
    _valid_digest,
    validate_persona_reply,
)

AUDIT_SCHEMA = "persona-corpus-audit-v1"
APPROVAL_SCHEMA = "persona-corpus-approval-v1"
DEFAULT_AUDIT_SEED = 20261218
_VERIFICATION_FLAGS = ("teacher_ok", "non_empty", "within_length", "role_clean")
_LANGUAGES = {"ru", "en"}


class PersonaAuditError(ValueError):
    """Persona-датасет нельзя проверить или одобрить."""


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _write_json_atomic(path: Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def _check(checks: list[dict[str, Any]], name: str, ok: bool, detail: Any = None) -> None:
    checks.append({"name": name, "ok": bool(ok), "detail": detail})


def _validate_messages(messages: Any) -> list[str]:
    if not isinstance(messages, list) or len(messages) < 2:
        return ["messages должен быть списком минимум из system и user"]
    problems: list[str] = []
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            problems.append(f"messages[{index}] не объект")
            continue
        role = message.get("role")
        content = message.get("content")
        if role not in {"system", "user", "assistant"}:
            problems.append(f"messages[{index}] недопустимая роль")
        if not isinstance(content, str) or not content.strip():
            problems.append(f"messages[{index}] пустой content")
        if index == 0 and role != "system":
            problems.append("первое сообщение должно быть system")
        if index > 0 and role == "system":
            problems.append("system допустим только первым сообщением")
    if isinstance(messages[-1], dict) and messages[-1].get("role") != "user":
        problems.append("последнее сообщение должно быть user")
    return problems


def _header_problems(example: dict[str, Any], example_id: str) -> list[str]:
    problems: list[str] = []
    if example.get("schema") != DATASET_SCHEMA:
        problems.append(f"{example_id}: неверная schema")
    if example.get("corpus_version") != CORPUS_VERSION:
        problems.append(f"{example_id}: неверная corpus_version")
    if example.get("split") not in SPLITS:
        problems.append(f"{example_id}: неверный split")
    if example.get("loss") != "target_only":
        problems.append(f"{example_id}: loss должен быть target_only")
    if example.get("context_loss_masked") is not True:
        problems.append(f"{example_id}: context_loss_masked должен быть true")
    if not example.get("example_id") or not example.get("task_id"):
        problems.append(f"{example_id}: отсутствует example_id/task_id")
    if not example.get("scenario_id") or not example.get("category"):
        problems.append(f"{example_id}: отсутствует scenario_id/category")
    if example.get("language") not in _LANGUAGES:
        problems.append(f"{example_id}: language должен быть ru или en")
    if type(example.get("seed")) is not int:
        problems.append(f"{example_id}: seed должен быть целым")
    return problems


def _validate_example(
    example: Any, manifest: dict[str, Any]
) -> tuple[dict[str, Any] | None, list[str]]:
    if not isinstance(example, dict):
        return None, ["строка датасета не является объектом"]
    example_id = str(example.get("example_id") or "<без id>")
    problems = _header_problems(example, example_id)
    verification = example.get("verification")
    if not isinstance(verification, dict) or any(
        verification.get(flag) is not True for flag in _VERIFICATION_FLAGS
    ):
        problems.append(f"{example_id}: не все verification-флаги подтверждены")
    if example.get("persona_sha256") != manifest.get("persona_sha256"):
        problems.append(f"{example_id}: persona_sha256 не совпадает с manifest")
    if example.get("scenarios_sha256") != manifest.get("scenarios_sha256"):
        problems.append(f"{example_id}: scenarios_sha256 не совпадает с manifest")
    max_chars = manifest.get("max_reply_chars")
    target = example.get("target")
    if type(max_chars) is not int or max_chars < 1:
        problems.append(f"{example_id}: manifest.max_reply_chars некорректен")
    elif not isinstance(target, str):
        problems.append(f"{example_id}: target должен быть строкой")
    else:
        text, target_problems = validate_persona_reply(target, max_chars=max_chars)
        if target_problems:
            problems.append(f"{example_id}: target не прошёл проверку: {target_problems}")
        elif text != target:
            problems.append(f"{example_id}: target должен быть без крайних пробелов")
    problems.extend(_validate_messages(example.get("messages")))
    return example, problems


def _manifest_checks(
    manifest: dict[str, Any], actual_sha: str, examples: list[Any]
) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    _check(
        checks,
        "dataset_sha256",
        manifest.get("dataset_sha256") == actual_sha,
        {"declared": manifest.get("dataset_sha256"), "actual": actual_sha},
    )
    _check(checks, "schema", manifest.get("schema") == DATASET_SCHEMA, manifest.get("schema"))
    _check(
        checks,
        "corpus_version",
        manifest.get("corpus_version") == CORPUS_VERSION,
        manifest.get("corpus_version"),
    )
    expected_values = {
        "data_gate_passed": True,
        "personal_data": False,
        "teacher_reasoning_used": False,
        "accepted_targets_only": True,
        "context_loss_masked": True,
    }
    for name, expected in expected_values.items():
        actual = manifest.get(name)
        _check(checks, name, actual is expected, actual)
    _check(checks, "no_rejected_rows", manifest.get("rejected") == [], manifest.get("rejected"))
    _check(
        checks,
        "examples_count",
        manifest.get("examples") == len(examples),
        {"declared": manifest.get("examples"), "actual": len(examples)},
    )
    _check(
        checks,
        "persona_sha256",
        _valid_digest(manifest.get("persona_sha256")),
        manifest.get("persona_sha256"),
    )
    _check(
        checks,
        "scenarios_sha256",
        _valid_digest(manifest.get("scenarios_sha256")),
        manifest.get("scenarios_sha256"),
    )
    max_chars = manifest.get("max_reply_chars")
    _check(
        checks,
        "max_reply_chars",
        type(max_chars) is int and max_chars >= 1,
        max_chars,
    )
    minimums = manifest.get("minimum_examples")
    minimums_ok = isinstance(minimums, dict) and all(
        type(minimums.get(split)) is int and minimums[split] >= 1 for split in SPLITS
    )
    _check(checks, "minimum_examples", minimums_ok, minimums)
    return checks


def _row_checks(
    manifest: dict[str, Any], examples: list[Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    checks: list[dict[str, Any]] = []
    problems: list[str] = []
    validated: list[dict[str, Any]] = []
    for raw in examples:
        example, row_problems = _validate_example(raw, manifest)
        problems.extend(row_problems)
        if example is not None:
            validated.append(example)
    _check(
        checks,
        "row_integrity",
        not problems,
        {"problem_count": len(problems), "first_problems": problems[:10]},
    )
    example_ids = [str(item.get("example_id")) for item in validated]
    _check(
        checks,
        "unique_example_ids",
        len(example_ids) == len(set(example_ids)),
        {"examples": len(example_ids), "unique": len(set(example_ids))},
    )
    task_ids = [str(item.get("task_id")) for item in validated]
    _check(
        checks,
        "unique_task_ids",
        len(task_ids) == len(set(task_ids)),
        {"tasks": len(task_ids), "unique": len(set(task_ids))},
    )
    split_examples = Counter(
        item["split"] for item in validated if item.get("split") in SPLITS
    )
    _check(
        checks,
        "split_examples_match",
        all(
            int((manifest.get("split_examples") or {}).get(split, 0))
            == split_examples.get(split, 0)
            for split in SPLITS
        ),
        {"declared": manifest.get("split_examples"), "actual": dict(split_examples)},
    )
    task_splits: dict[str, set[str]] = {}
    for item in validated:
        task_splits.setdefault(str(item.get("task_id")), set()).add(str(item.get("split")))
    mixed_tasks = sorted(task for task, splits in task_splits.items() if len(splits) != 1)
    _check(checks, "task_split_isolation", not mixed_tasks, mixed_tasks[:10])
    computed_tasks = {
        split: sum(
            1 for splits in task_splits.values() for value in splits if value == split
        )
        for split in SPLITS
    }
    _check(
        checks,
        "split_tasks_match",
        all(
            int((manifest.get("split_tasks") or {}).get(split, 0))
            == computed_tasks[split]
            for split in SPLITS
        ),
        {"declared": manifest.get("split_tasks"), "actual": computed_tasks},
    )
    prefix_problems = [
        str(item.get("task_id"))
        for item in validated
        if not str(item.get("task_id", "")).startswith(f"{item.get('split')}-")
    ]
    _check(checks, "task_id_split_prefix", not prefix_problems, prefix_problems[:10])
    languages = Counter(str(item.get("language")) for item in validated)
    _check(
        checks,
        "languages_match",
        dict(languages) == (manifest.get("languages") or {}),
        {"declared": manifest.get("languages"), "actual": dict(languages)},
    )
    categories = Counter(str(item.get("category")) for item in validated)
    _check(
        checks,
        "categories_match",
        dict(categories) == (manifest.get("categories") or {}),
        {"declared": manifest.get("categories"), "actual": dict(categories)},
    )
    scenarios = Counter(str(item.get("scenario_id")) for item in validated)
    _check(
        checks,
        "scenarios_match",
        dict(scenarios) == (manifest.get("scenarios") or {}),
        {"declared": manifest.get("scenarios"), "actual": dict(scenarios)},
    )
    minimums = manifest.get("minimum_examples")
    if isinstance(minimums, dict):
        expected_size_gate = all(
            type(minimums.get(split)) is int
            and split_examples.get(split, 0) >= minimums[split]
            for split in SPLITS
        )
        _check(
            checks,
            "size_gate_match",
            manifest.get("size_gate_passed") is expected_size_gate,
            {
                "declared": manifest.get("size_gate_passed"),
                "actual": expected_size_gate,
                "split_examples": dict(split_examples),
                "minimum_examples": minimums,
            },
        )
    else:
        _check(checks, "size_gate_match", False, "minimum_examples отсутствует")
    return checks, validated


def _stratified_sample(
    validated: list[dict[str, Any]], sample_per_stratum: int, audit_seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    strata: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for item in validated:
        key = (
            str(item.get("split")),
            str(item.get("language")),
            str(item.get("category")),
        )
        strata.setdefault(key, []).append(item)
    rng = random.Random(audit_seed)
    strata_report: list[dict[str, Any]] = []
    sample_rows: list[dict[str, Any]] = []
    for key in sorted(strata):
        items = sorted(strata[key], key=lambda row: str(row.get("example_id")))
        chosen = rng.sample(items, min(len(items), sample_per_stratum))
        chosen.sort(key=lambda row: str(row.get("example_id")))
        strata_report.append(
            {
                "split": key[0],
                "language": key[1],
                "category": key[2],
                "population": len(items),
                "sampled_example_ids": [str(item.get("example_id")) for item in chosen],
            }
        )
        for item in chosen:
            sample_rows.append(
                {
                    "example_id": item.get("example_id"),
                    "task_id": item.get("task_id"),
                    "split": item.get("split"),
                    "scenario_id": item.get("scenario_id"),
                    "category": item.get("category"),
                    "language": item.get("language"),
                    "messages": item.get("messages"),
                    "target": item.get("target"),
                }
            )
    return strata_report, sample_rows, len(strata)


def audit_persona_dataset(
    dataset_dir: Path,
    *,
    sample_per_stratum: int = 1,
    audit_seed: int = DEFAULT_AUDIT_SEED,
) -> dict[str, Any]:
    """Проверить manifest/dialogues.jsonl и вернуть отчёт со стратифицированным sample."""
    if sample_per_stratum < 1:
        raise PersonaAuditError("sample_per_stratum должен быть положительным")
    dataset_dir = Path(dataset_dir)
    manifest_path = dataset_dir / "manifest.json"
    data_path = dataset_dir / "dialogues.jsonl"
    if not manifest_path.is_file() or not data_path.is_file():
        raise PersonaAuditError("в датасете нет manifest.json или dialogues.jsonl")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise PersonaAuditError("manifest.json должен быть объектом")
        payload = data_path.read_bytes()
        examples = [
            json.loads(line)
            for line in payload.decode("utf-8").splitlines()
            if line.strip()
        ]
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
        raise PersonaAuditError(f"датасет повреждён: {exc}") from exc

    actual_sha = _sha256_bytes(payload)
    checks = _manifest_checks(manifest, actual_sha, examples)
    row_checks, validated = _row_checks(manifest, examples)
    checks.extend(row_checks)
    strata_report, sample_rows, strata_count = _stratified_sample(
        validated, sample_per_stratum, audit_seed
    )
    split_examples = Counter(
        str(item.get("split")) for item in validated if item.get("split") in SPLITS
    )
    minimums = manifest.get("minimum_examples")
    size_gate_passed = isinstance(minimums, dict) and all(
        type(minimums.get(split)) is int
        and split_examples.get(split, 0) >= minimums[split]
        for split in SPLITS
    )
    return {
        "schema": AUDIT_SCHEMA,
        "ok": all(item["ok"] for item in checks),
        "dataset_sha256": actual_sha,
        "persona_sha256": manifest.get("persona_sha256"),
        "scenarios_sha256": manifest.get("scenarios_sha256"),
        "size_gate_passed": size_gate_passed,
        "audit_seed": audit_seed,
        "sample_per_stratum": sample_per_stratum,
        "checks": checks,
        "strata": strata_report,
        "sample": sample_rows,
        "counts": {
            "examples": len(validated),
            "tasks": len({str(item.get("task_id")) for item in validated}),
            "strata": strata_count,
            "sampled": len(sample_rows),
            "split_examples": dict(split_examples),
        },
        "approval_status": "не одобрено: требуется ручной просмотр sample и explicit confirm",
    }


def write_persona_audit_report(report: dict[str, Any], output_path: Path) -> dict[str, Any]:
    _write_json_atomic(Path(output_path), report)
    digest = _sha256_bytes(Path(output_path).read_bytes())
    return {"audit_report": str(output_path), "audit_report_sha256": digest, "ok": report["ok"]}


def _load_audit(audit_report_path: Path) -> tuple[dict[str, Any], bytes]:
    audit_path = Path(audit_report_path)
    if not audit_path.is_file():
        raise PersonaAuditError("файл аудита не найден")
    try:
        audit_bytes = audit_path.read_bytes()
        audit = json.loads(audit_bytes.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PersonaAuditError(f"аудит повреждён: {exc}") from exc
    if not isinstance(audit, dict) or audit.get("schema") != AUDIT_SCHEMA:
        raise PersonaAuditError("неподдерживаемая schema аудита")
    if audit.get("ok") is not True:
        raise PersonaAuditError("аудит содержит непройденные проверки")
    return audit, audit_bytes


def _verify_approved_state(
    audit: dict[str, Any], manifest: dict[str, Any], current: dict[str, Any]
) -> None:
    if current.get("ok") is not True:
        raise PersonaAuditError("повторная проверка датасета не пройдена")
    if audit.get("dataset_sha256") != current["dataset_sha256"]:
        raise PersonaAuditError("аудит относится к другому dataset_sha256")
    if manifest.get("dataset_sha256") != current["dataset_sha256"]:
        raise PersonaAuditError("manifest изменился после аудита")
    if audit.get("persona_sha256") != manifest.get("persona_sha256"):
        raise PersonaAuditError("persona_sha256 изменился после аудита")
    if audit.get("scenarios_sha256") != manifest.get("scenarios_sha256"):
        raise PersonaAuditError("scenarios_sha256 изменился после аудита")
    if audit.get("strata") != current["strata"]:
        raise PersonaAuditError("стратифицированная выборка аудита не совпадает с датасетом")
    if not audit.get("sample"):
        raise PersonaAuditError("аудит не содержит примеров для ручного просмотра")
    if manifest.get("size_gate_passed") is not True or current.get("size_gate_passed") is not True:
        raise PersonaAuditError("датасет меньше минимальных размеров split")


def approve_persona_dataset(
    dataset_dir: Path,
    *,
    audit_report_path: Path,
    reviewer: str,
    confirm: bool,
) -> dict[str, Any]:
    """Явно одобрить persona-датасет; без confirm или при расхождении SHA — отказ."""
    if confirm is not True:
        raise PersonaAuditError("одобрение требует явного --confirm после ручного просмотра")
    reviewer = reviewer.strip()
    if not reviewer:
        raise PersonaAuditError("нужен reviewer")
    dataset_dir = Path(dataset_dir)
    audit, audit_bytes = _load_audit(audit_report_path)
    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.is_file():
        raise PersonaAuditError("manifest.json не найден")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise PersonaAuditError("manifest.json должен быть объектом")
    current = audit_persona_dataset(
        dataset_dir,
        sample_per_stratum=int(audit.get("sample_per_stratum", 1)),
        audit_seed=int(audit.get("audit_seed", DEFAULT_AUDIT_SEED)),
    )
    _verify_approved_state(audit, manifest, current)

    manifest["training_start_allowed"] = True
    manifest["approval"] = {
        "schema": APPROVAL_SCHEMA,
        "status": "approved",
        "reviewer": reviewer,
        "dataset_sha256": current["dataset_sha256"],
        "audit_report_sha256": _sha256_bytes(audit_bytes),
        "sample_per_stratum": audit.get("sample_per_stratum"),
        "audit_seed": audit.get("audit_seed"),
        "persona_sha256": manifest.get("persona_sha256"),
        "scenarios_sha256": manifest.get("scenarios_sha256"),
    }
    manifest["remaining_gates"] = [
        gate for gate in manifest.get("remaining_gates", []) if gate != "persona_audit"
    ]
    _write_json_atomic(manifest_path, manifest)
    return manifest


__all__ = [
    "APPROVAL_SCHEMA",
    "AUDIT_SCHEMA",
    "DEFAULT_AUDIT_SEED",
    "PersonaAuditError",
    "approve_persona_dataset",
    "audit_persona_dataset",
    "write_persona_audit_report",
]
