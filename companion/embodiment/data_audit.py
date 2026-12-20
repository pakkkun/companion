"""Стратифицированный аудит и явное одобрение verified-corpus.

`build_corpus_dataset.py` намеренно всегда пишет `training_start_allowed=false`.
Аудит проверяет целостность датасета и выбирает детерминированную стратифицированную
выборку для ручного просмотра. Одобрение меняет manifest только по явному
`--confirm` и только если хэш датасета совпадает с проверенным аудитом.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from .action_format import ALLOWED_VERBS, parse_action_text
from .distillation import DATASET_SCHEMA

AUDIT_SCHEMA = "embodiment-corpus-audit-v1"
APPROVAL_SCHEMA = "embodiment-corpus-approval-v1"
DEFAULT_AUDIT_SEED = 20261218
_HIDDEN_PROPERTY_KEYS = frozenset({"edible", "fragile", "hazard", "mass", "audible"})
_SPLITS = ("train", "validation", "test")


class AuditError(ValueError):
    """Датасет нельзя проверить или одобрить."""


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def _forbidden_keys_in(value: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(value, dict):
        for key, item in value.items():
            if str(key).lower() in _HIDDEN_PROPERTY_KEYS:
                found.add(str(key))
            found.update(_forbidden_keys_in(item))
    elif isinstance(value, list):
        for item in value:
            found.update(_forbidden_keys_in(item))
    return found


def _allowed_inspected_event(event: Any) -> bool:
    return (
        isinstance(event, dict)
        and event.get("kind") == "inspected"
        and event.get("detail") == "properties_observed"
    )


def _forbidden_keys_in_message(value: Any) -> set[str]:
    """Скрытые свойства допустимы только в раскрытии успешного inspect."""
    if isinstance(value, dict):
        found: set[str] = set()
        for key, item in value.items():
            if str(key).lower() in _HIDDEN_PROPERTY_KEYS:
                found.add(str(key))
            if key == "events" and isinstance(item, list):
                for event in item:
                    if not _allowed_inspected_event(event):
                        found.update(_forbidden_keys_in(event))
            else:
                found.update(_forbidden_keys_in_message(item))
        return found
    if isinstance(value, list):
        found = set()
        for item in value:
            found.update(_forbidden_keys_in_message(item))
        return found
    return set()


def _validate_messages(example_id: str, messages: Any) -> list[str]:
    problems: list[str] = []
    if not isinstance(messages, list) or len(messages) < 2:
        return [f"{example_id}: messages должны быть списком из >=2 сообщений"]
    roles = [message.get("role") for message in messages if isinstance(message, dict)]
    if len(roles) != len(messages) or roles[0] != "system" or roles[-1] != "user":
        problems.append(f"{example_id}: неверная последовательность ролей")
    for index, message in enumerate(messages):
        if not isinstance(message, dict) or not isinstance(
            message.get("content"), str
        ):
            problems.append(f"{example_id}: сообщение {index} повреждено")
            continue
        content = message["content"]
        candidate = content.strip()
        if not candidate.startswith(("{", "[")):
            continue
        try:
            decoded = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        leaked = _forbidden_keys_in_message(decoded)
        if leaked:
            problems.append(
                f"{example_id}: в сообщении {index} есть скрытые свойства {sorted(leaked)}"
            )
    return problems


def _target_problems(example_id: str, target_raw: Any, action_format: str) -> list[str]:
    if not isinstance(target_raw, str):
        return [f"{example_id}: target должен быть строкой действия"]
    if action_format == "compact":
        try:
            parsed = parse_action_text(target_raw)
        except ValueError as exc:
            return [f"{example_id}: target не разбирается как compact: {exc}"]
        if parsed["verb"] not in ALLOWED_VERBS:
            return [f"{example_id}: неизвестный глагол в target"]
        return []
    try:
        target = json.loads(target_raw)
    except json.JSONDecodeError:
        return [f"{example_id}: target не разбирается как JSON"]
    if not isinstance(target, dict) or not isinstance(target.get("verb"), str):
        return [f"{example_id}: target не является action-объектом"]
    return []


def _validate_example(
    example: Any, action_format: str = "json"
) -> tuple[dict[str, Any] | None, list[str]]:
    if not isinstance(example, dict):
        return None, ["строка датасета не является объектом"]
    example_id = str(example.get("example_id") or "<без id>")
    problems: list[str] = []
    if example.get("schema") != DATASET_SCHEMA:
        problems.append(f"{example_id}: неверная schema")
    if example.get("split") not in _SPLITS:
        problems.append(f"{example_id}: неверный split")
    if example.get("loss") != "target_only":
        problems.append(f"{example_id}: loss должен быть target_only")
    if example.get("context_loss_masked") is not True:
        problems.append(f"{example_id}: context_loss_masked должен быть true")
    verification = example.get("verification")
    if not isinstance(verification, dict) or any(
        verification.get(flag) is not True
        for flag in ("physical_replay", "goal_reproduced", "transition_accepted")
    ):
        problems.append(f"{example_id}: не все verification-флаги подтверждены")
    if not example.get("episode_id") or not example.get("task_id"):
        problems.append(f"{example_id}: отсутствует episode_id/task_id")
    problems.extend(
        _target_problems(example_id, example.get("target"), action_format)
    )
    problems.extend(_validate_messages(example_id, example.get("messages")))
    return example, problems


def _check(
    checks: list[dict[str, Any]], name: str, ok: bool, detail: Any = None
) -> None:
    checks.append({"name": name, "ok": bool(ok), "detail": detail})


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
        "action_format",
        manifest.get("action_format", "json") in {"json", "compact"},
        manifest.get("action_format", "json"),
    )
    _check(
        checks,
        "examples_count",
        manifest.get("examples") == len(examples),
        {"declared": manifest.get("examples"), "actual": len(examples)},
    )
    return checks


def _row_checks(
    manifest: dict[str, Any], examples: list[Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    checks: list[dict[str, Any]] = []
    problems: list[str] = []
    validated: list[dict[str, Any]] = []
    action_format = str(manifest.get("action_format", "json"))
    for raw in examples:
        example, row_problems = _validate_example(raw, action_format)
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
    split_examples = Counter(
        item["split"] for item in validated if item.get("split") in _SPLITS
    )
    _check(
        checks,
        "split_examples_match",
        all(
            int((manifest.get("split_examples") or {}).get(split, 0))
            == split_examples.get(split, 0)
            for split in _SPLITS
        ),
        {
            "declared": manifest.get("split_examples"),
            "actual": dict(split_examples),
        },
    )
    episode_splits: dict[str, set[str]] = {}
    for item in validated:
        episode_splits.setdefault(str(item.get("episode_id")), set()).add(
            str(item.get("split"))
        )
    mixed_episodes = sorted(
        episode for episode, splits in episode_splits.items() if len(splits) != 1
    )
    _check(checks, "episode_split_isolation", not mixed_episodes, mixed_episodes[:10])
    computed_episodes = {
        split: sum(
            1 for splits in episode_splits.values() for value in splits if value == split
        )
        for split in _SPLITS
    }
    _check(
        checks,
        "split_episodes_match",
        all(
            int((manifest.get("split_episodes") or {}).get(split, 0))
            == computed_episodes[split]
            for split in _SPLITS
        ),
        {
            "declared": manifest.get("split_episodes"),
            "actual": computed_episodes,
        },
    )
    languages = Counter(str(item.get("language")) for item in validated)
    _check(
        checks,
        "languages_match",
        dict(languages) == (manifest.get("languages") or {}),
        {"declared": manifest.get("languages"), "actual": dict(languages)},
    )
    recipes = Counter(str(item.get("world_recipe")) for item in validated)
    _check(
        checks,
        "world_recipes_match",
        dict(recipes) == (manifest.get("world_recipes") or {}),
        {"declared": manifest.get("world_recipes"), "actual": dict(recipes)},
    )
    holdout_validation = set(manifest.get("validation_episodes") or [])
    holdout_test = set(manifest.get("test_episodes") or [])
    _check(
        checks,
        "holdouts_disjoint",
        not (holdout_validation & holdout_test),
        sorted(holdout_validation & holdout_test),
    )
    actual_validation = {
        str(item["episode_id"]) for item in validated if item.get("split") == "validation"
    }
    actual_test = {
        str(item["episode_id"]) for item in validated if item.get("split") == "test"
    }
    _check(
        checks,
        "holdouts_match",
        holdout_validation == actual_validation and holdout_test == actual_test,
        {
            "validation_declared": len(holdout_validation),
            "validation_actual": len(actual_validation),
            "test_declared": len(holdout_test),
            "test_actual": len(actual_test),
        },
    )
    return checks, validated


def _stratified_sample(
    validated: list[dict[str, Any]], sample_per_stratum: int, audit_seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    strata: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for item in validated:
        key = (
            str(item.get("split")),
            str(item.get("language")),
            str(item.get("objective")),
        )
        strata.setdefault(key, []).append(item)
    rng = random.Random(audit_seed)
    strata_report: list[dict[str, Any]] = []
    sample_rows: list[dict[str, Any]] = []
    for key in sorted(strata):
        items = sorted(strata[key], key=lambda row: str(row.get("example_id")))
        take = min(len(items), sample_per_stratum)
        chosen = rng.sample(items, take)
        chosen.sort(key=lambda row: str(row.get("example_id")))
        sample_ids = [str(item.get("example_id")) for item in chosen]
        strata_report.append(
            {
                "split": key[0],
                "language": key[1],
                "objective": key[2],
                "population": len(items),
                "sampled_example_ids": sample_ids,
            }
        )
        for item in chosen:
            sample_rows.append(
                {
                    "example_id": item.get("example_id"),
                    "split": item.get("split"),
                    "language": item.get("language"),
                    "objective": item.get("objective"),
                    "episode_id": item.get("episode_id"),
                    "task_id": item.get("task_id"),
                    "step": item.get("step"),
                    "messages": item.get("messages"),
                    "target": item.get("target"),
                }
            )
    return strata_report, sample_rows, len(strata)


def audit_dataset(
    dataset_dir: Path,
    *,
    sample_per_stratum: int = 1,
    audit_seed: int = DEFAULT_AUDIT_SEED,
) -> dict[str, Any]:
    """Проверить manifest/JSONL и вернуть отчёт со стратифицированной выборкой."""
    if sample_per_stratum < 1:
        raise AuditError("sample_per_stratum должен быть положительным")
    dataset_dir = Path(dataset_dir)
    manifest_path = dataset_dir / "manifest.json"
    data_path = dataset_dir / "trajectories.jsonl"
    if not manifest_path.is_file() or not data_path.is_file():
        raise AuditError("в датасете нет manifest.json или trajectories.jsonl")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise AuditError("manifest.json должен быть объектом")
        payload = data_path.read_bytes()
        examples = [
            json.loads(line)
            for line in payload.decode("utf-8").splitlines()
            if line.strip()
        ]
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
        raise AuditError(f"датасет повреждён: {exc}") from exc

    actual_sha = _sha256_bytes(payload)
    checks = _manifest_checks(manifest, actual_sha, examples)
    row_checks, validated = _row_checks(manifest, examples)
    checks.extend(row_checks)
    strata_report, sample_rows, strata_count = _stratified_sample(
        validated, sample_per_stratum, audit_seed
    )
    split_examples = Counter(
        str(item.get("split")) for item in validated if item.get("split") in _SPLITS
    )
    return {
        "schema": AUDIT_SCHEMA,
        "ok": all(item["ok"] for item in checks),
        "dataset_sha256": actual_sha,
        "source_report_sha256": manifest.get("source_report_sha256"),
        "audit_seed": audit_seed,
        "sample_per_stratum": sample_per_stratum,
        "checks": checks,
        "strata": strata_report,
        "sample": sample_rows,
        "counts": {
            "examples": len(validated),
            "episodes": len({str(item.get("episode_id")) for item in validated}),
            "strata": strata_count,
            "sampled": len(sample_rows),
            "split_examples": dict(split_examples),
        },
        "approval_status": "не одобрено: требуется ручной просмотр sample и explicit confirm",
    }


def write_audit_report(report: dict[str, Any], output_path: Path) -> dict[str, Any]:
    _write_json_atomic(Path(output_path), report)
    digest = _sha256_bytes(Path(output_path).read_bytes())
    return {"audit_report": str(output_path), "audit_report_sha256": digest, "ok": report["ok"]}


def _load_audit(audit_report_path: Path) -> tuple[dict[str, Any], bytes]:
    audit_path = Path(audit_report_path)
    if not audit_path.is_file():
        raise AuditError("файл аудита не найден")
    try:
        audit_bytes = audit_path.read_bytes()
        audit = json.loads(audit_bytes.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AuditError(f"аудит повреждён: {exc}") from exc
    if not isinstance(audit, dict) or audit.get("schema") != AUDIT_SCHEMA:
        raise AuditError("неподдерживаемая schema аудита")
    if audit.get("ok") is not True:
        raise AuditError("аудит содержит непройденные проверки")
    return audit, audit_bytes


def _verify_approved_state(
    audit: dict[str, Any], manifest: dict[str, Any], current: dict[str, Any]
) -> None:
    if audit.get("source_report_sha256") != manifest.get("source_report_sha256"):
        raise AuditError("manifest изменился после аудита")
    if current.get("ok") is not True:
        raise AuditError("повторная проверка датасета не пройдена")
    if audit.get("dataset_sha256") != current["dataset_sha256"]:
        raise AuditError("аудит относится к другому dataset_sha256")
    if manifest.get("dataset_sha256") != current["dataset_sha256"]:
        raise AuditError("manifest изменился после аудита")
    if audit.get("strata") != current["strata"]:
        raise AuditError("стратифицированная выборка аудита не совпадает с датасетом")
    if not audit.get("sample"):
        raise AuditError("аудит не содержит примеров для ручного просмотра")


def approve_dataset(
    dataset_dir: Path,
    *,
    audit_report_path: Path,
    reviewer: str,
    confirm: bool,
) -> dict[str, Any]:
    """Явно одобрить датасет; без confirm или при расхождении хэшей — отказ."""
    if confirm is not True:
        raise AuditError("одобрение требует явного --confirm после ручного просмотра")
    reviewer = reviewer.strip()
    if not reviewer:
        raise AuditError("нужен reviewer")
    dataset_dir = Path(dataset_dir)
    audit, audit_bytes = _load_audit(audit_report_path)
    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.is_file():
        raise AuditError("manifest.json не найден")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise AuditError("manifest.json должен быть объектом")
    current = audit_dataset(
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
    }
    remaining = [
        gate
        for gate in manifest.get("remaining_gates", [])
        if gate != "data_audit"
    ]
    manifest["remaining_gates"] = remaining
    _write_json_atomic(manifest_path, manifest)
    return manifest


__all__ = [
    "APPROVAL_SCHEMA",
    "AUDIT_SCHEMA",
    "AuditError",
    "DEFAULT_AUDIT_SEED",
    "approve_dataset",
    "audit_dataset",
    "write_audit_report",
]
