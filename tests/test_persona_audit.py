"""Стратифицированный аудит и явное одобрение persona-датасета."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from companion.config import load_config
from companion.core.persona import load_persona
from companion.persona.audit import (
    APPROVAL_SCHEMA,
    PersonaAuditError,
    approve_persona_dataset,
    audit_persona_dataset,
    write_persona_audit_report,
)
from companion.persona.corpus import (
    PersonaResultStore,
    build_persona_dataset,
    generate_persona_results,
    load_persona_corpus_settings,
    load_scenarios,
    persona_tasks,
    write_persona_dataset,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class QueueTeacher:
    alias = "fake-persona"

    def __init__(self, replies):
        self.replies = list(replies)

    async def reply(self, messages):
        return self.replies.pop(0)


def _settings(**overrides):
    base = load_persona_corpus_settings(REPO_ROOT)
    values = {
        "min_train_examples": 1,
        "min_validation_examples": 1,
        "min_test_examples": 1,
        **overrides,
    }
    return replace(base, **values)


async def _dataset_out(tmp_path: Path, settings=None):
    config = load_config(REPO_ROOT)
    persona = load_persona(config)
    settings = settings or _settings()
    catalog = load_scenarios(REPO_ROOT / settings.scenarios_file)
    stores = {}
    for split in ("train", "validation", "test"):
        store = PersonaResultStore(tmp_path / "stores" / split)
        await generate_persona_results(
            teacher=QueueTeacher(["Спокойный ответ."]),
            tasks=persona_tasks(split, offset=0, count=1, catalog=catalog),
            store=store,
            persona=persona,
            catalog=catalog,
            settings=settings,
            concurrency=1,
        )
        stores[split] = store
    dataset = build_persona_dataset(
        stores=stores, persona=persona, catalog=catalog, settings=settings
    )
    out = tmp_path / "dataset"
    write_persona_dataset(dataset, out)
    return out


def _rewrite_payload(out: Path, examples: list[dict]) -> None:
    payload = "".join(
        json.dumps(item, ensure_ascii=False) + "\n" for item in examples
    ).encode("utf-8")
    (out / "dialogues.jsonl").write_bytes(payload)
    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["dataset_sha256"] = hashlib.sha256(payload).hexdigest()
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")


def _examples(out: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in (out / "dialogues.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


async def test_audit_builds_deterministic_stratified_sample(tmp_path: Path):
    out = await _dataset_out(tmp_path)
    report = audit_persona_dataset(out)
    assert report["ok"] is True
    assert report["size_gate_passed"] is True
    assert report["counts"]["examples"] == 3
    assert report["counts"]["tasks"] == 3
    assert report["counts"]["strata"] == 3
    assert report["counts"]["sampled"] == 3
    assert all(item["ok"] for item in report["checks"])
    assert all(row["target"] == "Спокойный ответ." for row in report["sample"])
    again = audit_persona_dataset(out)
    assert report["strata"] == again["strata"]
    assert report["sample"] == again["sample"]


async def test_audit_detects_changed_payload_and_invalid_rows(tmp_path: Path):
    out = await _dataset_out(tmp_path)
    examples = _examples(out)
    examples[0]["target"] = "ASSISTANT: подмена"
    _rewrite_payload(out, examples)
    report = audit_persona_dataset(out)
    assert report["ok"] is False
    failed = {item["name"] for item in report["checks"] if not item["ok"]}
    assert "row_integrity" in failed
    assert "no_rejected_rows" not in failed

    examples = _examples(out)
    examples[0]["target"] = "Нормальный ответ."
    examples[0]["verification"]["teacher_ok"] = False
    _rewrite_payload(out, examples)
    report = audit_persona_dataset(out)
    assert report["ok"] is False
    detail = next(item for item in report["checks"] if item["name"] == "row_integrity")
    assert detail["detail"]["problem_count"] > 0

    (out / "dialogues.jsonl").write_bytes(
        (out / "dialogues.jsonl").read_bytes() + b"\n"
    )
    report = audit_persona_dataset(out)
    assert report["ok"] is False
    failed = {item["name"] for item in report["checks"] if not item["ok"]}
    assert "dataset_sha256" in failed


async def test_audit_detects_split_isolation_and_size_gate(tmp_path: Path):
    out = await _dataset_out(tmp_path)
    examples = _examples(out)
    examples[0]["task_id"] = examples[1]["task_id"]
    _rewrite_payload(out, examples)
    report = audit_persona_dataset(out)
    failed = {item["name"] for item in report["checks"] if not item["ok"]}
    assert "unique_task_ids" in failed

    small = await _dataset_out(tmp_path / "small", _settings(min_train_examples=2))
    report = audit_persona_dataset(small)
    assert report["ok"] is True
    assert report["size_gate_passed"] is False
    audit_path = tmp_path / "small-audit.json"
    write_persona_audit_report(report, audit_path)
    with pytest.raises(PersonaAuditError, match="минимальных размеров"):
        approve_persona_dataset(
            small, audit_report_path=audit_path, reviewer="owner", confirm=True
        )


async def test_approve_requires_confirm_and_matching_audit(tmp_path: Path):
    out = await _dataset_out(tmp_path)
    report = audit_persona_dataset(out)
    audit_path = tmp_path / "audit.json"
    write_persona_audit_report(report, audit_path)
    manifest_path = out / "manifest.json"
    with pytest.raises(PersonaAuditError, match="confirm"):
        approve_persona_dataset(
            out, audit_report_path=audit_path, reviewer="owner", confirm=False
        )
    assert (
        json.loads(manifest_path.read_text(encoding="utf-8"))["training_start_allowed"]
        is False
    )

    examples = _examples(out)
    examples[0]["target"] = "Другой ответ."
    _rewrite_payload(out, examples)
    with pytest.raises(PersonaAuditError, match="другому dataset_sha256"):
        approve_persona_dataset(
            out, audit_report_path=audit_path, reviewer="owner", confirm=True
        )
    assert (
        json.loads(manifest_path.read_text(encoding="utf-8"))["training_start_allowed"]
        is False
    )


async def test_approve_opens_only_data_gate_after_manual_review(tmp_path: Path):
    out = await _dataset_out(tmp_path)
    report = audit_persona_dataset(out)
    audit_path = tmp_path / "audit.json"
    written = write_persona_audit_report(report, audit_path)
    manifest = approve_persona_dataset(
        out, audit_report_path=audit_path, reviewer="owner", confirm=True
    )
    assert manifest["training_start_allowed"] is True
    assert manifest["approval"]["schema"] == APPROVAL_SCHEMA
    assert manifest["approval"]["reviewer"] == "owner"
    assert manifest["approval"]["dataset_sha256"] == report["dataset_sha256"]
    assert manifest["approval"]["audit_report_sha256"] == written["audit_report_sha256"]
    assert "persona_audit" not in manifest["remaining_gates"]
    assert "persona_training_gate" in manifest["remaining_gates"]
    stored = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert stored["training_start_allowed"] is True
    assert audit_persona_dataset(out)["ok"] is True
