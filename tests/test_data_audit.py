"""Стратифицированный аудит и явное одобрение verified-corpus."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from companion.embodiment import SimpleWorld
from companion.embodiment.data_audit import (
    AuditError,
    approve_dataset,
    audit_dataset,
    write_audit_report,
)
from companion.embodiment.distillation import build_dataset, write_dataset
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


async def _dataset_out(tmp_path: Path, action_format: str = "json") -> Path:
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
    dataset = build_dataset(
        report,
        validation_episodes={"teacher-inspect-good"},
        test_episodes={"teacher-lift-good"},
        action_format=action_format,
    )
    out = tmp_path / "dataset"
    source = tmp_path / "report.json"
    source.write_text(json.dumps(report), encoding="utf-8")
    write_dataset(dataset, out, source_report=source)
    return out


async def test_audit_selects_stratified_sample_and_keeps_training_closed(tmp_path: Path):
    out = await _dataset_out(tmp_path)
    report = audit_dataset(out, sample_per_stratum=1)
    assert report["ok"] is True
    assert report["dataset_sha256"] == json.loads(
        (out / "manifest.json").read_text(encoding="utf-8")
    )["dataset_sha256"]
    assert {item["split"] for item in report["strata"]} == {
        "train",
        "validation",
        "test",
    }
    sample = report["sample"]
    assert {item["split"] for item in sample} == {"train", "validation", "test"}
    assert len({item["example_id"] for item in sample}) == len(sample)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["training_start_allowed"] is False
    saved = write_audit_report(report, tmp_path / "audit.json")
    assert saved["ok"] is True
    assert saved["audit_report_sha256"] == hashlib.sha256(
        (tmp_path / "audit.json").read_bytes()
    ).hexdigest()


async def test_audit_accepts_compact_action_format(tmp_path: Path):
    out = await _dataset_out(tmp_path, action_format="compact")
    report = audit_dataset(out, sample_per_stratum=1)
    assert report["ok"] is True, report.get("failed_checks")
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["action_format"] == "compact"
    rows = (out / "trajectories.jsonl").read_text(encoding="utf-8").splitlines()
    first = json.loads(rows[0])
    assert not first["target"].startswith("{")


async def test_approval_requires_confirm_and_matching_audit(tmp_path: Path):
    out = await _dataset_out(tmp_path)
    audit_path = tmp_path / "audit.json"
    write_audit_report(audit_dataset(out), audit_path)
    with pytest.raises(AuditError, match="confirm"):
        approve_dataset(
            out, audit_report_path=audit_path, reviewer="owner", confirm=False
        )
    manifest = approve_dataset(
        out, audit_report_path=audit_path, reviewer="owner", confirm=True
    )
    assert manifest["training_start_allowed"] is True
    assert manifest["approval"]["status"] == "approved"
    assert manifest["approval"]["reviewer"] == "owner"
    assert manifest["approval"]["dataset_sha256"] == manifest["dataset_sha256"]
    assert manifest["approval"]["audit_report_sha256"] == hashlib.sha256(
        audit_path.read_bytes()
    ).hexdigest()


async def test_audit_detects_tampering_and_hidden_properties(tmp_path: Path):
    out = await _dataset_out(tmp_path)
    data_path = out / "trajectories.jsonl"
    examples = [
        json.loads(line)
        for line in data_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    examples[0]["messages"][-1]["content"] = json.dumps(
        {"observation": {"visible": [{"edible": True}]}}, ensure_ascii=False
    )
    payload = "".join(
        json.dumps(item, ensure_ascii=False) + "\n" for item in examples
    ).encode("utf-8")
    data_path.write_bytes(payload)
    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["dataset_sha256"] = hashlib.sha256(payload).hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    report = audit_dataset(out)
    assert report["ok"] is False
    failed = {item["name"] for item in report["checks"] if not item["ok"]}
    assert "row_integrity" in failed
    detail = next(item for item in report["checks"] if item["name"] == "row_integrity")
    assert detail["detail"]["problem_count"] > 0


async def test_inspected_event_may_reveal_properties(tmp_path: Path):
    out = await _dataset_out(tmp_path)
    data_path = out / "trajectories.jsonl"
    manifest_path = out / "manifest.json"
    examples = [
        json.loads(line)
        for line in data_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    examples[0]["messages"][-1]["content"] = json.dumps(
        {
            "accepted": True,
            "reason": "inspected",
            "events": [
                {
                    "kind": "inspected",
                    "detail": "properties_observed",
                    "entity_id": "entity-a",
                    "data": {"edible": True, "mass": 0.2},
                }
            ],
            "next_observation": {"visible": []},
        }
    )

    def _write_sha() -> None:
        payload = "".join(
            json.dumps(item, ensure_ascii=False) + "\n" for item in examples
        ).encode("utf-8")
        data_path.write_bytes(payload)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["dataset_sha256"] = hashlib.sha256(payload).hexdigest()
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    _write_sha()
    assert audit_dataset(out)["ok"] is True
    examples[0]["messages"][-1]["content"] = json.dumps(
        {
            "accepted": True,
            "reason": "contact",
            "events": [
                {
                    "kind": "contact",
                    "detail": "leak",
                    "data": {"edible": True},
                }
            ],
            "next_observation": {},
        }
    )
    _write_sha()
    report = audit_dataset(out)
    assert report["ok"] is False


async def test_approve_rejects_audit_for_changed_dataset(tmp_path: Path):
    out = await _dataset_out(tmp_path)
    audit_path = tmp_path / "audit.json"
    write_audit_report(audit_dataset(out), audit_path)
    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["source_report_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(AuditError, match="повторная проверка|изменился"):
        approve_dataset(
            out, audit_report_path=audit_path, reviewer="owner", confirm=True
        )
    assert (
        json.loads(manifest_path.read_text(encoding="utf-8"))[
            "training_start_allowed"
        ]
        is False
    )
