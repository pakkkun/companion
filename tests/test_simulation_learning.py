"""Shadow-консолидация причинных схем и Obsidian-проекция."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from companion.cognition.core import CognitiveCore
from companion.config import load_config
from companion.db.db import connect, get_kv, init_db
from companion.embodiment import BodyAction, SimpleWorld, StepResult
from companion.embodiment.journal import Appraisal, ExperienceJournal
from companion.embodiment.learning import SHADOW_KIND, propose_schemas
from companion.embodiment.policy import HomeostaticPolicy, PolicyDecision
from companion.embodiment.runtime import SimulationRuntime
from companion.embodiment.vault import VaultRenderer


@pytest.fixture()
def conn(tmp_path: Path):
    connection = connect(tmp_path / "learning.db")
    init_db(connection)
    yield connection
    connection.close()


def _episode(journal: ExperienceJournal, index: int, score: float, verb="consume"):
    frame = replace(
        SimpleWorld().reset(episode_id=f"episode-{index}"),
        tick=index,
        sim_time=float(index),
        energy=0.5,
    )
    sensor_id = journal.append_sensor(frame)
    decision = PolicyDecision(
        command=BodyAction(verb, entity_id="entity-a" if verb == "consume" else ""),
        baseline_scores={verb: 1.0},
        reason_codes=("test",),
        confidence=1.0,
    )
    decision_id = journal.append_decision(
        sensor_id=sensor_id, frame=frame, decision=decision, shadow=None
    )
    result = StepResult(
        observation=replace(frame, energy=frame.energy + score),
        accepted=True,
        reason="tested",
    )
    raw_id = journal.append_raw(
        sensor_id=sensor_id,
        decision_id=decision_id,
        before=frame,
        action=decision.command,
        result=result,
    )
    appraisal_id = journal.append_appraisal(
        Appraisal(
            raw_outcome_id=raw_id,
            algorithm_version="test-v1",
            homeostatic_score=score,
            significance=0.5,
            valence=score,
            arousal=0.2,
            label="интерес",
            pad_deltas=(score, 0.2, 0.0),
        )
    )
    return raw_id, appraisal_id


def test_training_pairs_preserve_actual_ids_and_algorithm_version(conn):
    journal = ExperienceJournal(conn)
    raw_id, appraisal_id = _episode(journal, 1, 0.3)
    item = journal.training_pairs()[0]
    assert item["raw_outcome_id"] == raw_id
    assert item["appraisal_id"] == appraisal_id
    assert item["algorithm_version"] == "test-v1"
    assert item["outcome"]["accepted"] is True
    assert item["decision"]["label"] == "cyan_prism"
    assert journal.training_pairs(after_raw_id=raw_id) == []


def test_shadow_schemas_use_disjoint_episodes_and_never_activate(conn, tmp_path: Path):
    journal = ExperienceJournal(conn)
    for index in range(24):
        if 12 <= index < 16 or index >= 22:
            _episode(journal, index, -0.2, verb="rest")
        else:
            _episode(journal, index, 0.3)
    report = propose_schemas(conn, min_support=4)
    assert report["train_episodes"] == 18
    assert report["validation_episodes"] == 6
    assert report["accepted"]
    assert any(item["action"] == "consume" for item in report["accepted"])
    assert report["promotion_allowed"] is False
    stored = json.loads(
        conn.execute(
            "SELECT payload FROM machine_observations WHERE kind = ?",
            (SHADOW_KIND,),
        ).fetchone()["payload"]
    )
    assert stored["mode"] == "shadow"
    assert get_kv(conn, "cognition.schemas") is None
    vault = VaultRenderer(tmp_path / "vault")
    vault.project_shadow(report)
    notes = list((tmp_path / "vault" / "schemas").glob("*.md"))
    assert notes
    assert "status: \"shadow\"" in notes[0].read_text(encoding="utf-8")
    assert "[[decisions/" in notes[0].read_text(encoding="utf-8")


def test_one_episode_cannot_leak_into_train_and_validation(conn):
    journal = ExperienceJournal(conn)
    for _ in range(12):
        frame = SimpleWorld().reset(episode_id="shared")
        # Все записи принадлежат одному эпизоду: независимой проверки нет.
        sensor_id = journal.append_sensor(frame)
        decision = PolicyDecision(BodyAction("rest"), {"rest": 1.0}, ("test",), 1.0)
        decision_id = journal.append_decision(
            sensor_id=sensor_id, frame=frame, decision=decision, shadow=None
        )
        result = StepResult(frame, True)
        raw_id = journal.append_raw(
            sensor_id=sensor_id,
            decision_id=decision_id,
            before=frame,
            action=decision.command,
            result=result,
        )
        journal.append_appraisal(
            Appraisal(raw_id, "test-v1", 0.1, 0.1, 0.1, 0.1, "спокойно", (0, 0, 0))
        )
    report = propose_schemas(conn, min_support=4)
    assert report["accepted"] == []
    assert report["validation_examples"] == 0
    assert not conn.execute(
        "SELECT 1 FROM machine_observations WHERE kind = ?", (SHADOW_KIND,)
    ).fetchone()


def test_vault_projects_whole_chain_and_shadow_evidence(conn, tmp_path: Path):
    vault = VaultRenderer(tmp_path / "vault")
    runtime = SimulationRuntime(
        conn,
        SimpleWorld(),
        HomeostaticPolicy(),
        CognitiveCore(load_config().cognition),
        vault=vault,
    )
    step = runtime.step()
    episode = tmp_path / "vault" / "episodes" / f"{step.raw_outcome_id:08d}.md"
    assert episode.exists()
    text = episode.read_text(encoding="utf-8")
    assert f"[[decisions/{step.decision_id:08d}]]" in text
    assert f"[[raw/{step.raw_outcome_id:08d}]]" in text
    assert f"[[appraisals/{step.appraisal_id:08d}]]" in text
    assert (tmp_path / "vault" / "sensors" / f"{step.sensor_id:08d}.md").exists()
    episode.unlink()
    assert vault.rebuild(runtime.journal)["episodes"] == 1
    assert episode.exists()


def test_vault_failure_does_not_roll_back_real_experience(conn):
    class BrokenVault:
        def project_episode(self, chain):
            raise RuntimeError("vault failed")

    runtime = SimulationRuntime(
        conn,
        SimpleWorld(),
        HomeostaticPolicy(),
        CognitiveCore(load_config().cognition),
        vault=BrokenVault(),
    )
    step = runtime.step()
    assert step.result.observation.tick == 1
    assert runtime.journal.chain(step.raw_outcome_id)
