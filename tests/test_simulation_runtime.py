"""Изолированный runtime: журнал, интерпретация, память и откат."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from companion.cognition.core import CognitiveCore
from companion.cognition.models import CognitiveState
from companion.config import load_config
from companion.db.db import connect, init_db
from companion.embodiment import BodyAction, ObjectSpec, SimpleWorld, Vec3
from companion.embodiment.journal import ExperienceJournal
from companion.embodiment.policy import HomeostaticPolicy, PolicyDecision
from companion.embodiment.runtime import SimulationRuntime


@pytest.fixture()
def conn(tmp_path: Path):
    connection = connect(tmp_path / "simulation.db")
    init_db(connection)
    yield connection
    connection.close()


def _runtime(conn, world=None, shadow=None, journal=None):
    return SimulationRuntime(
        conn,
        world or SimpleWorld(),
        HomeostaticPolicy(),
        CognitiveCore(load_config().cognition),
        shadow_advisor=shadow,
        journal=journal,
    )


def test_step_restores_whole_sensor_decision_outcome_appraisal_chain(conn):
    runtime = _runtime(conn)
    step = runtime.step()
    chain = runtime.journal.chain(step.raw_outcome_id)
    assert chain["sensor_id"] == step.sensor_id
    assert chain["decision_id"] == step.decision_id
    assert chain["appraisal_id"] == step.appraisal_id
    assert chain["raw"]["action"]["verb"] == step.decision.command.verb
    assert "score" not in chain["raw"]
    assert "label" not in chain["raw"]
    assert chain["appraisal"]["raw_outcome_id"] == step.raw_outcome_id
    assert chain["appraisal"]["algorithm_version"] == "homeostatic-appraisal-v1"


def test_shadow_is_logged_but_cannot_change_the_command(conn):
    step = _runtime(
        conn,
        shadow=lambda frame, decision: {
            "mode": "shadow",
            "recommended_action": "wait",
        },
    ).step()
    assert step.decision.command.verb != "wait"
    decision = json.loads(
        conn.execute(
            "SELECT payload FROM machine_observations WHERE id = ?",
            (step.decision_id,),
        ).fetchone()["payload"]
    )
    assert decision["policy"]["shadow"]["recommended_action"] == "wait"


def test_internal_energy_need_changes_action_without_a_script(conn):
    policy = HomeostaticPolicy()
    frame = SimpleWorld().observe()
    high = policy.decide(frame, CognitiveState(), [])
    low = policy.decide(replace(frame, energy=0.05), CognitiveState(), [])
    assert high.command.verb != "rest"
    assert low.command.verb == "rest"
    assert low.baseline_scores["rest"] > high.baseline_scores["rest"]


def test_positive_physical_outcome_changes_later_choice(conn):
    world = SimpleWorld()
    world.step(BodyAction("move", direction=Vec3(1, 0)))
    frame = world.observe()
    policy = HomeostaticPolicy()
    without_memory = policy.decide(frame, CognitiveState(), [])
    recalled = [
        {
            "action": {"verb": "consume", "entity_id": "entity-a"},
            "accepted": True,
            "before": {"energy": 0.4},
            "after": {"energy": 0.75},
        }
    ]
    with_memory = policy.decide(frame, CognitiveState(), recalled)
    assert without_memory.command.verb == "inspect"
    assert with_memory.command.verb == "consume"
    assert with_memory.command.entity_id == "entity-a"


def test_hazard_is_raw_first_and_emotion_is_separate_interpretation(conn):
    class MovePolicy:
        def decide(self, frame, cognitive, recalled):
            return PolicyDecision(
                command=BodyAction("move", direction=Vec3(1, 0)),
                baseline_scores={"move": 1.0},
                reason_codes=("test_move",),
                confidence=1.0,
            )

    world = SimpleWorld(
        (ObjectSpec("hazard", "amber_plane", Vec3(0.75, 0), hazard=0.2),)
    )
    runtime = SimulationRuntime(
        conn,
        world,
        MovePolicy(),
        CognitiveCore(load_config().cognition),
    )
    step = runtime.step()
    assert not step.result.accepted
    assert step.result.observation.health == 0.8
    assert step.appraisal.label == "тревога"
    raw = conn.execute(
        "SELECT payload FROM machine_observations WHERE id = ?",
        (step.raw_outcome_id,),
    ).fetchone()["payload"]
    assert "тревога" not in raw
    cognitive = CognitiveCore(load_config().cognition).load(conn)
    assert cognitive.affect.stress > 0.0
    assert cognitive.relationship.trust == 0.55


def test_failed_database_write_restores_world_and_rolls_back_records(conn):
    class BrokenJournal(ExperienceJournal):
        def append_raw(self, **kwargs):
            raise RuntimeError("disk failed")

    runtime = _runtime(conn, journal=BrokenJournal(conn))
    with pytest.raises(RuntimeError, match="disk failed"):
        runtime.step()
    assert runtime.world.observe().position == Vec3()
    assert runtime.world.observe().tick == 0
    assert conn.execute("SELECT COUNT(*) FROM machine_observations").fetchone()[0] == 0


def test_same_seed_and_policy_replay_the_same_commands(conn, tmp_path: Path):
    other = connect(tmp_path / "other.db")
    init_db(other)
    try:
        first = _runtime(conn)
        second = _runtime(other)
        trace_a = []
        trace_b = []
        for _ in range(12):
            step_a = first.step()
            step_b = second.step()
            trace_a.append((step_a.decision.command.to_dict(), step_a.result.observation.to_dict()))
            trace_b.append((step_b.decision.command.to_dict(), step_b.result.observation.to_dict()))
        assert trace_a == trace_b
    finally:
        other.close()
