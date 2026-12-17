"""Live-реакции: срочность, прерывание и разделение контуров."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from companion.cognition.core import CognitiveCore
from companion.config import load_config
from companion.db.db import connect, init_db
from companion.embodiment import BodyAction, ObjectSpec, SimpleWorld, Vec3
from companion.embodiment.live import LiveSimulation, ReactiveSupervisor
from companion.embodiment.policy import HomeostaticPolicy, PolicyDecision
from companion.embodiment.runtime import SimulationRuntime


@pytest.fixture()
def conn(tmp_path: Path):
    connection = connect(tmp_path / "live.db")
    init_db(connection)
    yield connection
    connection.close()


def _runtime(conn, policy=None, shadow=None):
    return SimulationRuntime(
        conn,
        SimpleWorld(),
        policy or HomeostaticPolicy(),
        CognitiveCore(load_config().cognition),
        shadow_advisor=shadow,
    )


def test_critical_energy_has_an_immediate_reactive_action():
    frame = replace(SimpleWorld().observe(), energy=0.1)
    decision = ReactiveSupervisor().decide(None, frame)
    assert decision is not None
    assert decision.command.verb == "rest"
    assert decision.control_mode == "reactive"


def test_integrity_event_interrupts_normal_policy_and_retreats(conn):
    class ForwardPolicy:
        calls = 0

        def decide(self, frame, cognitive, recalled):
            self.calls += 1
            return PolicyDecision(
                command=BodyAction("move", direction=Vec3(1, 0)),
                baseline_scores={"forward": 1.0},
                reason_codes=("forward_test",),
                confidence=1.0,
            )

    policy = ForwardPolicy()
    shadow_calls = []
    world = SimpleWorld(
        (ObjectSpec("hazard", "amber_plane", Vec3(0.75, 0), hazard=0.2),)
    )
    runtime = SimulationRuntime(
        conn,
        world,
        policy,
        CognitiveCore(load_config().cognition),
        shadow_advisor=lambda frame, decision: shadow_calls.append(decision.command.verb) or {},
    )
    live = LiveSimulation(runtime, deliberative_every=10)
    collision = live.step()
    retreat = live.step()
    assert not collision.runtime_step.result.accepted
    assert retreat.runtime_step.decision.control_mode == "reactive"
    assert retreat.runtime_step.result.accepted
    assert retreat.runtime_step.result.observation.position.x < 0.0
    assert not collision.interrupted
    assert retreat.interrupted
    assert live.metrics()["interrupts"] == 1
    assert live.metrics()["steps"] == 2
    assert live.metrics()["p95_latency_ms"] >= 0.0
    assert policy.calls == 1
    assert len(shadow_calls) == 1


def test_periodic_deliberation_does_not_run_slow_policy_every_tick(conn):
    class CountingPolicy(HomeostaticPolicy):
        calls = 0

        def decide(self, frame, cognitive, recalled):
            self.calls += 1
            return super().decide(frame, cognitive, recalled)

    policy = CountingPolicy()
    live = LiveSimulation(_runtime(conn, policy=policy), deliberative_every=3)
    first = live.step()
    second = live.step()
    third = live.step()
    fourth = live.step()
    assert first.runtime_step.decision.control_mode == "deliberative"
    assert second.runtime_step.decision.control_mode == "reactive"
    assert third.runtime_step.decision.control_mode == "reactive"
    assert fourth.runtime_step.decision.control_mode == "deliberative"
    assert policy.calls == 2
    decision = json.loads(
        conn.execute(
            "SELECT payload FROM machine_observations WHERE id = ?",
            (second.runtime_step.decision_id,),
        ).fetchone()["payload"]
    )
    assert decision["policy"]["control_mode"] == "reactive"
    assert second.latency_ms >= 0.0


async def test_async_live_run_is_bounded_and_honours_stop(conn):
    live = LiveSimulation(_runtime(conn), deliberative_every=2)
    steps = [item async for item in live.run(steps=4, hz=1000.0)]
    assert len(steps) == 4
    assert all(item.runtime_step.result.observation.tick == index for index, item in enumerate(steps, 1))


async def test_module_cli_runs_only_the_explicit_simulation_db(tmp_path: Path, capsys):
    from companion.db.db import connect
    from companion.embodiment.__main__ import main

    path = tmp_path / "manual.db"
    result = await main(
        [
            "--steps",
            "3",
            "--hz",
            "1000",
            "--db",
            str(path),
            "--vault",
            str(tmp_path / "vault"),
            "--episode",
            "cli-test",
        ]
    )
    assert result == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 4
    assert json.loads(lines[-1])["metrics"]["steps"] == 3
    connection = connect(path)
    try:
        assert connection.execute(
            "SELECT COUNT(*) FROM machine_observations WHERE kind = 'sim.sensor.raw'"
        ).fetchone()[0] == 3
    finally:
        connection.close()


def test_invalid_schedule_is_rejected(conn):
    with pytest.raises(ValueError):
        LiveSimulation(_runtime(conn), deliberative_every=0)
