"""Изолированный цикл симуляции без Router, Dialogue и реальных инструментов."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ..cognition.core import CognitiveCore
from ..db.db import transaction
from .appraisal import appraise
from .contracts import EmbodiedWorld, Observation, StepResult
from .journal import Appraisal, ExperienceJournal
from .policy import InternalPolicy, PolicyDecision

ShadowAdvisor = Callable[[Observation, PolicyDecision], dict[str, Any]]


@dataclass(frozen=True)
class RuntimeStep:
    sensor_id: int
    decision_id: int
    raw_outcome_id: int
    appraisal_id: int
    decision: PolicyDecision
    result: StepResult
    appraisal: Appraisal


class SimulationRuntime:
    """Один шаг атомарен для БД и reference-мира, включая откат снимка."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        world: EmbodiedWorld,
        policy: InternalPolicy,
        cognition: CognitiveCore,
        *,
        journal: ExperienceJournal | None = None,
        shadow_advisor: ShadowAdvisor | None = None,
    ) -> None:
        self.conn = conn
        self.world = world
        self.policy = policy
        self.cognition = cognition
        self.journal = journal or ExperienceJournal(conn)
        self.shadow_advisor = shadow_advisor

    def step(self, selected: PolicyDecision | None = None) -> RuntimeStep:
        before = self.world.observe()
        snapshot = self.world.snapshot()
        cognitive = self.cognition.load(self.conn)
        if selected is None:
            recalled = self.journal.recall(before)
            decision = self.policy.decide(before, cognitive, recalled)
        else:
            decision = selected
        shadow = (
            self.shadow_advisor(before, decision)
            if self.shadow_advisor is not None and decision.control_mode == "deliberative"
            else None
        )
        try:
            with transaction(self.conn):
                sensor_id = self.journal.append_sensor(before)
                decision_id = self.journal.append_decision(
                    sensor_id=sensor_id,
                    frame=before,
                    decision=decision,
                    shadow=shadow,
                )
                result = self.world.step(decision.command)
                raw_id = self.journal.append_raw(
                    sensor_id=sensor_id,
                    decision_id=decision_id,
                    before=before,
                    action=decision.command,
                    result=result,
                )
                interpretation = appraise(raw_id, before, result)
                appraisal_id = self.journal.append_appraisal(interpretation)
                self.cognition.apply_event(
                    self.conn,
                    label=interpretation.label,
                    significance=interpretation.significance,
                    deltas=interpretation.pad_deltas,
                    summary=f"sim.raw:{raw_id}",
                    now=result.observation.sim_time,
                )
        except Exception:
            self.world.restore(snapshot)
            raise
        return RuntimeStep(
            sensor_id=sensor_id,
            decision_id=decision_id,
            raw_outcome_id=raw_id,
            appraisal_id=appraisal_id,
            decision=decision,
            result=result,
            appraisal=interpretation,
        )


__all__ = ["RuntimeStep", "SimulationRuntime"]
