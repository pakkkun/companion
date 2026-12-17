"""Live-планировщик: быстрые реакции отдельно от медленного осмысления."""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, replace

from .contracts import BodyAction, Observation, StepResult, Vec3
from .policy import HomeostaticPolicy, InternalPolicy, PolicyDecision
from .runtime import RuntimeStep, SimulationRuntime


class ReactiveSupervisor:
    """Срочность из физических событий, без памяти, shadow и LLM."""

    def decide(
        self, previous: StepResult | None, current: Observation
    ) -> PolicyDecision | None:
        if current.energy <= 0.15:
            return self._decision(
                BodyAction("rest"), 2.0, ("critical_energy", "reactive_interrupt")
            )
        integrity_event = any(
            event.kind == "integrity_changed" for event in (previous.events if previous else ())
        )
        integrity_drop = bool(
            previous and current.health < previous.observation.health
        )
        if not current.contacts and not integrity_event and not integrity_drop:
            return None
        entity_ids = set(current.contacts)
        if previous:
            entity_ids.update(
                event.entity_id
                for event in previous.events
                if event.kind == "integrity_changed" and event.entity_id
            )
        direction = Vec3(-math.cos(current.heading), -math.sin(current.heading))
        for entity in current.visible:
            if entity.entity_id in entity_ids:
                direction = entity.relative.scaled(-1.0)
                break
        return self._decision(
            BodyAction("move", direction=direction),
            1.5 + (previous.observation.health - current.health if previous else 0.0),
            ("integrity_protection", "reactive_interrupt"),
        )

    @staticmethod
    def _decision(
        command: BodyAction, score: float, reasons: tuple[str, ...]
    ) -> PolicyDecision:
        return PolicyDecision(
            command=command,
            baseline_scores={command.verb: score},
            reason_codes=reasons,
            confidence=1.0,
            policy_version="reactive-safety-v1",
            control_mode="reactive",
        )


@dataclass(frozen=True)
class LiveStep:
    runtime_step: RuntimeStep
    latency_ms: float
    interrupted: bool = False


class LiveSimulation:
    """Fixed-rate запуск; wall clock влияет только на расписание и метрики."""

    def __init__(
        self,
        runtime: SimulationRuntime,
        *,
        reactive_policy: InternalPolicy | None = None,
        supervisor: ReactiveSupervisor | None = None,
        deliberative_every: int = 10,
    ) -> None:
        if deliberative_every < 1:
            raise ValueError("deliberative_every должен быть положительным")
        self.runtime = runtime
        self.reactive_policy = reactive_policy or HomeostaticPolicy()
        self.supervisor = supervisor or ReactiveSupervisor()
        self.deliberative_every = deliberative_every
        self._index = 0
        self._last: RuntimeStep | None = None
        self._latencies: list[float] = []
        self._interrupts = 0

    def step(self) -> LiveStep:
        started = time.perf_counter()
        current = self.runtime.world.observe()
        urgent = self.supervisor.decide(self._last.result if self._last else None, current)
        if urgent is not None:
            step = self.runtime.step(urgent)
        elif self._index % self.deliberative_every == 0:
            step = self.runtime.step()
        else:
            cognitive = self.runtime.cognition.load(self.runtime.conn)
            decision = self.reactive_policy.decide(current, cognitive, [])
            step = self.runtime.step(replace(decision, control_mode="reactive"))
        self._index += 1
        self._last = step
        self._interrupts += urgent is not None
        latency = round((time.perf_counter() - started) * 1000.0, 4)
        self._latencies.append(latency)
        return LiveStep(step, latency, interrupted=urgent is not None)

    def metrics(self) -> dict[str, float | int]:
        """Задержка измеряется отдельно для оценки переноса между backend."""
        ordered = sorted(self._latencies)
        p95_index = max(0, math.ceil(len(ordered) * 0.95) - 1)
        return {
            "steps": len(ordered),
            "interrupts": self._interrupts,
            "mean_latency_ms": round(sum(ordered) / len(ordered), 4) if ordered else 0.0,
            "p95_latency_ms": ordered[p95_index] if ordered else 0.0,
            "max_latency_ms": ordered[-1] if ordered else 0.0,
        }

    async def run(
        self,
        *,
        steps: int | None = None,
        hz: float = 20.0,
        stop: asyncio.Event | None = None,
    ) -> AsyncIterator[LiveStep]:
        if hz <= 0.0:
            raise ValueError("hz должен быть положительным")
        interval = 1.0 / hz
        count = 0
        while steps is None or count < steps:
            if stop is not None and stop.is_set():
                break
            started = time.perf_counter()
            yield self.step()
            count += 1
            await asyncio.sleep(max(0.0, interval - (time.perf_counter() - started)))


__all__ = ["LiveSimulation", "LiveStep", "ReactiveSupervisor"]
