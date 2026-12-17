"""Быстрая baseline-политика тела: потребности, состояние и прошлые исходы.

Она не использует LLM, не вызывает fit и не принимает shadow-совет как команду.
Сценариев «сначала возьми ключ» здесь нет: кандидаты получают оценку из текущего
состояния, а равные значения разрешаются стабильно для replay.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Protocol

from ..cognition.models import CognitiveState
from .contracts import BodyAction, Observation, Vec3

_INTERACTION_RANGE = 1.6


@dataclass(frozen=True)
class PolicyDecision:
    command: BodyAction
    baseline_scores: dict[str, float]
    reason_codes: tuple[str, ...]
    confidence: float
    policy_version: str = "homeostatic-v1"
    control_mode: str = "deliberative"


class InternalPolicy(Protocol):
    def decide(
        self,
        frame: Observation,
        cognitive: CognitiveState,
        recalled: list[dict[str, Any]],
    ) -> PolicyDecision: ...


@dataclass(frozen=True)
class _Memory:
    attempts: int = 0
    failures: int = 0
    energy_gain: float = 0.0

    @property
    def failure_rate(self) -> float:
        return self.failures / self.attempts if self.attempts else 0.0


def _memory_for(
    recalled: list[dict[str, Any]], verb: str, entity_id: str
) -> _Memory:
    attempts = failures = 0
    energy_gain = 0.0
    for item in recalled:
        action = item.get("action") or {}
        if action.get("verb") != verb or action.get("entity_id") != entity_id:
            continue
        attempts += 1
        failures += not bool(item.get("accepted"))
        before = item.get("before") or {}
        after = item.get("after") or {}
        energy_gain += float(after.get("energy") or 0.0) - float(
            before.get("energy") or 0.0
        )
    return _Memory(attempts, failures, energy_gain)


class HomeostaticPolicy:
    """Дешёвый внутренний выбор без обучения весов внутри шага."""

    def decide(
        self,
        frame: Observation,
        cognitive: CognitiveState,
        recalled: list[dict[str, Any]],
    ) -> PolicyDecision:
        candidates: dict[str, tuple[float, BodyAction, tuple[str, ...]]] = {}
        curiosity = cognitive.affect.curiosity
        energy_need = 1.0 - frame.energy
        self._add(
            candidates,
            "rest",
            1.2 * energy_need + 0.1 * (1.0 - cognitive.affect.energy),
            BodyAction("rest"),
            ("energy_need",),
        )
        self._add(candidates, "wait", 0.001, BodyAction("wait"), ("no_urgency",))
        self._add_turns(frame, candidates, curiosity)
        self._add_moves(frame, candidates, curiosity)
        for entity in frame.visible:
            self._add_entity_actions(
                frame, candidates, recalled, entity.entity_id, entity.distance, curiosity
            )
        return self._choose(candidates)

    @staticmethod
    def _add(
        candidates: dict[str, tuple[float, BodyAction, tuple[str, ...]]],
        key: str,
        score: float,
        command: BodyAction,
        reasons: tuple[str, ...],
    ) -> None:
        candidates[key] = (max(0.0, score), command, reasons)

    def _add_turns(
        self,
        frame: Observation,
        candidates: dict[str, tuple[float, BodyAction, tuple[str, ...]]],
        curiosity: float,
    ) -> None:
        visible_ids = {item.entity_id for item in frame.visible}
        unheard = any(cue.entity_id not in visible_ids for cue in frame.sounds)
        score = 0.05 * curiosity + (0.35 * curiosity if unheard else 0.0)
        reasons = ("curiosity", "unseen_sound") if unheard else ("curiosity",)
        self._add(
            candidates,
            "turn:left",
            score,
            BodyAction("turn", amount=math.pi / 2),
            reasons,
        )
        self._add(
            candidates,
            "turn:right",
            score,
            BodyAction("turn", amount=-math.pi / 2),
            reasons,
        )

    def _add_moves(
        self,
        frame: Observation,
        candidates: dict[str, tuple[float, BodyAction, tuple[str, ...]]],
        curiosity: float,
    ) -> None:
        score = 0.25 * curiosity * max(0.1, frame.health)
        directions = {
            "forward": Vec3(math.cos(frame.heading), math.sin(frame.heading)),
            "back": Vec3(-math.cos(frame.heading), -math.sin(frame.heading)),
            "left": Vec3(math.sin(frame.heading), -math.cos(frame.heading)),
            "right": Vec3(-math.sin(frame.heading), math.cos(frame.heading)),
        }
        for name, direction in directions.items():
            self._add(
                candidates,
                f"move:{name}",
                score,
                BodyAction("move", direction=direction),
                ("explore",),
            )

    def _add_entity_actions(
        self,
        frame: Observation,
        candidates: dict[str, tuple[float, BodyAction, tuple[str, ...]]],
        recalled: list[dict[str, Any]],
        entity_id: str,
        distance: float,
        curiosity: float,
    ) -> None:
        inspected = _memory_for(recalled, "inspect", entity_id)
        consumed = _memory_for(recalled, "consume", entity_id)
        lifted = _memory_for(recalled, "lift", entity_id)
        if distance <= _INTERACTION_RANGE:
            self._add(
                candidates,
                f"inspect:{entity_id}",
                0.5 * curiosity / (1.0 + inspected.attempts),
                BodyAction("inspect", entity_id=entity_id),
                ("reduce_uncertainty",),
            )
            self._add(
                candidates,
                f"consume:{entity_id}",
                1.2 * (1.0 - frame.energy)
                + 0.1 * curiosity
                + min(0.5, consumed.energy_gain)
                - 0.4 * consumed.failure_rate,
                BodyAction("consume", entity_id=entity_id),
                ("energy_need", "episodic_outcome"),
            )
            self._add(
                candidates,
                f"lift:{entity_id}",
                0.15 * curiosity - 0.3 * lifted.failure_rate,
                BodyAction("lift", entity_id=entity_id),
                ("manipulate", "episodic_outcome"),
            )
        else:
            approach = Vec3(
                next(item.relative.x for item in frame.visible if item.entity_id == entity_id),
                next(item.relative.y for item in frame.visible if item.entity_id == entity_id),
            )
            self._add(
                candidates,
                f"approach:{entity_id}",
                0.9 * (1.0 - frame.energy)
                + min(0.5, consumed.energy_gain)
                + 0.08 * curiosity / (1.0 + inspected.attempts),
                BodyAction("move", direction=approach),
                ("energy_need", "approach_signature"),
            )

    @staticmethod
    def _choose(
        candidates: dict[str, tuple[float, BodyAction, tuple[str, ...]]],
    ) -> PolicyDecision:
        ordered = sorted(candidates.items(), key=lambda item: (-item[1][0], item[0]))
        key, (score, command, reasons) = ordered[0]
        margin = score - ordered[1][1][0] if len(ordered) > 1 else score
        scores = {name: round(value[0], 4) for name, value in candidates.items()}
        return PolicyDecision(
            command=command,
            baseline_scores=scores,
            reason_codes=(*reasons, f"winner:{key}"),
            confidence=round(0.5 + min(0.5, margin), 4),
        )


__all__ = ["HomeostaticPolicy", "InternalPolicy", "PolicyDecision"]
