"""Версионируемая интерпретация физического исхода, не сам исход."""

from __future__ import annotations

from .contracts import Observation, StepResult
from .journal import Appraisal

ALGORITHM_VERSION = "homeostatic-appraisal-v1"


def appraise(
    raw_outcome_id: int, before: Observation, result: StepResult
) -> Appraisal:
    after = result.observation
    energy_delta = after.energy - before.energy
    integrity_delta = after.health - before.health
    score = energy_delta + 2.0 * integrity_delta
    significance = min(
        1.0,
        abs(score) + 0.08 * len(result.events) + (0.04 if not result.accepted else 0.0),
    )
    valence = max(-1.0, min(1.0, score * 2.0))
    arousal = min(1.0, abs(score) * 2.0 + 0.1 * len(result.events))
    if integrity_delta < 0.0:
        label = "тревога"
    elif after.energy < 0.2:
        label = "усталость"
    elif result.events or not result.accepted:
        label = "интерес"
    else:
        label = "спокойно"
    return Appraisal(
        raw_outcome_id=raw_outcome_id,
        algorithm_version=ALGORITHM_VERSION,
        homeostatic_score=round(score, 6),
        significance=round(significance, 6),
        valence=round(valence, 6),
        arousal=round(arousal, 6),
        label=label,
        pad_deltas=(valence, arousal, -0.2 if integrity_delta < 0.0 else 0.0),
    )


__all__ = ["ALGORITHM_VERSION", "appraise"]
