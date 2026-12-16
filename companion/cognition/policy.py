"""Советник политики: оценить варианты действия по её прошлому опыту.

Это не новый исполнительный контроллер и не источник приказов. В shadow mode
советник только вычисляет ожидаемые исходы для нескольких действий и
сохраняет контрфактики рядом с фактическим решением. По этим записям можно
проверить, была бы другая политика лучше, прежде чем менять поведение.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .consequences import ConsequenceModel, load_metrics

DEFAULT_ACTIONS = ("answer", "ask", "silent")


@dataclass(frozen=True)
class PolicyCandidate:
    """Ожидание исхода для одного варианта."""

    action: str
    expected: float
    uncertainty: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "expected": round(self.expected, 4),
            "uncertainty": round(self.uncertainty, 4),
        }


@dataclass(frozen=True)
class PolicyAdvice:
    """Совет, который ничего не решает за неё."""

    current_action: str
    recommended_action: str
    candidates: tuple[PolicyCandidate, ...] = field(default_factory=tuple)
    mode: str = "shadow"

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "current_action": self.current_action,
            "recommended_action": self.recommended_action,
            "candidates": [item.to_dict() for item in self.candidates],
        }


class PolicyAdvisor:
    """Оценщик вариантов на модели последствий с горячей подменой артефакта."""

    def __init__(self, model_path: Path) -> None:
        self.model_path = model_path
        self._model: ConsequenceModel | None = None
        self._stamp = 0

    def _load(self) -> ConsequenceModel | None:
        if not self.model_path.exists():
            return None
        metrics = load_metrics(self.model_path)
        if not metrics.get("improved"):
            return None
        stamp = self.model_path.stat().st_mtime_ns
        if self._model is None or self._stamp != stamp:
            self._model = ConsequenceModel.load(self.model_path)
            self._stamp = stamp
        return self._model if self._model.ready else None

    def advise(
        self,
        features: dict[str, Any],
        *,
        current_action: str = "",
        actions: tuple[str, ...] = DEFAULT_ACTIONS,
    ) -> PolicyAdvice | None:
        """Оценить варианты, не меняя исходное решение и его признаки."""
        model = self._load()
        if model is None:
            return None
        candidates: list[PolicyCandidate] = []
        for action in actions:
            candidate_features = dict(features)
            candidate_features["action"] = action
            expected, uncertainty = model.predict(candidate_features)
            candidates.append(
                PolicyCandidate(
                    action=action,
                    expected=expected,
                    uncertainty=uncertainty,
                )
            )
        if not candidates:
            return None
        recommended = max(candidates, key=lambda item: item.expected)
        return PolicyAdvice(
            current_action=current_action,
            recommended_action=recommended.action,
            candidates=tuple(candidates),
        )
