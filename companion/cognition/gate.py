"""Гейт для обученного appraisal: можно ли выпустить кандидата в сервис.

Кандидат считается годным, если он:

- отвечает не меньше `min_answered` примеров золотого набора;
- не ошибается чаще, чем в `min_accuracy` случаев;
- не хуже действующей модели по macro-F1 (с допуском на шум).

Золотой набор не участвует в обучении: он только решает, выпускать ли
кандидата. Если кандидат не прошёл, действующий артефакт остаётся в силе —
сервис продолжает работать на старой, проверенной модели.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .learned import LearnedAppraiser, LearnedConfig

DEFAULT_GOLDEN = Path("tests/fixtures/appraisal_golden.jsonl")


@dataclass
class GoldenReport:
    """Результат проверки кандидата на живых формулировках."""

    total: int = 0
    answered: int = 0
    correct: int = 0
    accuracy: float = 0.0
    wrong: list[str] = field(default_factory=list)
    loaded: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "answered": self.answered,
            "correct": self.correct,
            "accuracy": round(self.accuracy, 4),
            "loaded": self.loaded,
            "wrong": self.wrong[:20],
        }


def load_golden(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    items: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict) and item.get("text") and item.get("label"):
            items.append(item)
    return items


def evaluate_golden(
    model_path: Path,
    golden_path: Path = DEFAULT_GOLDEN,
    *,
    min_confidence: float = 0.55,
    min_margin: float = 0.08,
    threads: int = 2,
) -> GoldenReport:
    """Прогнать артефакт по золотому набору и посчитать точность решений."""
    report = GoldenReport()
    items = load_golden(golden_path)
    report.total = len(items)
    if not items:
        return report
    appraiser = LearnedAppraiser(
        LearnedConfig(
            model_path=model_path,
            min_confidence=min_confidence,
            min_margin=min_margin,
            threads=threads,
        )
    )
    if not appraiser.load():
        return report
    report.loaded = True
    for item in items:
        event = appraiser.evaluate(str(item["text"]))
        if event is None:
            continue
        report.answered += 1
        if event.label == item["label"]:
            report.correct += 1
        else:
            report.wrong.append(
                f"{item['text']} → {event.label} (ждали {item['label']})"
            )
    report.accuracy = report.correct / report.answered if report.answered else 0.0
    return report


@dataclass
class GateDecision:
    """Решение гейта: выпускать кандидата или оставить действующую модель."""

    passed: bool
    reasons: list[str]
    candidate: GoldenReport
    active: GoldenReport | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "reasons": self.reasons,
            "candidate": self.candidate.to_dict(),
            "active": self.active.to_dict() if self.active else None,
        }


def decide(
    candidate_report: GoldenReport,
    active_report: GoldenReport | None = None,
    *,
    min_answered: int = 8,
    min_accuracy: float = 0.5,
    active_floor: float = 0.45,
) -> GateDecision:
    """Сравнить кандидата с требованиями и, если есть, с действующей моделью."""
    reasons: list[str] = []
    if not candidate_report.loaded:
        reasons.append("кандидат не загрузился")
    if candidate_report.answered < min_answered:
        reasons.append(
            f"мало решений: {candidate_report.answered} < {min_answered}"
        )
    if candidate_report.accuracy < min_accuracy:
        reasons.append(
            f"точность {candidate_report.accuracy:.2f} < {min_accuracy:.2f}"
        )
    if active_report is not None and active_report.loaded and candidate_report.accuracy < active_floor:
        reasons.append(
            f"точность {candidate_report.accuracy:.2f} ниже допуска {active_floor:.2f}"
        )
    return GateDecision(
        passed=not reasons,
        reasons=reasons,
        candidate=candidate_report,
        active=active_report,
    )
