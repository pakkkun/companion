"""Обучаемый shadow-критик гипотез на реальных исходах проверки.

Целевая метка — не уверенность генератора и не эвристическая оценка мысли,
а фактический исход: человек подтвердил или отклонил её вопрос. Модель
обучается на ранних исходах и проверяется на более поздних.

Даже после прохождения гейта она только добавляет вероятность подтверждения
в `deliberation`. Она не разрешает обучение, не отменяет ошибки reflection и
не выбирает действия. Без доказанного улучшения артефакт игнорируется.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .concepts import _HashingEncoder, _tokens

ARTIFACT_VERSION = 1
HASH_DIM = 256
NUMERIC_DIM = 8
DIM = NUMERIC_DIM + HASH_DIM


def vectorize(item: dict[str, Any]) -> np.ndarray:
    """Признаки, доступные до ответа человека, без текста его реакции."""
    row = np.zeros(DIM, dtype=np.float64)
    row[0] = 1.0
    row[1] = 1.0 if item.get("origin") == "definition" else 0.0
    row[2] = max(0.0, min(1.0, float(item.get("confidence") or 0.0)))
    row[3] = min(1.0, int(item.get("attempts") or 0) / 5.0)
    row[4] = min(1.0, len(item.get("evidence") or []) / 3.0)
    row[5] = 1.0 if str(item.get("inquiry") or "").strip() else 0.0
    statement = " ".join(str(item.get("statement") or "").split())
    row[6] = min(1.0, len(statement) / 500.0)
    row[7] = min(1.0, len(_tokens(statement)) / 40.0)
    row[NUMERIC_DIM:] = _HashingEncoder(HASH_DIM)._vector(statement)
    return row


@dataclass
class ThoughtCriticReport:
    examples: int
    val_examples: int
    accuracy: float
    baseline_accuracy: float
    brier: float
    baseline_brier: float
    improved: bool
    path: Path

    def to_dict(self) -> dict[str, Any]:
        return {
            "examples": self.examples,
            "val_examples": self.val_examples,
            "accuracy": round(self.accuracy, 4),
            "baseline_accuracy": round(self.baseline_accuracy, 4),
            "brier": round(self.brier, 4),
            "baseline_brier": round(self.baseline_brier, 4),
            "improved": self.improved,
            "path": str(self.path),
            "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }


class ThoughtCriticModel:
    """Небольшая гребневая модель вероятности подтверждения гипотезы."""

    def __init__(self) -> None:
        self.weights: np.ndarray | None = None
        self.examples = 0
        self.trained_at = 0.0

    @property
    def ready(self) -> bool:
        return self.weights is not None

    def fit(self, items: list[dict[str, Any]], *, ridge: float = 3.0) -> None:
        if len(items) < 2:
            raise ValueError("слишком мало исходов")
        matrix = np.stack([vectorize(item) for item in items])
        target = np.asarray(
            [1.0 if item.get("status") == "confirmed" else 0.0 for item in items]
        )
        regularizer = np.eye(DIM) * float(ridge)
        regularizer[0, 0] = 0.0
        self.weights = np.linalg.solve(matrix.T @ matrix + regularizer, matrix.T @ target)
        self.examples = len(items)
        self.trained_at = time.time()

    def predict(self, item: dict[str, Any]) -> float:
        if not self.ready:
            raise ValueError("критик ещё не обучен")
        value = float(vectorize(item) @ self.weights)
        return max(0.0, min(1.0, value))

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": ARTIFACT_VERSION,
            "weights": self.weights.tolist() if self.weights is not None else [],
            "examples": self.examples,
            "trained_at": self.trained_at,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ThoughtCriticModel:
        model = cls()
        if int(raw.get("version", 0)) != ARTIFACT_VERSION:
            return model
        weights = raw.get("weights") or []
        if len(weights) != DIM:
            return model
        model.weights = np.asarray(weights, dtype=np.float64)
        model.examples = int(raw.get("examples") or 0)
        model.trained_at = float(raw.get("trained_at") or 0.0)
        return model

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        temporary.replace(path)

    @classmethod
    def load(cls, path: Path) -> ThoughtCriticModel:
        if not path.exists():
            return cls()
        try:
            return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            return cls()


def metrics_path(model_path: Path) -> Path:
    return model_path.with_suffix(".metrics.json")


def load_metrics(model_path: Path) -> dict[str, Any]:
    path = metrics_path(model_path)
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def predict_if_improved(
    model_path: Path, item: dict[str, Any]
) -> dict[str, float] | None:
    """Shadow-оценка только после гейта; иначе её как будто и нет."""
    if not load_metrics(model_path).get("improved"):
        return None
    model = ThoughtCriticModel.load(model_path)
    if not model.ready:
        return None
    return {"confirmation_probability": round(model.predict(item), 4)}


def train_items(
    items: list[dict[str, Any]],
    out_path: Path,
    *,
    min_examples: int = 16,
    val_share: float = 0.25,
    ridge: float = 3.0,
) -> ThoughtCriticReport | None:
    """Обучить на ранних исходах и проверить на поздних, без случайного split."""
    ordered = sorted(items, key=lambda item: float(item.get("updated_at") or 0.0))
    ordered = [item for item in ordered if item.get("status") in {"confirmed", "rejected"}]
    if len(ordered) < min_examples:
        return None
    cut = max(1, int(len(ordered) * (1.0 - val_share)))
    cut = min(cut, len(ordered) - 1)
    train_items, val_items = ordered[:cut], ordered[cut:]
    model = ThoughtCriticModel()
    model.fit(train_items, ridge=ridge)
    predicted = np.asarray([model.predict(item) for item in val_items])
    actual = np.asarray([1.0 if item["status"] == "confirmed" else 0.0 for item in val_items])
    train_target = np.asarray(
        [1.0 if item["status"] == "confirmed" else 0.0 for item in train_items]
    )
    baseline_probability = float(np.mean(train_target))
    baseline = np.full(len(val_items), baseline_probability)
    accuracy = float(np.mean((predicted >= 0.5) == actual))
    baseline_accuracy = float(np.mean((baseline >= 0.5) == actual))
    brier = float(np.mean((predicted - actual) ** 2))
    baseline_brier = float(np.mean((baseline - actual) ** 2))
    # На одноклассовой проверке accuracy вводит в заблуждение: гейт закрыт.
    val_has_both_classes = len(set(actual.tolist())) == 2
    improved = (
        val_has_both_classes
        and accuracy >= baseline_accuracy
        and brier + 0.02 < baseline_brier
    )
    model.save(out_path)
    report = ThoughtCriticReport(
        examples=len(ordered),
        val_examples=len(val_items),
        accuracy=accuracy,
        baseline_accuracy=baseline_accuracy,
        brier=brier,
        baseline_brier=baseline_brier,
        improved=improved,
        path=out_path,
    )
    temporary = metrics_path(out_path).with_suffix(".tmp")
    temporary.write_text(
        json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(metrics_path(out_path))
    return report


def train(
    conn: Any,
    out_path: Path,
    *,
    min_examples: int = 16,
    val_share: float = 0.25,
    ridge: float = 3.0,
) -> ThoughtCriticReport | None:
    from .verification import VerificationLoop

    return train_items(
        VerificationLoop(conn).resolved(),
        out_path,
        min_examples=min_examples,
        val_share=val_share,
        ridge=ridge,
    )
