"""Модель последствий: предсказать, что выйдет из её действия.

Это маленький предиктор на журнале решений и исходов (`outcomes.py`):
`(действие, состояние) → ожидаемый исход`. Он нужен для трёх вещей:

- политика: сравнивать варианты по ожидаемому исходу, а не по правилам;
- планировщик: оценивать последствия до того, как она их сделала;
- консолидация: проверять схемы не на красоте, а на предсказательной силе.

Модель сознательно простая: гребневая регрессия на признаках состояния и
действия. Она не «понимает» человека, она оценивает, что обычно бывало
после похожих её действий. На малых данных это честнее, чем большая сеть.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..emotions.core import EMOTIONS
from .outcomes import pairs

ARTIFACT_VERSION = 1
ACTIONS = ("answer", "ask", "act", "silent", "defer", "remember")
LABELS = tuple(sorted(EMOTIONS))
NUMERIC = ("significance", "trust", "curiosity", "energy", "confidence")
# Признаки: константа, действие one-hot, метка one-hot, числовые состояния.
FEATURE_NAMES = (
    "bias",
    *(f"action:{name}" for name in ACTIONS),
    *(f"label:{name}" for name in LABELS),
    *NUMERIC,
)
DIM = len(FEATURE_NAMES)


def vectorize(decision: dict[str, Any]) -> np.ndarray:
    """Превратить запись решения в вектор признаков."""
    row = np.zeros(DIM, dtype=np.float64)
    row[0] = 1.0
    offset = 1
    action = str(decision.get("action") or "")
    for index, name in enumerate(ACTIONS):
        if action == name:
            row[offset + index] = 1.0
    offset += len(ACTIONS)
    label = str(decision.get("label") or "")
    for index, name in enumerate(LABELS):
        if label == name:
            row[offset + index] = 1.0
    offset += len(LABELS)
    for index, name in enumerate(NUMERIC):
        row[offset + index] = float(decision.get(name) or 0.0)
    return row


@dataclass
class ConsequenceReport:
    examples: int
    val_examples: int
    mae: float
    baseline_mae: float
    improved: bool
    path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "examples": self.examples,
            "val_examples": self.val_examples,
            "mae": round(self.mae, 4),
            "baseline_mae": round(self.baseline_mae, 4),
            "improved": self.improved,
            "path": str(self.path) if self.path else None,
            "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }


class ConsequenceModel:
    """Гребневая регрессия: ожидаемый исход действия и неопределённость."""

    def __init__(self) -> None:
        self.weights: np.ndarray | None = None
        self.residual_std: float = 0.0
        self.examples: int = 0
        self.trained_at: float = 0.0

    @property
    def ready(self) -> bool:
        return self.weights is not None

    def fit(self, decisions: list[dict[str, Any]], scores: list[float], *, ridge: float = 1.0) -> None:
        if len(decisions) < 2:
            raise ValueError("слишком мало данных")
        matrix = np.stack([vectorize(item) for item in decisions])
        target = np.asarray(scores, dtype=np.float64)
        regularizer = np.eye(DIM) * float(ridge)
        regularizer[0, 0] = 0.0  # константу не штрафуем
        self.weights = np.linalg.solve(
            matrix.T @ matrix + regularizer, matrix.T @ target
        )
        residuals = target - matrix @ self.weights
        self.residual_std = float(np.std(residuals))
        self.examples = len(decisions)
        self.trained_at = time.time()

    def predict(self, decision: dict[str, Any]) -> tuple[float, float]:
        """Ожидаемый исход и неопределённость (стандартное отклонение)."""
        if not self.ready:
            raise ValueError("модель не обучена")
        value = float(vectorize(decision) @ self.weights)
        return max(-1.0, min(1.0, value)), self.residual_std

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": ARTIFACT_VERSION,
            "weights": self.weights.tolist() if self.weights is not None else [],
            "residual_std": self.residual_std,
            "examples": self.examples,
            "trained_at": self.trained_at,
            "feature_names": list(FEATURE_NAMES),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ConsequenceModel:
        model = cls()
        if int(raw.get("version", 0)) != ARTIFACT_VERSION:
            return model
        weights = raw.get("weights") or []
        if len(weights) != DIM:
            return model
        model.weights = np.asarray(weights, dtype=np.float64)
        model.residual_std = float(raw.get("residual_std") or 0.0)
        model.examples = int(raw.get("examples") or 0)
        model.trained_at = float(raw.get("trained_at") or 0.0)
        return model

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> ConsequenceModel:
        if not path.exists():
            return cls()
        try:
            return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            return cls()


def _split_time_ordered(
    items: list[dict[str, Any]], val_share: float
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Делим по времени: иначе похожие ходы попадут и в обучение, и в проверку."""
    ordered = sorted(items, key=lambda item: float(item["decision"].get("ts") or 0.0))
    cut = max(1, int(len(ordered) * (1.0 - val_share)))
    if cut >= len(ordered):
        cut = max(1, len(ordered) - 1)
    return ordered[:cut], ordered[cut:]


def train(
    conn: Any,
    out_path: Path,
    *,
    min_examples: int = 12,
    val_share: float = 0.25,
    ridge: float = 1.0,
    min_improvement: float = 0.02,
) -> ConsequenceReport | None:
    """Обучить модель последствий на журнале и записать артефакт.

    Возвращает None, если данных мало. Артефакт пишется всегда, но метрика
    `improved` показывает, стал ли предиктор лучше наивного «всегда среднее»:
    без этого улучшения использовать его для решений рано.
    """
    items = pairs(conn, limit=5000)
    if len(items) < min_examples:
        return None
    train_items, val_items = _split_time_ordered(items, val_share)
    if not val_items:
        val_items = train_items
    decisions = [item["decision"] for item in train_items]
    scores = [float(item["outcome"].get("score") or 0.0) for item in train_items]
    model = ConsequenceModel()
    model.fit(decisions, scores, ridge=ridge)

    val_decisions = [item["decision"] for item in val_items]
    val_scores = np.asarray(
        [float(item["outcome"].get("score") or 0.0) for item in val_items]
    )
    predicted = np.asarray([model.predict(item)[0] for item in val_decisions])
    mae = float(np.mean(np.abs(predicted - val_scores)))
    baseline = float(np.mean(val_scores)) if len(val_scores) else 0.0
    baseline_mae = float(np.mean(np.abs(val_scores - baseline))) if len(val_scores) else 0.0
    improved = mae + float(min_improvement) < baseline_mae

    model.save(out_path)
    report = ConsequenceReport(
        examples=len(items),
        val_examples=len(val_items),
        mae=mae,
        baseline_mae=baseline_mae,
        improved=improved,
        path=out_path,
    )
    metrics_path(out_path).write_text(
        json.dumps(report.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report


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
