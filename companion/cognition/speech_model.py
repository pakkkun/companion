"""Собственная модель качества речи: оценить, насколько реплика удалась.

Это не генератор и не замена языковой модели. Модель учится на её собственных
парах «план → реплика → fidelity» и предсказывает, насколько формулировка
сохранила мысль. Такой предиктор можно использовать для reranking retrieval
или для сравнения кандидатов, не выдавая ему право говорить за неё.

Гейт обязателен: если модель не лучше наивного среднего на отложенных
репликах, её оценка не используется.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .concepts import _HashingEncoder
from .speech import SpeechPlan, recent_reports, unsupported_activities

ARTIFACT_VERSION = 3
INTENTS = ("answer", "ask", "act", "silent", "defer", "remember")
TONES = ("спокойно", "тепло", "сдержанно", "коротко и бережно")
HASH_DIM = 256
NUMERIC_DIM = 6
DIM = 1 + len(INTENTS) + len(TONES) + NUMERIC_DIM + HASH_DIM


def _overlap(left: str, right: str) -> float:
    from .concepts import _tokens

    left_words = set(_tokens(left))
    right_words = set(_tokens(right))
    if not left_words or not right_words:
        return 0.0
    return len(left_words & right_words) / len(left_words)


def vectorize(plan: SpeechPlan, reply: str) -> np.ndarray:
    """Признаки плана и формулировки, доступные до принятия решения."""
    row = np.zeros(DIM, dtype=np.float64)
    row[0] = 1.0
    offset = 1
    for index, intent in enumerate(INTENTS):
        if plan.intent == intent:
            row[offset + index] = 1.0
    offset += len(INTENTS)
    for index, tone in enumerate(TONES):
        if plan.tone == tone:
            row[offset + index] = 1.0
    offset += len(TONES)
    row[offset] = max(0.0, min(1.0, plan.uncertainty))
    row[offset + 1] = min(1.0, len(reply) / 500.0)
    row[offset + 2] = _overlap(plan.focus, reply)
    row[offset + 3] = 1.0 if reply.strip() else 0.0
    row[offset + 4] = 1.0 if unsupported_activities(plan, reply) else 0.0
    row[offset + 5] = _overlap(" ".join(plan.evidence), reply)
    row[offset + NUMERIC_DIM : offset + NUMERIC_DIM + HASH_DIM] = _HashingEncoder(
        HASH_DIM
    )._vector(reply)
    return row


@dataclass
class SpeechQualityReport:
    examples: int
    val_examples: int
    mae: float
    baseline_mae: float
    improved: bool
    path: Path

    def to_dict(self) -> dict[str, Any]:
        return {
            "examples": self.examples,
            "val_examples": self.val_examples,
            "mae": round(self.mae, 4),
            "baseline_mae": round(self.baseline_mae, 4),
            "improved": self.improved,
            "path": str(self.path),
            "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }


class SpeechQualityModel:
    """Гребневая регрессия качества реплики и её неопределённость."""

    def __init__(self) -> None:
        self.weights: np.ndarray | None = None
        self.residual_std = 0.0
        self.examples = 0
        self.trained_at = 0.0

    @property
    def ready(self) -> bool:
        return self.weights is not None

    def fit(
        self,
        examples: list[tuple[SpeechPlan, str, float]],
        *,
        ridge: float = 2.0,
    ) -> None:
        if len(examples) < 2:
            raise ValueError("слишком мало данных")
        matrix = np.stack([vectorize(plan, reply) for plan, reply, _ in examples])
        target = np.asarray([score for _, _, score in examples], dtype=np.float64)
        regularizer = np.eye(DIM) * float(ridge)
        regularizer[0, 0] = 0.0
        self.weights = np.linalg.solve(matrix.T @ matrix + regularizer, matrix.T @ target)
        residuals = target - matrix @ self.weights
        self.residual_std = float(np.std(residuals))
        self.examples = len(examples)
        self.trained_at = time.time()

    def predict(self, plan: SpeechPlan, reply: str) -> tuple[float, float]:
        if not self.ready:
            raise ValueError("модель качества речи не обучена")
        value = float(vectorize(plan, reply) @ self.weights)
        return max(0.0, min(1.0, value)), self.residual_std

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": ARTIFACT_VERSION,
            "weights": self.weights.tolist() if self.weights is not None else [],
            "residual_std": self.residual_std,
            "examples": self.examples,
            "trained_at": self.trained_at,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SpeechQualityModel:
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
        _atomic_json(path, self.to_dict())

    @classmethod
    def load(cls, path: Path) -> SpeechQualityModel:
        if not path.exists():
            return cls()
        try:
            return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            return cls()


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    """Не оставлять половинчатый обучающий артефакт при остановке процесса."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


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


def _examples(conn: Any) -> list[tuple[SpeechPlan, str, float, float]]:
    """Прочитать сырьё и отсортировать его по времени."""
    items: list[tuple[SpeechPlan, str, float, float]] = []
    for item in recent_reports(conn, limit=5000):
        plan_data = item.get("plan") or {}
        reply = " ".join(str(item.get("reply") or "").split()).strip()
        if not reply:
            continue
        try:
            plan = SpeechPlan.from_dict(plan_data)
            score = float((item.get("report") or {}).get("score") or 0.0)
        except (TypeError, ValueError):
            continue
        items.append((plan, reply, score, float(item.get("ts") or 0.0)))
    items.sort(key=lambda item: item[3])
    return items


def train(
    conn: Any,
    out_path: Path,
    *,
    min_examples: int = 12,
    val_share: float = 0.25,
    ridge: float = 2.0,
    min_improvement: float = 0.02,
) -> SpeechQualityReport | None:
    """Обучить качество речи на её собственных репликах."""
    items = _examples(conn)
    if len(items) < min_examples:
        return None
    cut = max(1, int(len(items) * (1.0 - val_share)))
    if cut >= len(items):
        cut = max(1, len(items) - 1)
    train_items, val_items = items[:cut], items[cut:]
    if not val_items:
        val_items = train_items
    model = SpeechQualityModel()
    model.fit(
        [(plan, reply, score) for plan, reply, score, _ in train_items],
        ridge=ridge,
    )
    predicted = np.asarray(
        [model.predict(plan, reply)[0] for plan, reply, _, _ in val_items]
    )
    actual = np.asarray([score for _, _, score, _ in val_items])
    mae = float(np.mean(np.abs(predicted - actual)))
    baseline = float(np.mean(actual)) if len(actual) else 0.0
    baseline_mae = float(np.mean(np.abs(actual - baseline))) if len(actual) else 0.0
    improved = mae + float(min_improvement) < baseline_mae
    model.save(out_path)
    report = SpeechQualityReport(
        examples=len(items),
        val_examples=len(val_items),
        mae=mae,
        baseline_mae=baseline_mae,
        improved=improved,
        path=out_path,
    )
    _atomic_json(metrics_path(out_path), report.to_dict())
    return report
