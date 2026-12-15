"""Обученный appraisal: локальный энкодер плюс своя голова.

Это не keyword-правила и не облачная LLM. Текст превращается в вектор
локальным энкодером, поверх вектора стоит небольшая обученная голова: метка
эмоции и значимость события. Основной путь — маленький трансформер
(rubert-tiny2, ~120 МБ); если его нельзя скачать, работает офлайн-энкодер на
хешированных словах и n-граммах. Оба варианта живут на CPU, а артефакт головы
занимает сотни килобайт, поэтому оценка идёт на каждую реплику.

Голова обучается на своих же appraisal-логах и на корпусе, собранном локальной
моделью (`companion cognition-train`). Никакой встроенной цензуры здесь нет:
модуль только описывает состояние, а не решает, что можно говорить.
"""

from __future__ import annotations

import json
import math
import re
import threading
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..emotions.core import EMOTIONS, heuristic_deltas
from .fast import FastEvent

ARTIFACT_VERSION = 1
DEFAULT_ENCODER = "cointegrated/rubert-tiny2"
HASHING_PREFIX = "hashing"
HASHING_DIM = 4096
_WORD = re.compile(r"[a-zа-яё0-9]+", re.IGNORECASE)

_REASONS: dict[str, str] = {
    "спокойно": "обычная реплика, без сильного события",
    "радость": "случилось что-то хорошее",
    "интерес": "ей стало любопытно",
    "облегчение": "напряжение отпустило",
    "тепло": "он сказал что-то по-домашнему доброе",
    "нежность": "он был ласков",
    "желание": "в его словах есть влечение",
    "тревога": "что-то непонятно и тревожно",
    "грусть": "он говорит о потере",
    "обида": "он задел важное для неё",
    "злость": "он был груб или несправедлив",
    "стыд": "она увидела свою ошибку",
    "смущение": "стало неловко от близости",
    "вина": "она почувствовала, что подвела его",
    "ревность": "рядом появился кто-то ещё",
    "раздражение": "его тон или отписка задели",
    "благодарность": "он заметил её старание",
    "удивление": "он сказал неожиданное",
    "гордость": "её работу признали",
    "усталость": "силы на исходе",
    "скука": "разговор стал пустым",
    "предвкушение": "впереди что-то обещанное",
}


@dataclass(frozen=True)
class LearnedConfig:
    """Настройки локального обученного appraisal."""

    model_path: Path
    encoder: str = "hashing:4096"
    min_confidence: float = 0.55
    min_margin: float = 0.08
    max_length: int = 160
    threads: int = 2


class AppraisalHead:
    """Тонкая голова поверх замороженного энкодера.

    Класс создаётся без импорта torch на уровне модуля: сервис должен
    запускаться, даже если torch/transformers не установлены.
    """

    @staticmethod
    def build(dim: int, labels: int, hidden: int = 256) -> Any:
        from torch import nn

        class _Head(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.trunk = nn.Sequential(
                    nn.Linear(dim, hidden),
                    nn.GELU(),
                    nn.Dropout(0.1),
                )
                self.label = nn.Linear(hidden, labels)
                self.significance = nn.Linear(hidden, 1)

            def forward(self, x: Any) -> tuple[Any, Any]:
                hidden_state = self.trunk(x)
                return self.label(hidden_state), self.significance(hidden_state).squeeze(-1)

        return _Head()


class _HashingEncoder:
    """Запасной энкодер без загрузок: хешированные слова и n-граммы.

    Это не «ключевые слова»: признаки не выбираются руками, а хешируются в
    общее пространство, и веса им назначает обученная голова. Такой энкодер
    работает мгновенно и офлайн, поэтому сервис живёт, даже если большую
    модель скачать нельзя. Трансформерный энкодер остаётся основным путём,
    когда он доступен.
    """

    def __init__(self, dim: int = HASHING_DIM) -> None:
        self.dim = max(256, int(dim))

    @staticmethod
    def _features(text: str) -> dict[str, int]:
        words = _WORD.findall(text.casefold())
        counts: dict[str, int] = {}

        def add(feature: str) -> None:
            counts[feature] = counts.get(feature, 0) + 1

        for word in words:
            add(f"w:{word}")
            padded = f"<{word}>"
            for size in (3, 4, 5):
                for index in range(len(padded) - size + 1):
                    add(f"c:{padded[index:index + size]}")
        for first, second in zip(words, words[1:], strict=False):
            add(f"b:{first}_{second}")
        return counts

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for feature, count in self._features(text).items():
            hashed = zlib.crc32(feature.encode("utf-8"))
            sign = -1.0 if hashed & 0x80000000 else 1.0
            vector[hashed % self.dim] += sign * (1.0 + math.log(count))
        norm = math.sqrt(sum(value * value for value in vector))
        if norm:
            vector = [value / norm for value in vector]
        return vector

    def encode(self, texts: list[str]) -> Any:
        import torch

        rows = [self._vector(text) for text in texts]
        if not rows:
            return torch.zeros((0, self.dim))
        return torch.tensor(rows, dtype=torch.float32)


def _hashing_dim(name: str) -> int | None:
    if not name.casefold().startswith(HASHING_PREFIX):
        return None
    _, _, raw = name.partition(":")
    try:
        return int(raw) if raw else HASHING_DIM
    except ValueError:
        return HASHING_DIM


class _Encoder:
    """Энкодер текста: трансформер или офлайн-хеши, лениво."""

    def __init__(self, name: str, max_length: int, threads: int) -> None:
        self.name = name
        self.max_length = max_length
        self.threads = max(1, int(threads))
        dim = _hashing_dim(name)
        self._hashing = _HashingEncoder(dim) if dim is not None else None
        self._tokenizer: Any = None
        self._model: Any = None
        self._lock = threading.Lock()

    @property
    def ready(self) -> bool:
        return self._hashing is not None or self._model is not None

    def load(self) -> None:
        if self.ready:
            return
        with self._lock:
            if self.ready:
                return
            import torch
            from transformers import AutoModel, AutoTokenizer

            torch.set_num_threads(self.threads)
            self._tokenizer = AutoTokenizer.from_pretrained(self.name)
            model = AutoModel.from_pretrained(self.name)
            model.eval()
            self._model = model

    def encode(self, texts: list[str]) -> Any:
        import torch

        if self._hashing is not None:
            return self._hashing.encode(texts)
        self.load()
        chunks = []
        with torch.inference_mode():
            for start in range(0, len(texts), 32):
                batch = texts[start : start + 32]
                tokens = self._tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                output = self._model(**tokens)
                mask = tokens["attention_mask"].unsqueeze(-1).to(output.last_hidden_state.dtype)
                pooled = (output.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1)
                chunks.append(torch.nn.functional.normalize(pooled, p=2, dim=1))
        return torch.cat(chunks, dim=0) if chunks else torch.zeros((0, 1))


class LearnedAppraiser:
    """Локальная обученная оценка события с правом сказать «не знаю»."""

    def __init__(self, config: LearnedConfig) -> None:
        self.config = config
        self._encoder = _Encoder(config.encoder, config.max_length, config.threads)
        self._head: Any = None
        self._labels: list[str] = []
        self._trusted: set[str] | None = None
        self._lock = threading.Lock()

    @property
    def ready(self) -> bool:
        return self._head is not None

    def load(self) -> bool:
        """Загрузить артефакт. Нет файла или зависимостей — просто выключиться."""
        if self._head is not None:
            return True
        path = self.config.model_path
        if not path.exists():
            return False
        try:
            import torch

            artifact = torch.load(path, map_location="cpu", weights_only=True)
            if int(artifact.get("version", 0)) != ARTIFACT_VERSION:
                return False
            labels = [str(item) for item in artifact.get("labels") or ()]
            labels = [label for label in labels if label in EMOTIONS]
            if not labels:
                return False
            self._encoder = _Encoder(
                str(artifact.get("encoder") or self.config.encoder),
                self.config.max_length,
                self.config.threads,
            )
            self._encoder.load()
            dim = int(artifact.get("dim") or 0)
            if dim <= 0:
                return False
            head = AppraisalHead.build(
                dim, len(labels), int(artifact.get("hidden") or 256)
            )
            head.load_state_dict(artifact["state_dict"])
            head.eval()
            self._head = head
            self._labels = labels
            raw_trusted = artifact.get("trusted")
            self._trusted = (
                {
                    str(label)
                    for label in raw_trusted
                    if str(label) in labels
                }
                if raw_trusted is not None
                else None
            )
            return True
        except Exception:  # noqa: BLE001 - отсутствие модели не должно ломать сервис
            return False

    def _predict(self, text: str) -> tuple[str, float, float, float] | None:
        import torch

        if not self.load():
            return None
        with self._lock:
            vector = self._encoder.encode([text])
            with torch.inference_mode():
                logits, significance = self._head(vector)
                probs = torch.softmax(logits, dim=-1)[0]
                top = torch.topk(probs, k=min(2, len(self._labels)))
                first = int(top.indices[0])
                confidence = float(top.values[0])
                margin = (
                    float(top.values[0] - top.values[1])
                    if len(top.values) > 1
                    else 1.0
                )
                value = float(significance[0].clamp(0.0, 1.0))
        return (
            self._labels[first],
            confidence,
            margin,
            value,
        )

    def evaluate(self, text: str) -> FastEvent | None:
        """Вернуть событие или None, если уверенность ниже порога."""
        cleaned = " ".join(str(text or "").split())
        if len(cleaned) < 2:
            return None
        predicted = self._predict(cleaned)
        if predicted is None:
            return None
        label, confidence, margin, significance = predicted
        # Обученный слой говорит только о том, в чём проверка подтвердила
        # точность. Остальное — забота следующих слоёв: лучше промолчать,
        # чем уверенно назвать не ту эмоцию.
        if self._trusted is not None and label not in self._trusted:
            return None
        if confidence < self.config.min_confidence:
            return None
        if margin < self.config.min_margin:
            return None
        if label == "спокойно":
            significance = min(significance, 0.3)
        deltas, _, _, _ = heuristic_deltas(label)
        return FastEvent(
            event=f"learned:{label}",
            label=label,
            significance=max(0.0, min(1.0, significance)),
            reason=_REASONS.get(label, f"похоже на {label}"),
            deltas=tuple(round(float(value), 3) for value in deltas),
            confidence=confidence,
        )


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
