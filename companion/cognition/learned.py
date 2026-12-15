"""Обученный appraisal: локальный энкодер плюс своя голова.

Это не keyword-правила и не облачная LLM. Текст превращается в вектор
локальным энкодером, поверх вектора стоит небольшая обученная сеть: метка
эмоции и значимость события. Есть три пути:

- собственная сеть `own` (~0.4 млн параметров): символьная свёртка плюс
  хешированные слова и n-граммы. Обучается на CPU за минуты, не требует
  словаря и скачиваний;
- маленький трансформер (rubert-tiny2, ~120 МБ), если его удаётся скачать;
- офлайн-хэши `hashing:4096` как запасной вариант.

Артефакт компактный и версионируемый, поэтому оценка идёт на каждую реплику,
а модель можно переобучить в фоне и подменить без перезапуска сервиса.
Никакой встроенной цензуры здесь нет: модуль только описывает состояние,
а не решает, что можно говорить.
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..emotions.core import EMOTIONS, heuristic_deltas
from .fast import FastEvent

ARTIFACT_VERSION = 2
DEFAULT_ENCODER = "cointegrated/rubert-tiny2"
HASHING_PREFIX = "hashing"
HASHING_DIM = 4096
OWN_PREFIX = "own"
OWN_CHAR_DIM = 64
OWN_HASH_DIM = 1024
OWN_HIDDEN = 256
OWN_FILTERS = 128
OWN_CHAR_LENGTH = 160
OWN_MIN_CORPUS = 8
CHAR_PAD = "\x00"
CHAR_UNK = "\x01"
CHAR_BOS = "\x02"
CHAR_EOS = "\x03"
_SPECIAL_CHARS = (CHAR_PAD, CHAR_UNK, CHAR_BOS, CHAR_EOS)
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


class OwnAppraisalModel:
    """Своя небольшая сеть: символьная свёртка плюс хешированные признаки.

    Слова не хранятся в словаре: словесные и символьные n-граммы хешируются в
    фиксированный вектор. Обучаются только символьные ядра, проекция и общая
    голова, поэтому артефакт компактный, а словарь не растёт вместе с историей.
    """

    @staticmethod
    def build(
        char_vocab_size: int,
        labels: int,
        *,
        hidden: int = OWN_HIDDEN,
        char_dim: int = OWN_CHAR_DIM,
        hash_dim: int = OWN_HASH_DIM,
        filters: int = OWN_FILTERS,
    ) -> Any:
        import torch
        from torch import nn

        class _Model(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.char_embedding = nn.Embedding(
                    char_vocab_size, char_dim, padding_idx=0
                )
                self.convs = nn.ModuleList(
                    nn.Conv1d(char_dim, filters, kernel, padding=kernel // 2)
                    for kernel in (3, 4, 5)
                )
                self.trunk = nn.Sequential(
                    nn.Linear(filters * 3 + hash_dim, hidden),
                    nn.GELU(),
                    nn.Dropout(0.3),
                )
                self.label = nn.Linear(hidden, labels)
                self.significance = nn.Linear(hidden, 1)

            def forward(self, char_x: Any, hash_x: Any) -> tuple[Any, Any]:
                embedded = self.char_embedding(char_x).transpose(1, 2)
                features = torch.cat(
                    [conv(embedded).max(dim=2).values for conv in self.convs],
                    dim=1,
                )
                state = self.trunk(torch.cat([features, hash_x], dim=1))
                return self.label(state), self.significance(state).squeeze(-1)

        return _Model()


def build_char_vocab(texts: list[str]) -> list[str]:
    """Словарь символов: фиксированный алфавит плюс всё, что встретилось."""
    chars: set[str] = set()
    for text in texts:
        chars.update(str(text).casefold())
    chars.update(chr(code) for code in range(0x0400, 0x0500))
    chars.update(
        "abcdefghijklmnopqrstuvwxyz0123456789"
        " .,!?;:-—–()[]{}<>\"'«»…/\\|@#$%^&*+=~`\n\t"
    )
    ordered = list(_SPECIAL_CHARS)
    ordered.extend(sorted(chars.difference(_SPECIAL_CHARS)))
    return ordered


def encode_char_ids(
    texts: list[str],
    vocab: list[str],
    *,
    length: int = OWN_CHAR_LENGTH,
) -> Any:
    """Превратить тексты в матрицу индексов символов с BOS/EOS и паддингом."""
    import torch

    index = {char: position for position, char in enumerate(vocab)}
    unknown = index.get(CHAR_UNK, 1)
    bos = index.get(CHAR_BOS, 2)
    eos = index.get(CHAR_EOS, 3)
    width = max(3, int(length))
    rows: list[list[int]] = []
    for text in texts:
        body = [index.get(char, unknown) for char in str(text).casefold()[: width - 2]]
        row = [bos, *body, eos]
        row.extend([0] * (width - len(row)))
        rows.append(row)
    if not rows:
        return torch.zeros((0, width), dtype=torch.long)
    return torch.tensor(rows, dtype=torch.long)


def encode_hash_features(texts: list[str], *, dim: int = OWN_HASH_DIM) -> Any:
    """Фиксированные хешированные признаки слов и n-грамм."""
    import torch

    encoder = _HashingEncoder(dim)
    rows = [encoder._vector(str(text)) for text in texts]
    if not rows:
        return torch.zeros((0, encoder.dim))
    return torch.tensor(rows, dtype=torch.float32)


class OwnEncoder:
    """Готовый собственный энкодер, восстановленный из артефакта."""

    def __init__(
        self,
        vocab: list[str],
        *,
        length: int = OWN_CHAR_LENGTH,
        hash_dim: int = OWN_HASH_DIM,
        threads: int = 2,
    ) -> None:
        if not vocab:
            raise ValueError("пустой словарь символов")
        self.vocab = list(vocab)
        self.length = max(3, int(length))
        self.hash_dim = max(64, int(hash_dim))
        self.threads = max(1, int(threads))

    def encode(self, texts: list[str]) -> tuple[Any, Any]:
        import torch

        torch.set_num_threads(self.threads)
        return (
            encode_char_ids(texts, self.vocab, length=self.length),
            encode_hash_features(texts, dim=self.hash_dim),
        )


def save_artifact(payload: dict[str, Any], path: Path) -> None:
    """Атомарно записать артефакт: сервис никогда не увидит половину файла."""
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink(missing_ok=True)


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
    """Локальная обученная оценка события с правом сказать «не знаю».

    Поддерживает горячую подмену: если файл артефакта на диске изменился,
    следующая оценка (или явный `reload()`) перечитывает его и атомарно
    переключает ссылки. Если новый файл битый, остаётся работать старый.
    """

    def __init__(self, config: LearnedConfig) -> None:
        self.config = config
        self._encoder = _Encoder(config.encoder, config.max_length, config.threads)
        self._own: OwnEncoder | None = None
        self._head: Any = None
        self._labels: list[str] = []
        self._trusted: set[str] | None = None
        self._stamp: tuple[int, int] | None = None
        self._artifact_version: int = 0
        self._lock = threading.RLock()

    @property
    def ready(self) -> bool:
        return self._head is not None

    @property
    def artifact_version(self) -> int:
        return self._artifact_version

    @staticmethod
    def _stamp_of(path: Path) -> tuple[int, int] | None:
        try:
            info = path.stat()
        except OSError:
            return None
        return (int(info.st_mtime_ns), int(info.st_size))

    def load(self) -> bool:
        """Загрузить артефакт (или подхватить изменившийся). Сбой не роняет сервис."""
        with self._lock:
            path = self.config.model_path
            stamp = self._stamp_of(path)
            if stamp is None:
                return self._head is not None
            if self._head is not None and stamp == self._stamp:
                return True
            try:
                import torch

                artifact = torch.load(path, map_location="cpu", weights_only=True)
            except Exception:  # noqa: BLE001 - битый файл не должен ломать сервис
                return self._head is not None
            built = self._build(artifact)
            if built is None:
                return self._head is not None
            head, labels, trusted, encoder, own, version = built
            self._head = head
            self._labels = labels
            self._trusted = trusted
            self._encoder = encoder
            self._own = own
            self._artifact_version = version
            self._stamp = stamp
            return True

    def reload(self) -> bool:
        """Принудительно перечитать артефакт с диска."""
        with self._lock:
            self._head = None
            self._stamp = None
            return self.load()

    def _build(
        self, artifact: dict[str, Any]
    ) -> tuple[Any, list[str], set[str] | None, _Encoder, OwnEncoder | None, int] | None:
        version = int(artifact.get("version", 0) or 0)
        if version not in (1, ARTIFACT_VERSION):
            return None
        labels = [str(item) for item in artifact.get("labels") or ()]
        labels = [label for label in labels if label in EMOTIONS]
        if not labels:
            return None
        raw_trusted = artifact.get("trusted")
        trusted = (
            {str(label) for label in raw_trusted if str(label) in labels}
            if raw_trusted is not None
            else None
        )
        model_type = str(artifact.get("model_type") or "head")
        if model_type == "own":
            vocab = [str(item) for item in artifact.get("vocab") or ()]
            if not vocab:
                return None
            own = OwnEncoder(
                vocab,
                length=int(artifact.get("char_length") or OWN_CHAR_LENGTH),
                hash_dim=int(artifact.get("hash_dim") or OWN_HASH_DIM),
                threads=self.config.threads,
            )
            head = OwnAppraisalModel.build(
                len(vocab),
                len(labels),
                hidden=int(artifact.get("hidden") or OWN_HIDDEN),
                char_dim=int(artifact.get("char_dim") or OWN_CHAR_DIM),
                hash_dim=own.hash_dim,
                filters=int(artifact.get("filters") or OWN_FILTERS),
            )
            head.load_state_dict(artifact["state_dict"])
            head.eval()
            encoder = _Encoder("own", self.config.max_length, self.config.threads)
            return head, labels, trusted, encoder, own, version
        encoder = _Encoder(
            str(artifact.get("encoder") or self.config.encoder),
            self.config.max_length,
            self.config.threads,
        )
        encoder.load()
        dim = int(artifact.get("dim") or 0)
        if dim <= 0:
            return None
        head = AppraisalHead.build(dim, len(labels), int(artifact.get("hidden") or 256))
        head.load_state_dict(artifact["state_dict"])
        head.eval()
        return head, labels, trusted, encoder, None, version

    def _predict(
        self, text: str
    ) -> tuple[str, float, float, float, set[str] | None] | None:
        import torch

        with self._lock:
            if not self.load() or self._head is None:
                return None
            if self._own is not None:
                char_x, hash_x = self._own.encode([text])
                with torch.inference_mode():
                    logits, significance = self._head(char_x, hash_x)
            else:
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
                self._trusted,
            )

    def evaluate(self, text: str) -> FastEvent | None:
        """Вернуть событие или None, если уверенность ниже порога."""
        cleaned = " ".join(str(text or "").split())
        if len(cleaned) < 2:
            return None
        predicted = self._predict(cleaned)
        if predicted is None:
            return None
        label, confidence, margin, significance, trusted = predicted
        # Обученный слой говорит только о том, в чём проверка подтвердила
        # точность. Остальное — забота следующих слоёв: лучше промолчать,
        # чем уверенно назвать не ту эмоцию.
        if trusted is not None and label not in trusted:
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
