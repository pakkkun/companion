"""Модель CLIP внутри рабочего процесса.

Живёт в отдельном файле не ради красоты: этот модуль поднимается в
отдельном процессе (``clip_worker.py``). Torch и веса занимают около
гигабайта, а держать их в процессе сервиса незачем — картинки смотрит
работник, который можно закончить, и тогда память уходит системе целиком.

Наружу — простые функции: ``load()``, ``embed(data)``, ``similarity()``.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import threading
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

MODEL_NAME = "ViT-B-32"
PRETRAINED = "laion2b_s34b_b79k"
# Сколько чисел в отпечатке: по нему же проверяется, что база и модель друг другу подходят.
DIM = 512

_lock = threading.Lock()
_model: Any = None
_preprocess: Any = None
# Одна неудача — и больше не пытаемся: иначе каждая картинка будет ждать
# две секунды на импорт, который всё равно не сработает.
_failed = False


def model_key() -> str:
    """Имя модели вместе с весами: отпечатки разных моделей несравнимы."""
    return f"{MODEL_NAME}/{PRETRAINED}"


def enabled() -> bool:
    """Не выключили ли её руками."""
    return os.environ.get("COMPANION_CLIP", "").strip().lower() not in {"0", "off", "false", "no"}


def available() -> bool:
    """Есть ли чем считать отпечатки: пакеты на месте и модель не отключена."""
    if _failed or not enabled():
        return False
    return (
        importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("open_clip") is not None
    )


def cache_dir() -> Path:
    """Куда класть веса: рядом с остальными её данными, а не в профиль пользователя."""
    return Path(os.environ.get("COMPANION_CLIP_CACHE") or "data/models/hf")


def weights_are_cached(cache: Path) -> bool:
    """Лежат ли веса на диске: тогда загружать модель можно без сети.

    Hugging Face при каждой загрузке ходит в сеть проверять etag — из-за
    этого холодный старт стоит десять секунд вместо полутора.
    """
    return any(cache.glob("hub/models--*/snapshots/*/open_clip_model.safetensors"))


def load() -> tuple[Any, Any] | tuple[None, None]:
    """Поднять модель. None — если не вышло (пакетов нет или веса не скачались)."""
    global _model, _preprocess, _failed
    with _lock:
        if _model is not None:
            return _model, _preprocess
        if _failed:
            return None, None
        try:
            # Веса — в data/: там они не мешают и не попадают в git. Ставим
            # переменные до импорта: huggingface_hub читает их при загрузке.
            cache = cache_dir()
            cache.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault("HF_HOME", str(cache.resolve()))
            os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
            os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
            if weights_are_cached(cache):
                # Веса уже на диске: ходить в сеть за etag не нужно.
                os.environ.setdefault("HF_HUB_OFFLINE", "1")

            import open_clip
            import torch

            torch.set_grad_enabled(False)
            model, _, preprocess = open_clip.create_model_and_transforms(
                MODEL_NAME, pretrained=PRETRAINED, device="cpu"
            )
            model.eval()
            _model, _preprocess = model, preprocess
            log.info("CLIP готов: %s, отпечаток %d чисел", model_key(), DIM)
        except Exception as exc:  # noqa: BLE001 - без CLIP память работает на словах
            _failed = True
            log.info("CLIP не поднялся, картинки останутся без отпечатка: %s", exc)
            return None, None
        return _model, _preprocess


def embed(data: bytes) -> list[float] | None:
    """Отпечаток картинки: 512 чисел, длина единица. None — не вышло."""
    if not data or not available():
        return None
    model, preprocess = load()
    if model is None:
        return None
    try:
        import io

        import torch
        from PIL import Image

        with Image.open(io.BytesIO(data)) as picture:
            tensor = preprocess(picture.convert("RGB")).unsqueeze(0)
        with torch.inference_mode():
            vector = model.encode_image(tensor)
        vector = vector / vector.norm(dim=-1, keepdim=True)
        return [float(value) for value in vector[0]]
    except Exception as exc:  # noqa: BLE001 - битый файл не должен ронять память
        log.info("Отпечаток картинки не вышел: %s", exc)
        return None


def similarity(left: list[float], right: list[float]) -> float:
    """Насколько две картинки про одно и то же: косинус, от -1 до 1.

    Отпечатки уже нормированы, поэтому это просто сумма произведений.
    """
    if not left or not right or len(left) != len(right):
        return 0.0
    return float(sum(a * b for a, b in zip(left, right, strict=True)))


__all__ = [
    "DIM",
    "MODEL_NAME",
    "PRETRAINED",
    "available",
    "cache_dir",
    "embed",
    "enabled",
    "load",
    "model_key",
    "similarity",
    "weights_are_cached",
]
