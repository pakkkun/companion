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
import time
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
# После неудачи модель какое-то время не трогают: иначе каждая картинка
# ждала бы импорт, который всё равно не сработает. Потом пробуем снова —
# сеть или веса могли появиться.
_failed = False
_failed_at = 0.0
_failures = 0


def _retry_after_seconds() -> float:
    """Сколько ждать до следующей попытки поднять модель."""
    try:
        from ..config import ClipConfig, load_clip

        return max(1.0, float(load_clip().retry_after_seconds))
    except Exception:  # noqa: BLE001 - без конфига берём значение по умолчанию
        try:
            from ..config import ClipConfig

            return max(1.0, float(ClipConfig().retry_after_seconds))
        except Exception:  # noqa: BLE001 - конфига нет вовсе
            return 600.0


def model_key() -> str:
    """Имя модели вместе с весами: отпечатки разных моделей несравнимы."""
    return f"{MODEL_NAME}/{PRETRAINED}"


def enabled() -> bool:
    """Не выключили ли её руками."""
    return os.environ.get("COMPANION_CLIP", "").strip().lower() not in {"0", "off", "false", "no"}


def available() -> bool:
    """Есть ли чем считать отпечатки: пакеты на месте и модель не отключена."""
    if not enabled():
        return False
    if _failed and (time.monotonic() - _failed_at) < _retry_after_seconds():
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
    global _model, _preprocess, _failed, _failed_at, _failures
    with _lock:
        if _model is not None:
            return _model, _preprocess
        if _failed:
            if (time.monotonic() - _failed_at) < _retry_after_seconds():
                return None, None
            # Срок вышел: веса или сеть могли появиться — пробуем снова.
            log.info("CLIP: прошло %s с после неудачи, пробую снова", int(_retry_after_seconds()))
            _failed = False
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
            _failures = 0
            log.info("CLIP готов: %s, отпечаток %d чисел", model_key(), DIM)
        except Exception as exc:  # noqa: BLE001 - без CLIP память работает на словах
            _failed = True
            _failed_at = time.monotonic()
            _failures += 1
            # Предупреждение, а не info: по умолчанию info не видно в логе
            # сервиса, а молчащий CLIP выглядит как «картинки просто не узнаются».
            log.warning(
                "CLIP не поднялся (попытка %d), картинки останутся без отпечатка: %s",
                _failures,
                exc,
            )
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
