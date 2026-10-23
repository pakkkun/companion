"""Технические провалы, которые не являются событиями её жизни.

Модель может не ответить, провайдер — отдать 429, инструмент — упасть.
Это сбой инфраструктуры, а не то, что случилось с ней или с ним. Такие
строки не должны попадать в историю диалога и не должны двигать эмоции:
иначе она злится на таймаут и запоминает отказ как собственные слова.
"""

from __future__ import annotations

# Достаточно узкие маркеры: обычная фраза «мне не ответили» не должна
# считаться техническим провалом.
FAILURE_MARKERS = (
    "ни одна модель",
    "модель недоступна",
    "не вернула валидный json",
    "не вернул валидный json",
    "не разглядела картинку",
    "free usage limit",
    "freeusagelimit",
    "open code cli",
    "opencode cli",
    "too many requests",
    "rate limit",
    "429",
    "timed out",
    "timeout",
    "traceback",
    "api key",
    "unauthorized",
    "provider.free-limit",
)


def is_technical_failure(text: str | None) -> bool:
    """Похоже ли это на сбой модели, провайдера или инструмента."""
    value = " ".join(str(text or "").lower().split())
    if not value:
        return False
    return any(marker in value for marker in FAILURE_MARKERS)
