"""Работа с текстом: обрезка по границам, а не по символам.

Обрезанный посередине фразы текст читается как поломка, а не как «там дальше
ещё что-то»: человек думает, что сломалось. Поэтому режем по границе
предложения или слова и оставляем многоточие — видно, что текст продолжается.
"""

from __future__ import annotations

import re

# Границы, по которым режем. Сначала ищем конец предложения, и только если его
# нет — более слабую границу: обрыв на запятой лучше, чем обрыв внутри фразы.
_SENTENCE_ENDS = (". ", "! ", "? ")
_SOFT_ENDS = ("; ", " — ", ", ")


def clamp(text: str, limit: int, tail: str = "…") -> str:
    """Обрезать текст до лимита, не разрывая фразу.

    Если в лимит помещается целое предложение — режем по нему. Если нет —
    по последнему пробелу, чтобы не разорвать слово. В конце — многоточие:
    так видно, что текст обрезан, а не что он такой.
    """
    value = (text or "").strip()
    if limit <= 0 or len(value) <= limit:
        return value
    cut = value[:limit]
    # Ищем конец предложения в хвосте, но не в самом начале: обрыв на первом
    # же предложении не лучше обрыва по пробелу.
    best = -1
    for ends in (_SENTENCE_ENDS, _SOFT_ENDS):
        for end in ends:
            pos = cut.rfind(end)
            if pos > best:
                best = pos
        if best > len(cut) // 3:
            break
    if best > len(cut) // 3:
        cut = cut[: best + 1]
    else:
        space = cut.rfind(" ")
        if space > len(cut) // 3:
            cut = cut[:space]
    return cut.rstrip() + tail


def clip(text: str, limit: int, tail: str = "…") -> str:
    """Обрезать, сохранив начало строки нетронутым: для коротких подписей."""
    value = (text or "").strip()
    if limit <= 0 or len(value) <= limit:
        return value
    return value[:limit].rstrip() + tail


# Просьба про снимок экрана: слова о снимке плюс просьба, а не рассказ о нём.
_SHOT_WORDS = ("скриншот", "скрин", "снимок экрана", "скриншотик")
_SHOT_ASKS = (
    "кинь",
    "скинь",
    "пришли",
    "присылай",
    "отправь",
    "покажи",
    "сделай",
    "сними",
    "сфоткай",
    "дай",
    "хочу",
    "можно",
    "нужен",
)
_SHOT_NO = (
    "не надо",
    "не нужно",
    "не шли",
    "не присылай",
    "не снимай",
    "не хочу",
    "нельзя",
)

_LATIN = re.compile(r"[A-Za-z]")
_CYRILLIC = re.compile(r"[А-Яа-яЁё]")
_URL_OR_CODE = re.compile(r"https?://\S+|`[^`]*`|[A-Za-z]:\\\S+")


def looks_english(text: str) -> bool:
    """Реплика в основном на английском, хотя разговор идёт по-русски.

    Модель иногда уходит в английский и выдаёт свои планы вместо ответа:
    «Need to look at screen…». Это не её голос, и отправлять это человеку
    нельзя. Считаем по буквам, а не по словам: имена и ссылки не в счёт.
    """
    cleaned = _URL_OR_CODE.sub(" ", str(text or ""))
    latin = len(_LATIN.findall(cleaned))
    cyrillic = len(_CYRILLIC.findall(cleaned))
    letters = latin + cyrillic
    if letters < 20:
        return False
    return latin / letters >= 0.85 and cyrillic < 5


def mostly_russian(text: str) -> bool:
    """Он пишет по-русски — значит, ответ тоже должен быть русским."""
    return len(_CYRILLIC.findall(str(text or ""))) >= 5


__all__ = ["clamp", "clip", "looks_english", "mostly_russian", "wants_screenshot"]


def wants_screenshot(text: str) -> bool:
    """Он прямо просит снимок экрана — по его словам, без догадок.

    Нужен запасной путь: снять и отправить снимок можно и без модели, а
    ответ «не смогла» на такую просьбу — это отказ в том, что делается
    механически. Отрицание считается отрицанием: «не надо скриншот» — не
    просьба.
    """
    lowered = " ".join(str(text or "").lower().split())
    if not lowered or not any(word in lowered for word in _SHOT_WORDS):
        return False
    if any(phrase in lowered for phrase in _SHOT_NO):
        return False
    return any(word in lowered for word in _SHOT_ASKS)
