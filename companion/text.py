"""Работа с текстом: обрезка по границам, а не по символам.

Обрезанный посередине фразы текст читается как поломка, а не как «там дальше
ещё что-то»: человек думает, что сломалось. Поэтому режем по границе
предложения или слова и оставляем многоточие — видно, что текст продолжается.
"""

from __future__ import annotations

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


__all__ = ["clamp", "clip", "wants_screenshot"]
