"""Картина на холсте: план придумывает модель, рисует программа.

Раньше инструмент canvas.draw был, а маршрута к нему не было: в списке
действий автономии «рисовать» не значилось, и у холста не было ни одного
штриха — инструмент честно отвечал «нет ни одного штриха». Теперь у неё есть
и действие, и план: модель описывает картину простыми фигурами, программа их
рисует, а она потом смотрит на результат.

Геометрия и правила — в коде, содержание картины — в ответе модели. Размер
холста и число штрихов приходят из конфига: и то, и другое меняли вручную, а
магические числа в коде потом расходятся с тем, что на самом деле настроено.
"""

from __future__ import annotations

import logging
from typing import Any

log = logging.getLogger(__name__)

# Виды штрихов, которые холст понимает.
STROKE_TYPES = ("line", "rect", "fill", "circle", "dot")

# Поля, которые нужны каждому виду штриха.
STROKE_FIELDS: dict[str, tuple[str, ...]] = {
    "line": ("x1", "y1", "x2", "y2"),
    "rect": ("x", "y", "w", "h"),
    "fill": ("x", "y", "w", "h"),
    "circle": ("cx", "cy", "r"),
    "dot": ("x", "y", "r"),
}

CANVAS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "title": {
            "type": "string",
            "description": "короткое название картины, по-русски",
        },
        "strokes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "type": {
                        "type": "string",
                        "enum": list(STROKE_TYPES),
                        "description": "вид штриха",
                    },
                    "color": {
                        "type": "string",
                        "description": "цвет по-русски («красный», «синий») или #rrggbb",
                    },
                    "x": {"type": "number"},
                    "y": {"type": "number"},
                    "x1": {"type": "number"},
                    "y1": {"type": "number"},
                    "x2": {"type": "number"},
                    "y2": {"type": "number"},
                    "w": {"type": "number"},
                    "h": {"type": "number"},
                    "cx": {"type": "number"},
                    "cy": {"type": "number"},
                    "r": {"type": "number"},
                },
                "required": ["type", "color"],
            },
        },
    },
    "required": ["title", "strokes"],
}


def _number(value: Any) -> float | None:
    """Число из ответа модели: строка «120» тоже число."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def clean_strokes(
    strokes: Any, *, width: int, height: int, max_strokes: int
) -> list[dict[str, Any]]:
    """Привести штрихи к тому, что холст умеет, и уложить их в размеры холста.

    Модель считает координаты на глаз, поэтому числа округляются, обрезаются
    по краям, а штрих без нужных полей просто выбрасывается: иначе на холсте
    появляется мусор, который потом приходится разглядывать.
    """
    limit = max(1, int(max_strokes or 1))
    out: list[dict[str, Any]] = []
    for raw in list(strokes or [])[:limit]:
        if not isinstance(raw, dict):
            continue
        kind = str(raw.get("type") or "").strip().casefold()
        if kind not in STROKE_TYPES:
            continue
        stroke: dict[str, Any] = {
            "type": kind,
            "color": str(raw.get("color") or "").strip() or "чёрный",
        }
        values: dict[str, float] = {}
        for field in STROKE_FIELDS[kind]:
            number = _number(raw.get(field))
            if number is None:
                values = {}
                break
            values[field] = number
        if not values:
            continue
        if kind == "line":
            stroke["x1"] = _clip(values["x1"], width)
            stroke["y1"] = _clip(values["y1"], height)
            stroke["x2"] = _clip(values["x2"], width)
            stroke["y2"] = _clip(values["y2"], height)
        elif kind in ("rect", "fill"):
            stroke["x"] = _clip(values["x"], width)
            stroke["y"] = _clip(values["y"], height)
            stroke["w"] = max(1.0, min(values["w"], width - stroke["x"]))
            stroke["h"] = max(1.0, min(values["h"], height - stroke["y"]))
        elif kind == "circle":
            stroke["cx"] = _clip(values["cx"], width)
            stroke["cy"] = _clip(values["cy"], height)
            stroke["r"] = max(1.0, min(values["r"], width, height))
        else:
            stroke["x"] = _clip(values["x"], width)
            stroke["y"] = _clip(values["y"], height)
            stroke["r"] = max(1.0, min(values["r"], width, height))
        out.append(stroke)
    return out


def _clip(value: float, limit: int) -> float:
    """Координата внутри холста."""
    return max(0.0, min(float(value), float(max(0, limit))))


def picture_prompt(
    *, width: int, height: int, max_strokes: int, idea: str, mood: str = ""
) -> str:
    """Запрос к модели: какой картиной будет этот холст."""
    prompt = (
        f"Нарисуй картину на холсте {width}×{height}. Начало координат — "
        "левый верхний угол, правый нижний — это "
        f"({width}, {height}).\n"
        f"Идея: {str(idea or '').strip() or 'что-нибудь своё'}\n"
    )
    if mood:
        prompt += f"Настроение: {mood}.\n"
    prompt += (
        "Рисуй простыми фигурами, из которых складывается картина:\n"
        "- line: x1, y1, x2, y2 — линия;\n"
        "- rect: x, y, w, h — рамка;\n"
        "- fill: x, y, w, h — заливка;\n"
        "- circle: cx, cy, r — круг;\n"
        "- dot: x, y, r — точка.\n"
        "Цвет — по-русски («красный», «синий», «жёлтый», «чёрный») или "
        "#rrggbb.\n"
        f"Штрихов не больше {max(1, int(max_strokes or 1))}. Сначала фон, потом "
        "крупные формы, потом детали. Координаты — целые числа, и всё должно "
        "помещаться в холст.\n"
        "В title — короткое название картины по-русски. Отвечай по-русски."
    )
    return prompt


async def plan_picture(
    router: Any,  # noqa: ANN401 - роутер с structured()
    *,
    width: int,
    height: int,
    max_strokes: int,
    idea: str,
    mood: str = "",
) -> dict[str, Any]:
    """План картины: название и штрихи.

    Модель может ответить пустым или негодным JSON — тогда картины не будет,
    но автономия не сломается: это её свободное время, а не её работа.
    """
    prompt = picture_prompt(
        width=width, height=height, max_strokes=max_strokes, idea=idea, mood=mood
    )
    try:
        data = await router.structured(
            "autonomy",
            [
                {"role": "system", "content": "Отвечай по-русски, кратко, от женского лица."},
                {"role": "user", "content": prompt},
            ],
            CANVAS_SCHEMA,
            {"conversation": "autonomy"},
        )
    except Exception as exc:  # noqa: BLE001 - без модели картины не будет
        log.info("План картины не получился (%s): %s", type(exc).__name__, exc)
        return {"ok": False, "reason": "модель не описала картину"}
    strokes = clean_strokes(
        data.get("strokes"), width=width, height=height, max_strokes=max_strokes
    )
    if not strokes:
        return {"ok": False, "reason": "в плане не оказалось ни одного штриха"}
    title = str(data.get("title") or "").strip()[:60] or "картина"
    return {"ok": True, "title": title, "strokes": strokes}


__all__ = [
    "CANVAS_SCHEMA",
    "STROKE_TYPES",
    "clean_strokes",
    "picture_prompt",
    "plan_picture",
]
