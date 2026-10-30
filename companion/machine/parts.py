"""Кадр, разложенный на части: одна картинка — много образов.

Обычный взгляд отвечает на вопрос «что тут вообще», и для заметки этого
хватает. Для образа — нет: образ это узнаваемый кусок (человек, место,
стиль, предмет), а не кадр целиком. Поэтому зрение просят разложить кадр на
части и показать, где каждая лежит: вырезанный кусок становится отдельной
картинкой, а та уже может стать опорой своего образа.

Границы части задаёт модель, поэтому числа приводятся к общему виду здесь, а
не в каждом вызывающем месте: модель то пишет доли (0..1), то тысячные
пиксели (0..1000). Доли приводятся к долям ещё и потому, что модель видит
картинку уменьшенной — в пикселях её координаты всё равно не совпали бы с
исходным файлом.
"""

from __future__ import annotations

import io
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger(__name__)

# Виды частей кадра. Первые четыре — те же виды, что бывают у образа;
# пятый (интерфейс) нужен, чтобы понимать кадр целиком, но образом он
# не станет: окно программы не узнаётся как персонаж.
PART_KINDS = ("person", "place", "style", "thing", "interface")
# Виды, из которых получается образ.
PROFILE_KINDS = ("person", "place", "style", "thing")

_KIND_ALIASES = {
    "person": "person",
    "персонаж": "person",
    "персонажи": "person",
    "человек": "person",
    "люди": "person",
    "character": "person",
    "girl": "person",
    "boy": "person",
    "woman": "person",
    "man": "person",
    "place": "place",
    "место": "place",
    "локация": "place",
    "фон": "place",
    "background": "place",
    "room": "place",
    "street": "place",
    "city": "place",
    "landscape": "place",
    "style": "style",
    "стиль": "style",
    "манера": "style",
    "эстетика": "style",
    "thing": "thing",
    "предмет": "thing",
    "предметы": "thing",
    "вещь": "thing",
    "object": "thing",
    "cat": "thing",
    "dog": "thing",
    "interface": "interface",
    "интерфейс": "interface",
    "ui": "interface",
    "окно": "interface",
    "программа": "interface",
    "toolbar": "interface",
    "panel": "interface",
    "sidebar": "interface",
    "window": "interface",
    "menu": "interface",
    "button": "interface",
}

_KIND_WORDS = {
    "person": "персонаж",
    "place": "локация",
    "style": "стиль",
    "thing": "предмет",
    "interface": "интерфейс",
}

PARTS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "summary": {
            "type": "string",
            "description": "одна фраза: что вообще на кадре",
        },
        "parts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "kind": {
                        "type": "string",
                        "enum": list(PART_KINDS),
                        "description": "вид части",
                    },
                    "name": {
                        "type": "string",
                        "description": "имя или название, если оно видно; иначе пусто",
                    },
                    "description": {
                        "type": "string",
                        "description": "что это и чем видно: форма, цвет, одежда",
                    },
                    "box": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 4,
                        "maxItems": 4,
                        "description": "границы части: [x0, y0, x1, y1] в долях кадра",
                    },
                },
                "required": ["kind", "description", "box"],
            },
        },
    },
    "required": ["summary", "parts"],
}

PARTS_PROMPT = """Разбери кадр на части и ответь ТОЛЬКО JSON — без слов вокруг.

Формат ответа:
{"summary": "одна фраза о кадре", "parts": [{"kind": "...", "name": "...", "description": "...", "box": [x0, y0, x1, y1]}]}

Что считать частью:
- person — человек или персонаж, которого можно узнать отдельно;
- place — локация, помещение, пейзаж;
- style — манера рисунка, оформление, цветовая гамма кадра;
- thing — предмет, вещь, животное, техника;
- interface — окно программы, панель, меню, кнопки.

Правила:
- kind — только одно из: person, place, style, thing, interface.
- box — границы части в кадре: [x0, y0, x1, y1], числа от 0 до 1, где 0 —
  левый верхний угол кадра, 1 — правый нижний. Это доли, а не пиксели.
- name — имя, если оно настоящее: персонаж из игры, аниме или фильма, который
  ты узнаёшь, либо надпись и название на самом кадре. Если имени нет — пустая
  строка.
- description — одна-две фразы: что это и чем видно (форма, цвет, одежда, фон).
- Описания и имена — на русском языке: по ним потом решают, что стоит
  запомнить, и русский текст для этого понятнее.
- Не выдумывай: чего не видно, не описывай. Часть, которую нельзя опознать,
  в ответ не клади.
"""

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


@dataclass
class Part:
    """Одна часть кадра."""

    kind: str = "thing"
    name: str = ""
    description: str = ""
    # Границы в долях кадра: (x0, y0, x1, y1).
    box: tuple[float, float, float, float] | None = None

    @property
    def kind_word(self) -> str:
        return _KIND_WORDS.get(self.kind, self.kind)

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "name": self.name,
            "description": self.description,
            "box": list(self.box) if self.box else [],
        }


@dataclass
class PartsAnalysis:
    """Разбор кадра: что на нём и из чего он состоит."""

    summary: str = ""
    parts: list[Part] = field(default_factory=list)
    reason: str = ""

    @property
    def ok(self) -> bool:
        return bool(self.parts)


def parts_prompt(*, max_parts: int = 6, ask: str = "") -> str:
    """Промпт разбора кадра на части."""
    limit = max(1, int(max_parts or 1))
    prompt = PARTS_PROMPT
    prompt += f"\n- Частей не больше {limit}. Лучше три хорошие, чем десять мелких.\n"
    question = str(ask or "").strip()
    if question:
        prompt += f"\nОсобенно интересует: {question}\n"
    prompt += (
        "\nСхема ответа:\n"
        + json.dumps(PARTS_SCHEMA, ensure_ascii=False)
    )
    return prompt


def _decoded_values(text: str) -> list[Any]:
    """Все JSON-куски из ответа модели.

    Модель может ответить чистым JSON, может завернуть его в огорд кода, а
    может добавить фразу вокруг. Разбираем все варианты и берём тот, где
    видны части.
    """
    raw = str(text or "").strip()
    if not raw:
        return []
    candidates: list[str] = [match.group(1).strip() for match in _FENCE_RE.finditer(raw)]
    candidates.append(raw)
    values: list[Any] = []
    decoder = json.JSONDecoder()
    for candidate in candidates:
        # Обе скобки пробуем: массив частей начинается с «[», и если искать
        # только «{», разберётся первый объект массива, а не сам массив.
        for opener in ("[", "{"):
            start = candidate.find(opener)
            if start < 0:
                continue
            try:
                value, _end = decoder.raw_decode(candidate[start:])
            except ValueError:
                continue
            values.append(value)
    return values


def _salvaged_parts(text: str) -> list[Any]:
    """Части из неполного JSON.

    Модель иногда обрывает ответ на лимите токенов: закрывающих скобок не
    хватает, и весь ответ не разбирается — а внутри уже есть готовые части.
    Разбирать такой ответ целиком бессмысленно, но вытащить отдельные
    объекты можно: каждый кусок между фигурными скобками проверяется сам по
    себе, и годные части собираются в список.

    Иначе кадр сгорал бы зря: модель части-то назвала, а синтаксис не
    сойётся.
    """
    raw = str(text or "")
    if not raw or "{" not in raw:
        return []
    decoder = json.JSONDecoder()
    found: list[Any] = []
    index = 0
    while True:
        start = raw.find("{", index)
        if start < 0:
            break
        try:
            value, end = decoder.raw_decode(raw[start:])
        except ValueError:
            # Незакрытый объект: идём дальше, внутри могут быть целые части.
            index = start + 1
            continue
        index = start + end
        if isinstance(value, dict) and _looks_like_part(value):
            found.append(value)
    return found


def _looks_like_part(value: dict[str, Any]) -> bool:
    """Похоже на часть кадра: есть описание и границы."""
    has_text = any(
        str(value.get(key) or "").strip()
        for key in ("description", "text", "caption", "label")
    )
    has_box = any(
        value.get(key)
        for key in ("box", "bbox", "bbox_2d", "region", "coordinates", "rect")
    )
    return has_text and has_box


def _pick_parts(value: Any) -> tuple[str, list[Any]] | None:
    """Достать из разобранного JSON пару «описание кадра — список частей»."""
    if isinstance(value, list):
        return "", list(value)
    if not isinstance(value, dict):
        return None
    summary = str(value.get("summary") or value.get("description") or "").strip()
    raw_parts = value.get("parts")
    if raw_parts is None:
        raw_parts = value.get("items") or value.get("objects")
    if not isinstance(raw_parts, list):
        return None
    return summary, list(raw_parts)


def _as_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _box_from_dict(raw: dict[str, Any]) -> list[Any] | None:
    """Границы из словаря: углы либо левый верхний угол с размером."""
    picked = None
    for keys in (("x0", "y0", "x1", "y1"), ("left", "top", "right", "bottom")):
        if all(key in raw for key in keys):
            picked = [raw[key] for key in keys]
            break
    if picked is None and all(key in raw for key in ("left", "top", "width", "height")):
        left = _as_float(raw["left"])
        top = _as_float(raw["top"])
        width = _as_float(raw["width"])
        height = _as_float(raw["height"])
        if None in (left, top, width, height):
            return None
        picked = [left, top, left + float(width), top + float(height)]
    return picked


def _box_values(raw: Any) -> list[float] | None:
    """Числа границ из любого вида ответа модели; None — разобрать нельзя."""
    if isinstance(raw, (list, tuple)):
        numbers = [_as_float(item) for item in raw]
        if len(numbers) < 4 or any(item is None for item in numbers[:4]):
            return None
        return [float(item) for item in numbers[:4]]
    if isinstance(raw, dict):
        picked = _box_from_dict(raw)
        if picked is None:
            return None
        numbers = [_as_float(item) for item in picked]
        if any(item is None for item in numbers):
            return None
        return [float(item) for item in numbers]
    return None


def normalize_box(raw: Any) -> tuple[float, float, float, float] | None:
    """Привести границы части к долям кадра: (x0, y0, x1, y1).

    Модель может написать доли (0..1), а может — координаты в тысячных
    пикселей (0..1000). Числа больше единицы почти всегда означают второе:
    доля не бывает больше единицы, а вот «до 1000» — обычный формат
    координат для картинок.
    """
    values = _box_values(raw)
    if values is None:
        return None

    if max(values) > 1.0:
        # Координаты в тысячных: приводим к долям.
        values = [value / 1000.0 for value in values]
    x0, y0, x1, y1 = (min(1.0, max(0.0, value)) for value in values)
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    if x1 - x0 <= 0.0 or y1 - y0 <= 0.0:
        return None
    return (x0, y0, x1, y1)


def _part_kind(raw: Any) -> str:
    text = str(raw or "").strip().lower()
    if text in _KIND_ALIASES:
        return _KIND_ALIASES[text]
    # Сначала слово целиком: иначе «man» найдётся внутри слова «German»,
    # а «cat» — внутри «catalog».
    words = set(re.findall(r"[a-zа-яё]+", text))
    for alias, kind in _KIND_ALIASES.items():
        if alias in words:
            return kind
    for alias, kind in _KIND_ALIASES.items():
        if alias in text:
            return kind
    return "thing"


def _parse_part(item: Any) -> Part | None:
    if not isinstance(item, dict):
        return None
    # label — так границы отдаёт nemotron: «bbox_2d» и подпись вместо нашей
    # схемы. Подпись идёт в описание части.
    description = str(
        item.get("description")
        or item.get("text")
        or item.get("caption")
        or item.get("label")
        or ""
    ).strip()
    if not description:
        # Часть без описания ни о чём не говорит: в опоры образа её не
        # положить, а выдумывать описание вместо модели нельзя.
        return None
    name = str(item.get("name") or item.get("title") or "").strip()
    box = normalize_box(
        item.get("box")
        or item.get("bbox")
        or item.get("bbox_2d")
        or item.get("region")
        or item.get("coordinates")
        or item.get("rect")
    )
    kind_raw = item.get("kind") or item.get("type")
    kind = _part_kind(kind_raw)
    if not kind_raw:
        # У запасной модели вида нет — он угадывается по подписи части.
        kind = _part_kind(description)
    return Part(
        kind=kind,
        name=name,
        description=description,
        box=box,
    )


def parse_parts(text: str, *, max_parts: int = 0) -> PartsAnalysis:
    """Разобрать ответ модели на части кадра."""
    # Ответ с описанием кадра предпочтительнее голого списка: в нём есть
    # summary. Список частей без него — запасной вариант.
    chosen: tuple[str, list[Any]] | None = None
    plain: tuple[str, list[Any]] | None = None
    for value in _decoded_values(text):
        picked = _pick_parts(value)
        if picked is None:
            continue
        if picked[0]:
            chosen = picked
            break
        if plain is None:
            plain = picked
    chosen = chosen or plain
    if chosen is None:
        # Ответ мог оборваться на лимите токенов: JSON не закрыт, но части
        # внутри уже есть. Лучше взять их, чем списать кадр.
        salvaged = _salvaged_parts(text)
        if salvaged:
            return PartsAnalysis(parts=[part for part in map(_parse_part, salvaged) if part])
        return PartsAnalysis(reason="модель ответила не списком частей")
    summary, raw_parts = chosen
    parts: list[Part] = []
    for item in raw_parts:
        part = _parse_part(item)
        if part is not None:
            parts.append(part)
    limit = int(max_parts or 0)
    if limit > 0:
        parts = parts[:limit]
    return PartsAnalysis(summary=summary, parts=parts)


async def analyze_parts(
    router: Any,
    data: bytes,
    *,
    max_parts: int = 6,
    ask: str = "",
    role: str = "vision_parts",
    budget: Any = None,
    retries: int = 0,
) -> PartsAnalysis:
    """Попросить зрение разложить кадр на части.

    Пустой результат — не ошибка, а честный ответ: модель могла не дать
    границ или отказаться. Тогда вызывающий решает сам, что делать дальше.

    ``budget`` — предел времени на разбор: внутри хода диалога разбор не
    должен съесть всё время, иначе человек не дождётся реплики.

    ``retries`` — сколько раз спросить ещё, если модель ответила, а ответ
    не разобрался: обрыв ответа на середине JSON — это обрыв ответа шлюза,
    а не отказ модели, и второй раз обычно отвечает нормально.
    """
    if router is None or not data:
        return PartsAnalysis(reason="нечем смотреть")
    prompt = parts_prompt(max_parts=max_parts, ask=ask)
    attempts = max(1, int(retries or 0) + 1)
    last_reason = ""
    for attempt in range(attempts):
        try:
            result = await router.describe_image_result(role, data, prompt, budget=budget)
        except Exception as exc:  # noqa: BLE001 - отказ или сбой сети: не падать
            from ..llm.router import VisionRefused

            if isinstance(exc, VisionRefused):
                return PartsAnalysis(reason="все модели зрения отказались")
            log.info("Кадр по частям не разобрался: %s", exc)
            return PartsAnalysis(reason=str(exc) or type(exc).__name__)
        analysis = parse_parts(result.text, max_parts=max_parts)
        if analysis.parts:
            return analysis
        if not analysis.reason:
            analysis.reason = "модель не дала частей"
        last_reason = analysis.reason
        # Без куска ответа непонятно, чья это вина: модель ответила пустым
        # списком, обрезала JSON или отказалась. Смотрим сами.
        log.info(
            "Кадр по частям не разобрался (%s): %s",
            analysis.reason or "без причины",
            str(result.text or "")[:300],
        )
        if attempt + 1 < attempts:
            log.info(
                "Кадр на части спрошу ещё раз (%d из %d)",
                attempt + 2,
                attempts,
            )
    return PartsAnalysis(reason=last_reason)


def crop_part(
    data: bytes,
    box: tuple[float, float, float, float],
    *,
    min_side: int = 128,
) -> bytes | None:
    """Вырезать часть кадра. None — если вырезать нечего.

    Слишком мелкий кусок бесполезен как опора образа: на нём не видно ни
    лица, ни формы предмета, а CLIP по нему ничего не различает.
    """
    if not data or not box:
        return None
    try:
        from PIL import Image
    except ImportError:  # pragma: no cover - Pillow есть в зависимостях
        log.info("Вырезать часть кадра нечем: нет Pillow")
        return None
    try:
        with Image.open(io.BytesIO(data)) as source:
            image = source.convert("RGB")
            width, height = image.size
            x0, y0, x1, y1 = box
            left = max(0, min(width - 1, int(round(x0 * width))))
            top = max(0, min(height - 1, int(round(y0 * height))))
            right = max(left + 1, min(width, int(round(x1 * width))))
            bottom = max(top + 1, min(height, int(round(y1 * height))))
            if right - left < int(min_side) or bottom - top < int(min_side):
                return None
            cropped = image.crop((left, top, right, bottom))
            buffer = io.BytesIO()
            cropped.save(buffer, format="PNG")
            return buffer.getvalue()
    except Exception as exc:  # noqa: BLE001 - битый файл или странный формат
        log.info("Часть кадра не вырезалась: %s", exc)
        return None


__all__ = [
    "PART_KINDS",
    "PROFILE_KINDS",
    "PARTS_SCHEMA",
    "Part",
    "PartsAnalysis",
    "analyze_parts",
    "crop_part",
    "normalize_box",
    "parse_parts",
    "parts_prompt",
]
