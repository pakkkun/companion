"""Мягкий разбор ответа студента: чинит типичные поломки JSON, не выдумывая смысл.

Слой нужен для честных двух метрик в evaluation: строгая валидация показывает,
что модель выдаёт сама, а repaired-разбор — сколько эпизодов модель могла бы
дотянуть, если формат починить. Семантика действия не подменяется: если в
тексте нет извлекаемого JSON-объекта, бросается ValueError.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from typing import Any

_FENCE_RE = re.compile(r"```[a-zA-Z0-9_-]*")
_PY_CONSTANTS = (("True", "true"), ("False", "false"), ("None", "null"))
_MAX_CUTS = 20


def repair_action_text(text: str) -> dict[str, Any]:
    """Достаёт из ответа одно JSON-представление действия, чиня формат.

    Чинятся только лексические поломки: обвязка текстом, fences, python-константы,
    запятые перед скобкой, обрыв на полуслове (закрытие скобок / откат к запятой).
    """
    for candidate in _candidates(text):
        try:
            value = json.loads(candidate)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(value, dict):
            return value
    if "{" not in text:
        raise ValueError("generated_text_without_json")
    raise ValueError("unrepairable_generated_json")


def _normalize(fragment: str) -> str:
    for old, new in _PY_CONSTANTS:
        fragment = re.sub(rf"\b{old}\b", new, fragment)
    return re.sub(r",\s*([}\]])", r"\1", fragment)


def _close_open(fragment: str) -> str | None:
    """Дописывает закрытие незакрытых скобок; None если обрыв внутри строки."""
    stack: list[str] = []
    in_string = False
    escape = False
    for ch in fragment:
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "{[":
            stack.append(ch)
        elif ch in "}]":
            if not stack:
                return None
            stack.pop()
    if in_string:
        return None
    return fragment + "".join("}" if item == "{" else "]" for item in reversed(stack))


def _string_commas(fragment: str) -> list[int]:
    """Позиции запятых вне строк — безопасные точки отката при обрыве."""
    commas: list[int] = []
    in_string = False
    escape = False
    for index, ch in enumerate(fragment):
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == ",":
            commas.append(index)
    return commas


def _cut_and_close(fragment: str) -> Iterator[str]:
    """Откатывается к последним запятым вне строк и закрывает скобки."""
    normalized = _normalize(fragment)
    for index in reversed(_string_commas(normalized)[- _MAX_CUTS :]):
        head = normalized[:index].rstrip().rstrip(",").rstrip()
        if not head:
            continue
        closed = _close_open(head)
        if closed is not None:
            yield closed


def _candidates(text: str) -> Iterator[str]:
    stripped = _FENCE_RE.sub("", text)
    start = stripped.find("{")
    if start < 0:
        return
    body = stripped[start:]
    # Сначала самый полный фрагмент (до последней "}"): обрезка до запятой
    # должна срабатывать только когда целого объекта в тексте нет.
    bases = []
    end = body.rfind("}")
    if end >= 0:
        bases.append(body[: end + 1])
    bases.append(body)
    seen: set[str] = set()
    for base in bases:
        normalized = _normalize(base)
        variants = [normalized, _close_open(normalized), *_cut_and_close(base)]
        for candidate in variants:
            if candidate and candidate not in seen:
                seen.add(candidate)
                yield candidate


__all__ = ["repair_action_text"]