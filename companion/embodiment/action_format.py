"""Компактный формат действий: глагол и ключи dir/entity/amount, без JSON-обёртки.

Формат нужен, чтобы маленькая студент-модель не тратила ёмкость и токены на
синтаксическую обвязку: target датасета и ответ модели — одна строка действия.
Список глаголов — единый источник и для ACTION_SCHEMA teacher'а, и для разбора
ответа студента. Квантование (ACTION_DECIMALS) живёт здесь же:serialize и
parse должны округлять одинаково.
"""

from __future__ import annotations

import re
from typing import Any

from .contracts import BodyAction, Vec3

ALLOWED_VERBS = (
    "move",
    "turn",
    "inspect",
    "lift",
    "drop",
    "throw",
    "consume",
    "rest",
    "wait",
)

_ALLOWED_VERB_SET = frozenset(ALLOWED_VERBS)

# Точность векторов и amount в действиях. Общие данные для teacher-генерации,
# ре-симуляции корпуса, датасета и evaluation: округление должно быть одинаковым везде.
ACTION_DECIMALS = 2

_FENCE_RE = re.compile(r"```[a-zA-Z0-9_-]*")


def quantize_vector(vector: Vec3) -> Vec3:
    """Округляет компоненты вектора и нормализует -0.0 в 0.0.

    LLM-учитель копирует из наблюдений float'ы полной точности и не может
    их воспроизвести при генерации; студент учится этому же мусору.
    Два знака на масштабе мира (~2 единицы) — это ~1 см, физике достаточно.
    """
    return Vec3(
        *(round(value, ACTION_DECIMALS) + 0.0 for value in (vector.x, vector.y, vector.z))
    )


def quantize_amount(amount: float) -> float:
    return round(amount, ACTION_DECIMALS) + 0.0


def _number(value: float) -> str:
    """Короткая запись округлённого числа: 1.99, -0.29, 2, 0."""
    return f"{round(value, ACTION_DECIMALS):g}"


def serialize_action(action: BodyAction) -> str:
    """Строка действия для target'а датасета и истории в промптах студента.

    Нулевые значения опускаются: `lift entity=entity-a` вместо полного набора.
    """
    parts = [action.verb]
    direction = quantize_vector(action.direction)
    if any((direction.x, direction.y, direction.z)):
        parts.append(
            "dir="
            + ",".join(
                _number(value) for value in (direction.x, direction.y, direction.z)
            )
        )
    if action.entity_id:
        parts.append(f"entity={action.entity_id}")
    amount = quantize_amount(action.amount)
    if amount:
        parts.append(f"amount={_number(amount)}")
    return " ".join(parts)


def parse_action_text(text: str) -> dict[str, Any]:
    """Строгий разбор компактного действия; None-значения дополняются дефолтами.

    Бросает ValueError с теми же кодами, что и parse_action, плюс
    generated_text_without_action для пустого вывода.
    """
    tokens = text.strip().split()
    if not tokens:
        raise ValueError("generated_text_without_action")
    verb, *pairs = tokens
    direction = {"x": 0.0, "y": 0.0, "z": 0.0}
    entity_id = ""
    amount = 0.0
    seen: set[str] = set()
    for pair in pairs:
        key, separator, value = pair.partition("=")
        if not separator or key in seen:
            raise ValueError("invalid_action_fields")
        seen.add(key)
        if key == "dir":
            components = value.split(",")
            if len(components) != 3:
                raise ValueError("invalid_direction")
            try:
                direction = {
                    "x": float(components[0]),
                    "y": float(components[1]),
                    "z": float(components[2]),
                }
            except ValueError:
                raise ValueError("invalid_direction") from None
        elif key == "entity":
            if not value:
                raise ValueError("invalid_action_fields")
            entity_id = value
        elif key == "amount":
            try:
                amount = float(value)
            except ValueError:
                raise ValueError("invalid_amount") from None
        else:
            raise ValueError("invalid_action_fields")
    return {
        "verb": verb,
        "direction": direction,
        "entity_id": entity_id,
        "amount": amount,
    }


def repair_action_text(text: str) -> dict[str, Any]:
    """Мягкий разбор для repaired-метрики: ищет действие среди токенов.

    Отбрасывает обвязку текстом и fences, находит первый токен-глагол и пробует
    разобрать от него всё, укорачивая хвост до невалидного токена. Смысл не
    выдумывается: если глагола нет — ошибка.
    """
    stripped = _FENCE_RE.sub("", text)
    tokens = stripped.split()
    for start, token in enumerate(tokens):
        if token not in _ALLOWED_VERB_SET:
            continue
        for end in range(len(tokens), start, -1):
            try:
                return parse_action_text(" ".join(tokens[start:end]))
            except ValueError:
                continue
    raise ValueError("generated_text_without_action")


__all__ = [
    "ACTION_DECIMALS",
    "ALLOWED_VERBS",
    "parse_action_text",
    "quantize_amount",
    "quantize_vector",
    "repair_action_text",
    "serialize_action",
]