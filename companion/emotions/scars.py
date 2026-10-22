"""Шрамы: что её задело и помнит.

Доктрина: «научилась на прошлом — обижается острее на то, что было больно».
Без этого обида была мгновенной: сдвинула состояние и забылась, а человек
помнит и реагирует на ту же тему острее.

Шрам — это не факт о нём, а её собственная отметина: тема, чем она это
пережила и насколько сильно. Темы берутся из закрытого словаря: иначе
пришлось бы угадывать, о чём речь, по любому слову.
"""

from __future__ import annotations

import sqlite3
from typing import Any

from .appraisal import Appraisal

# Темы, на которые она ранится. Слова — по-русски, в любой форме: ищем по
# корню, поэтому «не ответил» и «не отвечает» — одно и то же.
SCAR_TOPICS: dict[str, tuple[str, ...]] = {
    "молчание": ("молч", "не отвеч", "не ответил", "тишин", "пропал", "исчез", "игнор"),
    "критика": ("критик", "неправ", "ошиб", "неправильн", "зачем ты", "не нравит", "плохо сделал"),
    "грубость": ("груб", "заткн", "дурак", "идиот", "ненавиж", "беси", "устал от тебя"),
    "отмена": ("отмени", "не надо", "забудь", "передумал", "не хочу", "стоп"),
    "забыл": ("забыл", "не помни", "кто я", "что я для"),
}

# Насколько шрам усиливает реакцию. Множитель, а не прибавка: обида от
# старого должна быть заметно острее, но не переворачивать разговор.
SCAR_GAIN = 0.25
# Сколько шрамов помним: старые и слабые стираются.
SCAR_LIMIT = 20
# Сила события, после которого остаётся шрам.
SCAR_THRESHOLD = 0.55
# Чувства, после которых она помнит. Обида, вина и смущение — тоже: их она
# потом узнаёт в следующий раз, когда тема всплывёт.
HURT_LABELS = ("обида", "раздражение", "злость", "стыд", "тревога", "грусть", "вина", "смущение", "ревность")


def detect_topic(text: str) -> str:
    """Тема сообщения по закрытому словарю. Пустая строка — темы не видно."""
    lowered = " ".join(str(text or "").lower().split())
    for topic, needles in SCAR_TOPICS.items():
        if any(needle in lowered for needle in needles):
            return topic
    return ""


def remember_scar(
    conn: sqlite3.Connection,
    topic: str,
    label: str,
    strength: float = 0.5,
    detail: str = "",
) -> int:
    """Оставить отметину: эта тема задела."""
    name = str(topic or "").strip()
    if not name or name not in SCAR_TOPICS:
        return 0
    cur = conn.execute(
        "INSERT INTO scars(ts, topic, label, strength, detail) "
        "VALUES (datetime('now'), ?, ?, ?, ?)",
        (
            name,
            str(label or ""),
            max(0.0, min(1.0, float(strength))),
            str(detail or "")[:200],
        ),
    )
    # Старые шрамы уходят: память не бесконечна.
    conn.execute(
        "DELETE FROM scars WHERE id NOT IN (SELECT id FROM scars ORDER BY id DESC LIMIT ?)",
        (SCAR_LIMIT,),
    )
    return int(cur.lastrowid or 0)


def active_scars(conn: sqlite3.Connection, text: str) -> list[dict[str, Any]]:
    """Шрамы, которых касается это сообщение."""
    topic = detect_topic(text)
    if not topic:
        return []
    rows = conn.execute(
        "SELECT topic, label, strength, detail, ts FROM scars WHERE topic = ? "
        "ORDER BY strength DESC, id DESC LIMIT 3",
        (topic,),
    ).fetchall()
    return [dict(row) for row in rows]


def scar_context(conn: sqlite3.Connection, limit: int = 3) -> str:
    """Строка для промпта оценщика: что её задевало раньше."""
    rows = conn.execute(
        "SELECT topic, label, strength FROM scars ORDER BY strength DESC, id DESC LIMIT ?",
        (max(1, int(limit)),),
    ).fetchall()
    if not rows:
        return ""
    return "; ".join(
        f"{row['topic']} ({row['label'] or 'задело'}, {int(float(row['strength'] or 0) * 100)}%)"
        for row in rows
    )


def apply_scars(appraisal: Appraisal, scars: list[dict[str, Any]]) -> Appraisal:
    """Усилить или ослабить реакцию по старым шрамам.

    Модель решает, что это за событие; код решает, насколько сильно оно
    бьёт по старой ране. Правило простое: та же тема — значит, задевает сильнее,
    а если событие приятное — значит, радует слабее.
    """
    if not scars:
        return appraisal
    strength = max(float(item.get("strength") or 0.0) for item in scars)
    # Задели — значит бьёт сильнее. Список один с HURT_LABELS: раньше вина,
    # смущение и ревность в него не попадали, и по старой ране реакция
    # не усиливалась, а ослабевала — как от приятного события.
    negative = appraisal.label in HURT_LABELS
    if negative:
        appraisal.significance = min(1.0, appraisal.significance * (1.0 + SCAR_GAIN * strength))
        appraisal.deltas = tuple(value * (1.0 + SCAR_GAIN * strength) for value in appraisal.deltas)
    else:
        appraisal.significance = max(0.0, appraisal.significance * (1.0 - SCAR_GAIN * strength))
    return appraisal


__all__ = [
    "HURT_LABELS",
    "SCAR_GAIN",
    "SCAR_LIMIT",
    "SCAR_THRESHOLD",
    "SCAR_TOPICS",
    "active_scars",
    "apply_scars",
    "detect_topic",
    "remember_scar",
    "scar_context",
]
