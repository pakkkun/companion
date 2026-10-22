"""Хронология: сколько времени прошло на самом деле.

Мысли строятся на контексте без дат: модель видит «Сейчас 16:31» и не знает,
что проект заведён сегодня утром. Тогда она выдумывает срок — «вторую неделю
обещаю себе внести хоть что-то», хотя проект живёт несколько часов, и мысль
враньёт прямо в панели.

Здесь собирается правда о времени (с какого дня она его знает, когда заведены
её проекты и её записи) и проверяется, не называет ли мысль срок длиннее
известного. Проверка в коде, а не только в промпте: правило в промпте модель
нарушает легко, особенно когда речь о её собственных делах.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from .clock import parse_db_ts


@dataclass
class Timeline:
    """Правда о времени: что и когда случилось."""

    today: datetime
    # С какого дня она его знает: первый разговор в базе.
    known_since: datetime | None = None
    known_days: int = 0
    # Её проекты: название и когда заведён.
    projects: list[tuple[str, datetime]] = field(default_factory=list)
    # Когда появилась база знаний, первые мысли и вся её работа.
    knowledge_since: datetime | None = None
    thought_since: datetime | None = None
    work_since: datetime | None = None

    @property
    def work_days(self) -> int:
        """Сколько дней прошло с начала её собственной работы."""
        return _days(self.work_since, self.today)


def _as_dt(value: Any) -> datetime | None:
    """Разобрать метку времени из базы — в UTC.

    В базе время в UTC (так пишет сам SQLite). Разбирать его как местное
    означало бы врать о часах: проект, заведённый в 06:52 местного времени,
    выглядел бы заведённым в 03:52.
    """
    return parse_db_ts(value)


def _local(value: datetime | None) -> datetime | None:
    """Метка времени в местном виде: так человек её и видит."""
    if value is None:
        return None
    return value.astimezone()


def _days(start: datetime | None, end: datetime) -> int:
    """Сколько дней прошло, считая день начала.

    Обе метки приводятся к местному времени: «сегодня» у человека — его день,
    а не UTC-день.
    """
    if not start:
        return 0
    begin = _local(start) or start
    finish = _local(end) or end
    return max(0, (finish.date() - begin.date()).days + 1)


def build_timeline(conn: sqlite3.Connection, now: datetime | None = None) -> Timeline:
    """Собрать хронологию из базы: знакомство, проекты, её работа."""
    # Сегодня — по местным часам человека, а не по UTC.
    today = now or datetime.now().astimezone()
    known_since = None
    try:
        row = conn.execute("SELECT MIN(ts) AS t FROM messages").fetchone()
        if row and row["t"]:
            known_since = _as_dt(row["t"])
    except sqlite3.Error:
        known_since = None

    projects: list[tuple[str, datetime]] = []
    try:
        for row in conn.execute("SELECT title, created_at FROM projects ORDER BY created_at"):
            title = str(row["title"] or "").strip()
            created = _as_dt(row["created_at"])
            if title and created:
                projects.append((title, created))
    except sqlite3.Error:
        projects = []

    work_since = min((created for _, created in projects), default=None)
    knowledge_since = _first_ts(conn, "knowledge")
    thought_since = _first_ts(conn, "solo_thoughts")
    for candidate in (knowledge_since, thought_since):
        if candidate and (work_since is None or candidate < work_since):
            work_since = candidate

    return Timeline(
        today=today,
        known_since=known_since,
        known_days=_days(known_since, today),
        projects=projects,
        knowledge_since=knowledge_since,
        thought_since=thought_since,
        work_since=work_since,
    )


def _first_ts(conn: sqlite3.Connection, table: str) -> datetime | None:
    """Самая ранняя метка времени в таблице."""
    try:
        row = conn.execute(f"SELECT MIN(ts) AS t FROM {table}").fetchone()
    except sqlite3.Error:
        return None
    if not row or not row["t"]:
        return None
    return _as_dt(row["t"])


def timeline_text(timeline: Timeline) -> str:
    """Правда о времени словами — для промпта."""
    parts: list[str] = []
    if timeline.known_since:
        parts.append(
            f"Ты знаешь его с {timeline.known_since:%d.%m} — это {timeline.known_days} дн."
        )
    else:
        parts.append("С какого дня ты его знаешь — неизвестно.")
    for title, created in timeline.projects:
        # Проекты — её собственные. Без «ты» модель приписывала их ему:
        # «проект он завёл в 03:52» — и это было неправдой.
        # Часы — местные: в базе время в UTC, а человек смотрит на свои часы.
        moment = _local(created) or created
        if moment.date() == timeline.today.date():
            parts.append(f"Ты завела проект «{title}» сегодня в {moment:%H:%M}.")
        else:
            parts.append(f"Ты завела проект «{title}» {moment:%d.%m}.")
    if timeline.work_since:
        parts.append(f"Свои записи в базе знаний у тебя с {timeline.work_since:%d.%m}.")
    parts.append(f"Сегодня {timeline.today:%d.%m}.")
    return " ".join(parts)


# Порядковые слова перед «неделю»: «вторую неделю» — это уже две недели.
_ORDINALS: tuple[tuple[str, int], ...] = (
    ("перв", 1),
    ("втор", 2),
    ("трет", 3),
    ("четверт", 4),
    ("четвёрт", 4),
    ("пят", 5),
    ("шест", 6),
    ("седьм", 7),
    ("восьм", 8),
    ("девят", 9),
    ("десят", 10),
)

# Счётные слова: сколько дней названо.
_COUNTS: dict[str, int] = {
    "один": 1,
    "одна": 1,
    "одну": 1,
    "одного": 1,
    "два": 2,
    "две": 2,
    "двух": 2,
    "двумя": 2,
    "три": 3,
    "четыре": 4,
    "пять": 5,
    "шесть": 6,
    "семь": 7,
    "восемь": 8,
    "девять": 9,
    "десять": 10,
    "пару": 2,
    "пара": 2,
    "несколько": 3,
}

# После этих слов срок ещё не наступил: это не заявление о прошлом.
_FUTURE = ("через", "следующ", "будущ")

# Слова, по которым видно, что речь о её собственной работе: её срок ограничен
# возрастом этой работы, а не временем знакомства.
_WORK_WORDS = ("баз", "запис", "заметк", "проект", "дневник", "мысл")


def _sentences(text: str) -> list[str]:
    parts = re.split(r"[.!?\n]+", text)
    return [part.strip() for part in parts if part.strip()]


def _claims(text: str) -> list[tuple[str, int]]:
    """Периоды, названные в тексте: (фрагмент, сколько дней)."""
    out: list[tuple[str, int]] = []
    low = text.lower()
    for match in re.finditer(r"недел", low):
        window = low[max(0, match.start() - 24) : match.start()]
        if any(mark in window for mark in _FUTURE):
            continue
        weeks = 1
        for prefix, num in _ORDINALS:
            if prefix in window:
                weeks = num
                break
        if re.match(r"\s*-две?\b", low[match.end() :]):
            weeks = max(weeks, 2)
        out.append((text[max(0, match.start() - 18) : match.end() + 4], weeks * 7))
    for match in re.finditer(
        r"(?P<num>\d+|несколько|пару|одну|одна|один|одного|два|две|двух|три|четыре|пять|"
        r"шесть|семь|восемь|девять|десять)\s+дн(?:я|ей|и|ь|ям|ях|ий)?",
        low,
    ):
        word = match.group("num")
        count = int(word) if word.isdigit() else _COUNTS.get(word, 1)
        out.append((text[max(0, match.start() - 18) : match.end() + 4], count))
    for match in re.finditer(r"\bмесяц(?:а|ев|ы|ом)?\b", low):
        window = low[max(0, match.start() - 24) : match.start()]
        if any(mark in window for mark in _FUTURE):
            continue
        out.append((text[max(0, match.start() - 18) : match.end() + 4], 30))
    return out


def _sentence_limit(sentence: str, timeline: Timeline) -> int:
    """Сколько дней вправе называть эта фраза."""
    limit = timeline.known_days
    low = sentence.lower()
    for title, created in timeline.projects:
        if title.lower() in low:
            limit = min(limit, _days(created, timeline.today))
    if "баз" in low or "запис" in low:
        limit = min(limit, _days(timeline.knowledge_since, timeline.today))
    if "мысл" in low:
        limit = min(limit, _days(timeline.thought_since, timeline.today))
    if any(word in low for word in _WORK_WORDS):
        limit = min(limit, timeline.work_days)
    return limit


def unsupported_period(text: str, timeline: Timeline) -> str:
    """Срок в тексте, которого нет в данных. Пустая строка — претензий нет.

    Проверяется по фразам: внутри одной фразы срок ограничен тем, что в ней
    названо — её проект или её работа.
    """
    for sentence in _sentences(text):
        limit = _sentence_limit(sentence, timeline)
        for fragment, days in _claims(sentence):
            if days > limit:
                return fragment.strip()
    return ""
