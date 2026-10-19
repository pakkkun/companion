"""Время проекта: в базе оно в UTC, а человек думает в местном часовом поясе.

Метки времени в базе пишет сам SQLite (`datetime('now')`), то есть это всегда
UTC без часового пояса. Если сравнить такую метку с локальным `datetime.now()`,
разница в три часа выглядит как «он молчал три часа» — хотя человек только что
писал. Поэтому любое сравнение с меткой из базы идёт через UTC.
"""

from __future__ import annotations

from datetime import UTC, datetime


def parse_db_ts(value: object) -> datetime | None:
    """Метка времени из базы, приведённая к UTC. None — если разобрать нельзя."""
    text = str(value or "").strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def seconds_since(value: object, now: datetime | None = None) -> float | None:
    """Сколько секунд прошло с метки времени из базы.

    None — если метку не разобрать: тогда лучше не знать ничего, чем выдумать.
    """
    then = parse_db_ts(value)
    if then is None:
        return None
    moment = now or datetime.now(UTC)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return max(0.0, (moment - then).total_seconds())


def db_ts(moment: datetime | None = None) -> str:
    """Метка времени в том же виде, в каком её пишет SQLite: UTC, без пояса."""
    when = moment or datetime.now(UTC)
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return when.astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S")


def local_stamp(value: object, fmt: str = "%d.%m %H:%M") -> str:
    """Метка времени из базы в местном виде — так человек её и видит.

    В базе время в UTC; показывать его как есть — значит показывать на три
    часа раньше, чем на самом деле.
    """
    then = parse_db_ts(value)
    if then is None:
        return ""
    return then.astimezone().strftime(fmt)
