"""Время: в базе оно в UTC, а человек думает в местном часовом поясе.

Если эти два вида времени сравнить напрямую, разница в три часа выглядит
как «он молчал три часа» — хотя человек только что писал. Здесь это и
проверяется.
"""

from __future__ import annotations

from datetime import UTC, datetime

from companion.core.clock import db_ts, local_stamp, parse_db_ts, seconds_since


def test_fresh_db_stamp_is_just_now():
    """Свежая метка из базы — это «только что», а не «три часа назад»."""
    assert (seconds_since(db_ts()) or 0) < 60


def test_db_stamp_is_utc():
    """Метка, которую пишет SQLite, читается как UTC."""
    parsed = parse_db_ts("2026-10-19 18:01:34")
    assert parsed is not None
    assert parsed.tzinfo is not None
    assert parsed.utcoffset().total_seconds() == 0


def test_local_stamp_is_local_time():
    """Метку из базы показывают в местном времени, а не в UTC."""
    stamp = local_stamp("2026-10-19 18:01:34")
    expected = datetime(2026, 10, 19, 18, 1, 34, tzinfo=UTC).astimezone().strftime("%d.%m %H:%M")
    assert stamp == expected


def test_broken_stamp_gives_nothing():
    """Непонятная метка — это «не знаю», а не выдуманное время."""
    assert parse_db_ts("не дата") is None
    assert seconds_since("не дата") is None
    assert local_stamp("не дата") == ""
