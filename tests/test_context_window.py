"""Окно контекста в канале: позвали — и она остаётся в разговоре.

Окно скользящее (каждое сообщение продлевает), оно на канал, и закрывается
само, когда она решает, что тема ушла.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime, timedelta

import pytest

from companion.channels.discord import DiscordCompanion


def _stamp(minutes_ago: int = 1) -> str:
    when = datetime.now(UTC) - timedelta(minutes=minutes_ago)
    return when.isoformat().replace("+00:00", "Z")


@pytest.fixture()
def bot():
    """Бот с пустым окном: проверяем саму механику окна."""
    instance = DiscordCompanion.__new__(DiscordCompanion)
    instance._context_until = {}
    instance.context_minutes = 10.0
    return instance


def test_the_window_opens_and_slides(bot):
    """Позвали — окно открыто; каждое сообщение продлевает его."""
    bot._open_context("c1")
    assert bot._context_open("c1") is True
    first = bot._context_until["c1"]
    # Сообщение пришло — окно продлилось.
    bot._open_context("c1")
    assert bot._context_until["c1"] > first


def test_the_window_closes_when_it_is_over(bot):
    """Прошло время — окно закрыто, и в беседу она не лезет."""
    bot._context_until["c1"] = time.time() - 1
    assert bot._context_open("c1") is False
    assert "c1" not in bot._context_until


def test_the_window_is_per_channel(bot):
    """Окно открыто в одном канале — в другом её не звали."""
    bot._open_context("c1")
    assert bot._context_open("c2") is False


def test_the_note_says_what_the_window_is(bot):
    """В промпте она видит, что в контексте, и что отвечать не обязана."""
    note = bot._context_note("c1")
    assert "контекст" in note.lower()
    assert "не обязана" in note.lower()


def test_closing_the_window_is_possible(bot):
    """Тема ушла — окно закрыто."""
    bot._open_context("c1")
    bot._close_context("c1")
    assert bot._context_open("c1") is False


def test_a_stamp_is_not_needed():
    """Метка времени сообщения — как её отдаёт Discord."""
    assert _stamp().endswith("Z")
