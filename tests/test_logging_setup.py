"""Логи: длинные сообщения обрезаются.

Описание кадра или разбор страницы — это сотни знаков, а строка лога от них
переносится в консоли на пол-экрана и ничего не говорит.
"""

from __future__ import annotations

import logging

from companion.logging_setup import MAX_LOG_CHARS, ShortMessage


def _record(message: str, args: tuple = ()) -> logging.LogRecord:
    return logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg=message,
        args=args,
        exc_info=None,
    )


def test_a_long_message_is_cut():
    record = _record("Слежение: %s", ("а" * 1000,))
    ShortMessage(200).filter(record)
    text = record.getMessage()
    assert len(text) <= 201
    assert text.endswith("…")


def test_a_short_message_stays_untouched():
    record = _record("Обычная строка")
    ShortMessage(200).filter(record)
    assert record.getMessage() == "Обычная строка"


def test_the_limit_is_respected():
    record = _record("б" * 500)
    ShortMessage(50).filter(record)
    assert len(record.getMessage()) <= 51


def test_the_limit_has_a_floor():
    """Слишком маленький лимит всё равно оставляет место для смысла."""
    record = _record("в" * 500)
    ShortMessage(1).filter(record)
    assert len(record.getMessage()) >= 40


def test_the_default_limit_is_sane():
    assert 40 <= MAX_LOG_CHARS <= 1000


def test_the_config_carries_the_limit():
    from companion.config import load_config

    assert load_config().service.log_max_chars == MAX_LOG_CHARS
