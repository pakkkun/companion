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


# --- повторы -------------------------------------------------------------------


def _pass(filter_, count: int, message: str = "socket.send() raised exception.") -> list[str]:
    """Сколько строк фильтр пропустит из count одинаковых подряд."""
    kept = []
    for _ in range(count):
        record = _record(message)
        if filter_.filter(record):
            kept.append(record.getMessage())
    return kept


def test_repeats_are_collapsed_with_a_count():
    """Одно и то же предупреждение каждые две секунды не должно съедать лог.

    Потерянный сокет однажды дал 4885 одинаковых строк за вечер.
    """
    from companion.logging_setup import RepeatCollapse

    kept = _pass(RepeatCollapse(every=100), 500)
    # Первая строка и каждая сотая: 1 + 5.
    assert len(kept) == 6
    assert kept[0] == "socket.send() raised exception."
    assert "повтор 100 раз" in kept[1]
    assert "повтор 500 раз" in kept[-1]


def test_a_new_message_breaks_the_series():
    """Другое сообщение между повторами — снова первая строка."""
    from companion.logging_setup import RepeatCollapse

    collapse = RepeatCollapse(every=100)
    assert collapse.filter(_record("раз"))
    assert collapse.filter(_record("раз")) is False
    assert collapse.filter(_record("два"))
    assert collapse.filter(_record("раз"))


def test_the_config_carries_the_repeat_limit():
    from companion.config import load_config

    assert load_config().service.log_repeat_after >= 2
