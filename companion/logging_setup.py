"""Логирование: консоль + ротируемый файл в data/logs, всё в UTF-8."""

from __future__ import annotations

import logging
import logging.handlers
import sys
from pathlib import Path

# Сколько знаков помещается в строку лога. Длинное сообщение (например, описание
# кадра) переносится в консоли на пол-экрана и ничего не говорит.
MAX_LOG_CHARS = 200


class ShortMessage(logging.Filter):
    """Обрезает длинные сообщения: в логе важна суть, а не простыня."""

    def __init__(self, max_chars: int = MAX_LOG_CHARS) -> None:
        super().__init__()
        self.max_chars = max(40, int(max_chars))

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:  # noqa: BLE001 - кривое сообщение не должно ломать лог
            return True
        if len(message) <= self.max_chars:
            return True
        record.msg = message[: self.max_chars] + "…"
        record.args = ()
        return True


def setup_logging(
    level: str = "INFO", logs_dir: Path | None = None, max_chars: int = MAX_LOG_CHARS
) -> None:
    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))

    # Повторный вызов не должен дублировать хендлеры (например, при перезапуске в дев-режиме)
    for handler in list(root.handlers):
        root.removeHandler(handler)

    formatter = logging.Formatter(
        fmt="%(asctime)s %(levelname)-7s %(name)-24s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    shortener = ShortMessage(max_chars)

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    console.addFilter(shortener)
    # На Windows-консоли кириллица ломается при cp866, поэтому насильно UTF-8
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    root.addHandler(console)

    if logs_dir is not None:
        logs_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.handlers.RotatingFileHandler(
            logs_dir / "companion.log",
            maxBytes=5 * 1024 * 1024,
            backupCount=5,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        file_handler.addFilter(shortener)
        root.addHandler(file_handler)
