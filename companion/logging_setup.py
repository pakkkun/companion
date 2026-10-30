"""Логирование: консоль + ротируемый файл в data/logs, всё в UTF-8."""

from __future__ import annotations

import contextlib
import logging
import logging.handlers
import sys
from pathlib import Path

# Сколько знаков помещается в строку лога. Длинное сообщение (например, описание
# кадра) переносится в консоли на пол-экрана и ничего не говорит.
MAX_LOG_CHARS = 200

# Сколько байт читаем за раз, когда берём хвост лога. Лог весит мегабайты, а
# панели нужны последние строки: читать файл целиком на каждый запрос слишком
# дорого.
TAIL_CHUNK_BYTES = 64 * 1024


def tail_lines(path: Path, count: int, *, chunk_size: int = TAIL_CHUNK_BYTES) -> list[str]:
    """Последние строки файла — без чтения его целиком.

    Идём с конца файла блоками и останавливаемся, как только набрали нужное
    число строк. Так запрос к панели не грузит в память весь лог.
    """
    wanted = max(1, int(count))
    try:
        size = path.stat().st_size
    except OSError:
        return []
    if size <= 0:
        return []
    chunks: list[bytes] = []
    newlines = 0
    position = size
    with path.open("rb") as handle:
        while position > 0 and newlines <= wanted:
            read_size = min(chunk_size, position)
            position -= read_size
            handle.seek(position)
            block = handle.read(read_size)
            chunks.append(block)
            newlines += block.count(b"\n")
    text = b"".join(reversed(chunks)).decode("utf-8", errors="replace")
    return text.splitlines()[-wanted:]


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


class RepeatCollapse(logging.Filter):
    """Одинаковые сообщения подряд — одной строкой на каждое N-е.

    Потерянный сокет однажды дал 4885 одинаковых предупреждений за вечер:
    они вытеснили из лога всё остальное, а сказать нового было нечего.
    Первое сообщение пишется всегда, дальше — каждое N-е с числом повторов:
    так видно и что сломалось, и что это продолжается.
    """

    def __init__(self, every: int = 100) -> None:
        super().__init__()
        self.every = max(2, int(every))
        self._last: tuple[str, int, str] | None = None
        self._seen = 0

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:  # noqa: BLE001 - кривое сообщение не должно ломать лог
            return True
        key = (record.name, record.levelno, message)
        if key != self._last:
            self._last = key
            self._seen = 1
            return True
        self._seen += 1
        if self._seen % self.every:
            return False
        record.msg = f"{message} (повтор {self._seen} раз)"
        record.args = ()
        return True


def setup_logging(
    level: str = "INFO",
    logs_dir: Path | None = None,
    max_chars: int = MAX_LOG_CHARS,
    repeat_after: int = 100,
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
    console.addFilter(RepeatCollapse(repeat_after))
    # На Windows-консоли кириллица ломается при cp866, поэтому насильно UTF-8
    with contextlib.suppress(AttributeError, ValueError):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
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
        file_handler.addFilter(RepeatCollapse(repeat_after))
        root.addHandler(file_handler)
