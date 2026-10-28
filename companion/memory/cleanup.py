"""Уборка по возрасту: журнал аудита, мусор и загрузки.

Всё это копится само по себе: журнал вызовов инструментов, забытые файлы
в мусоре, скачанные файлы. Ничто из этого не исчезает само, а база и папки
растут, пока человек об этом не вспомнит.

Правила простые:
* срок задаётся конфигом, а не кодом;
* пустой или неположительный срок означает «не трогать» — уборка не должна
  превращаться в массовую потерю из-за забытой настройки;
* мусор убирается по дате изменения файла, а записи журнала — по метке
  времени из базы (она в UTC, как и всё остальное в базе);
* ссылки не трогаются: через них можно уйти за пределы папки.
"""

from __future__ import annotations

import logging
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

from ..core.clock import db_ts

log = logging.getLogger(__name__)


def prune_tool_audit(conn: sqlite3.Connection, keep_days: int) -> int:
    """Убрать записи журнала вызовов инструментов старше срока.

    Журнал нужен, чтобы понять, что она делала, но за полугодовой давности
    это уже археология: он растёт быстрее, чем читается.

    keep_days <= 0 — не трогать ничего.
    """
    if keep_days <= 0:
        return 0
    cutoff = db_ts(datetime.now(UTC) - timedelta(days=keep_days))
    try:
        cur = conn.execute("DELETE FROM tool_audit WHERE ts < ?", (cutoff,))
    except sqlite3.Error as exc:
        # Уборка не должна ронять сон: журнал потеряется, сон — нет.
        log.info("Журнал аудита не убран: %s", exc)
        return 0
    removed = int(cur.rowcount or 0)
    if removed:
        log.info("Записей журнала аудита убрано: %d", removed)
    return removed


def prune_files(folder: Path, keep_days: int) -> int:
    """Убрать файлы старше срока из папки (и из её подпапок).

    Возвращает, сколько файлов убрано. Пустые подпапки тоже убираются:
    иначе в мусоре остаются десятки пустых каталогов, но в счётчик они не
    идут — считаются только файлы.

    keep_days <= 0 — не трогать ничего.
    """
    if keep_days <= 0:
        return 0
    folder = Path(folder)
    if not folder.exists():
        return 0
    cutoff = (datetime.now(UTC) - timedelta(days=keep_days)).timestamp()
    removed = 0
    try:
        entries = list(folder.rglob("*"))
    except OSError as exc:
        log.info("Папка не прочитана: %s", exc)
        return 0
    for entry in entries:
        try:
            if entry.is_symlink():
                # Ссылка может вести куда угодно: трогать её нельзя.
                continue
            if not entry.is_file():
                continue
            if entry.stat().st_mtime >= cutoff:
                continue
            entry.unlink()
            removed += 1
        except OSError as exc:
            log.info("Старый файл не убран (%s): %s", entry, exc)
    dirs = _remove_empty_dirs(folder)
    if removed:
        log.info(
            "Из папки %s убрано файлов: %d (пустых папок: %d)",
            folder.name,
            removed,
            dirs,
        )
    return removed


def _remove_empty_dirs(folder: Path) -> int:
    """Убрать пустые подпапки. Саму папку не трогаем."""
    removed = 0
    try:
        dirs = sorted(
            (
                path
                for path in folder.rglob("*")
                if path.is_dir() and not path.is_symlink()
            ),
            key=lambda path: len(path.parts),
            reverse=True,
        )
    except OSError:
        return 0
    for path in dirs:
        try:
            next(path.iterdir())
        except StopIteration:
            try:
                path.rmdir()
                removed += 1
            except OSError:
                continue
        except OSError:
            continue
    return removed


__all__ = ["prune_files", "prune_tool_audit"]
