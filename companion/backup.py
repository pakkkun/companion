"""Резервные копии базы.

Копировать файл базы обычным копированием нельзя: SQLite держит журнал
(WAL), и свежие изменения лежат в нём, а не в самом файле. Копия без журнала
теряет часть данных — так случилось однажды с копией, сделанной вручную.

Поэтому копия делается через штатный механизм SQLite: он снимает
согласованное состояние базы целиком, вместе с журналом.
"""

from __future__ import annotations

import logging
import sqlite3
import time
from pathlib import Path

log = logging.getLogger(__name__)

# Сколько копий храним: неделя ежедневных — достаточно, чтобы вернуться
# к любому дню и не раздувать папку.
KEEP = 7
BACKUP_DIR = "backups"


def backups_dir(root: Path) -> Path:
    """Папка с копиями: рядом с базой, но вне git (там личное)."""
    return Path(root) / "data" / BACKUP_DIR


def backup_now(root: Path, *, keep: int = KEEP) -> Path:
    """Сделать копию базы. Возвращает путь к свежей копии.

    Копия делается на живой базе, поэтому перед ней база «схлопывается»
    (checkpoint): журнал переносится в сам файл, и копия выходит цельной.
    """
    root = Path(root)
    db_path = root / "data" / "companion.db"
    if not db_path.exists():
        raise FileNotFoundError(f"нет базы: {db_path}")
    target_dir = backups_dir(root)
    target_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    target = target_dir / f"companion-{stamp}.db"
    # Две копии в одну секунду (тест, повторный запуск) не должны слиться:
    # у копии своё имя.
    counter = 1
    while target.exists():
        target = target_dir / f"companion-{stamp}-{counter}.db"
        counter += 1

    source = sqlite3.connect(db_path, timeout=30)
    try:
        source.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        dest = sqlite3.connect(target)
        try:
            with dest:
                source.backup(dest)
        finally:
            dest.close()
    finally:
        source.close()
    prune(root, keep=keep)
    log.info("Бэкап базы: %s", target.name)
    return target


def prune(root: Path, *, keep: int = KEEP) -> int:
    """Оставить только последние копии: старые — в мусор."""
    folder = backups_dir(root)
    if not folder.exists():
        return 0
    files = sorted(folder.glob("companion-*.db"), key=lambda p: p.stat().st_mtime, reverse=True)
    removed = 0
    for old in files[keep:]:
        try:
            old.unlink()
            removed += 1
        except OSError as exc:  # noqa: BLE001 - чистка не должна ломать сон
            log.debug("Старый бэкап не убран: %s", exc)
    return removed


def list_backups(root: Path) -> list[dict[str, object]]:
    """Что есть в папке с копиями."""
    folder = backups_dir(root)
    if not folder.exists():
        return []
    items: list[dict[str, object]] = []
    for path in sorted(folder.glob("companion-*.db"), key=lambda p: p.stat().st_mtime, reverse=True):
        stat = path.stat()
        items.append(
            {
                "file": path.name,
                "size_mb": round(stat.st_size / 1024 / 1024, 2),
                "when": time.strftime("%Y-%m-%d %H:%M", time.localtime(stat.st_mtime)),
            }
        )
    return items


__all__ = ["backup_now", "backups_dir", "list_backups", "prune"]
