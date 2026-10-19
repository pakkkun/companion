"""Сброс состояния: вернуть компаньону чистый лист.

Нужен, когда память набита тестовыми диалогами, выдуманными фактами и биографией,
которую она сама же сочинила. После сброса она ничего не помнит — и это честно:
в промпте так и написано, что память пуста.

Что не трогаем: настройки, личность (файлы промптов) и служебное состояние
Discord — ограничение аккаунта и номер последнего прочитанного сообщения
живут дольше любой переписки.
"""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

# Таблицы, где лежит её память и биография.
CLEARED_TABLES = (
    "messages",
    "facts",
    "activities",
    "machine_observations",
    "game_sessions",
    "projects",
    "episodes",
    "profile",
    "tool_audit",
    "memory_vectors",
    "approvals",
)

# Ключи в kv, которые описывают её состояние, а не канал.
CLEARED_KV_PREFIXES = (
    "sessions:",
    "emotions:",
    "facts:",
    "autonomy:",
    "games:",
    "machine:",
)


def reset_state(conn: sqlite3.Connection, notes_dir: Path | None = None) -> dict[str, Any]:
    """Очистить память, биографию и состояние. Возвращает, что именно убрано."""
    report: dict[str, Any] = {"tables": {}, "kv": 0, "notes": []}

    for table in CLEARED_TABLES:
        try:
            count = conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
        except sqlite3.Error as exc:
            log.warning("Таблицу %s пропустил: %s", table, exc)
            continue
        if not count:
            report["tables"][table] = 0
            continue
        conn.execute(f'DELETE FROM "{table}"')
        report["tables"][table] = int(count)

    # Полнотекстовый индекс живёт отдельно от таблицы: без пересборки он
    # продолжит отдавать удалённые реплики.
    try:
        conn.execute("INSERT INTO messages_fts(messages_fts) VALUES('rebuild')")
    except sqlite3.Error as exc:
        log.warning("Индекс переписки не пересобрал: %s", exc)

    keys = [
        row[0]
        for row in conn.execute("SELECT key FROM kv").fetchall()
        if str(row[0]).startswith(CLEARED_KV_PREFIXES)
    ]
    for key in keys:
        conn.execute("DELETE FROM kv WHERE key = ?", (key,))
    report["kv"] = len(keys)

    if notes_dir is not None and notes_dir.exists():
        for path in sorted(notes_dir.glob("*.md")):
            try:
                path.unlink()
            except OSError as exc:
                log.warning("Дневник %s не удалил: %s", path.name, exc)
                continue
            report["notes"].append(path.name)

    conn.commit()
    log.info(
        "Состояние сброшено: таблиц %s, ключей %d, записей дневника %d",
        report["tables"],
        report["kv"],
        len(report["notes"]),
    )
    return report


__all__ = ["CLEARED_TABLES", "CLEARED_KV_PREFIXES", "reset_state"]
