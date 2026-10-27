"""Слой доступа к БД: подключение, инициализация схемы, транзакции.

Одна база — один файл в data/. WAL-режим, чтобы чтение не блокировало запись.
"""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

log = logging.getLogger(__name__)

SCHEMA_PATH = Path(__file__).with_name("schema.sql")
SCHEMA_VERSION = 1

# База знаний: та же схема, что и в schema.sql, но отдельной строкой — ею
# пользуется миграция для старых баз, где её ещё нет.
_KNOWLEDGE_SCHEMA = """
CREATE TABLE IF NOT EXISTS knowledge_categories (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    parent_id  INTEGER REFERENCES knowledge_categories(id) ON DELETE CASCADE,
    name       TEXT NOT NULL,
    ts         TEXT NOT NULL,
    updated_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_knowledge_categories_parent ON knowledge_categories(parent_id);
CREATE TABLE IF NOT EXISTS knowledge (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    category_id INTEGER REFERENCES knowledge_categories(id) ON DELETE SET NULL,
    title       TEXT NOT NULL,
    text        TEXT NOT NULL,
    source      TEXT NOT NULL DEFAULT '',
    confidence  REAL    NOT NULL DEFAULT 0.6,
    checked_at  TEXT,
    ts          TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_knowledge_category ON knowledge(category_id);
"""

# Образы: та же схема, что и в schema.sql, но отдельной строкой — ею
# пользуется миграция для старых баз, где их ещё нет.
_PROFILE_SCHEMA = """
CREATE TABLE IF NOT EXISTS character_profiles (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    name       TEXT UNIQUE,
    kind       TEXT NOT NULL DEFAULT 'person',
    note       TEXT NOT NULL DEFAULT '',
    ts         TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS character_profile_images (
    profile_id INTEGER NOT NULL REFERENCES character_profiles(id) ON DELETE CASCADE,
    image_id   INTEGER NOT NULL REFERENCES attachments(id) ON DELETE CASCADE,
    ts         TEXT NOT NULL DEFAULT (datetime('now')),
    PRIMARY KEY (profile_id, image_id)
);
CREATE INDEX IF NOT EXISTS idx_profile_images_profile
    ON character_profile_images(profile_id);
"""

# Палитры картинок: цветовая гамма, второй признак образа.
_PALETTE_SCHEMA = """
CREATE TABLE IF NOT EXISTS image_palettes (
    image_id INTEGER PRIMARY KEY REFERENCES attachments(id) ON DELETE CASCADE,
    model    TEXT    NOT NULL DEFAULT '',
    dim      INTEGER NOT NULL DEFAULT 0,
    palette  BLOB    NOT NULL,
    ts       TEXT    NOT NULL DEFAULT (datetime('now'))
);
"""


def connect(db_path: Path) -> sqlite3.Connection:
    """Открыть БД с настройками, нужными для одного процесса-сервиса."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(
        db_path,
        # isolation_level=None -> управляем транзакциями сами через transaction()
        isolation_level=None,
        check_same_thread=False,
        timeout=15.0,
    )
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = NORMAL")
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 15000")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    """Применить схему. Идемпотентно: можно вызывать на каждом старте."""
    schema = SCHEMA_PATH.read_text(encoding="utf-8")

    # FTS5 может быть недоступен в сборке sqlite — память должна работать и без него,
    # поэтому падение на virtual table не должно ронять старт сервиса.
    try:
        conn.executescript(schema)
    except sqlite3.OperationalError as exc:
        if "fts5" not in str(exc).lower():
            raise
        log.warning("FTS5 недоступен в этой сборке sqlite, полнотекстовый поиск отключён: %s", exc)
        fallback = "\n".join(line for line in schema.splitlines() if "messages_fts" not in line)
        conn.executescript(fallback)

    conn.execute("INSERT OR IGNORE INTO schema_version(version) VALUES (?)", (SCHEMA_VERSION,))
    _migrate(conn)
    log.info("Схема БД готова (версия %s)", SCHEMA_VERSION)


def _migrate(conn: sqlite3.Connection) -> None:
    """Догнать старую базу новыми колонками.

    CREATE TABLE IF NOT EXISTS не меняет уже созданную таблицу, поэтому
    недостающие колонки добавляем отдельно.
    """
    columns = {row["name"] for row in conn.execute("PRAGMA table_info(facts)")}
    if "retracted" not in columns:
        conn.execute("ALTER TABLE facts ADD COLUMN retracted INTEGER NOT NULL DEFAULT 0")
        log.info("База обновлена: в facts добавлена колонка retracted")
    if "source" not in columns:
        # Откуда факт: разговор, экран или её собственное решение.
        conn.execute("ALTER TABLE facts ADD COLUMN source TEXT NOT NULL DEFAULT ''")
        log.info("База обновлена: в facts добавлена колонка source")
    if "retracted_by" not in columns:
        # Кто перекрыл факт: '' (человек) или 'nightly' (ночная уборка).
        # Перекрытие человеком — его решение, и ночная уборка его не отменяет.
        conn.execute("ALTER TABLE facts ADD COLUMN retracted_by TEXT NOT NULL DEFAULT ''")
        log.info("База обновлена: в facts добавлена колонка retracted_by")
    tables = {row["name"] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "knowledge" not in tables:
        # База знаний появилась позже: у старой базы её просто нет.
        conn.executescript(_KNOWLEDGE_SCHEMA)
        log.info("База обновлена: добавлена база знаний")
    project_columns = {row["name"] for row in conn.execute("PRAGMA table_info(projects)")}
    if "next_step" not in project_columns:
        conn.execute("ALTER TABLE projects ADD COLUMN next_step TEXT")
        log.info("База обновлена: в projects добавлена колонка next_step")
    if "next_step_ts" not in project_columns:
        conn.execute("ALTER TABLE projects ADD COLUMN next_step_ts TEXT")
        log.info("База обновлена: в projects добавлена колонка next_step_ts")
    if "sources" not in project_columns:
        # Источники материала проекта: что читать, когда берётся за дело.
        conn.execute("ALTER TABLE projects ADD COLUMN sources TEXT")
        log.info("База обновлена: в projects добавлена колонка sources")
    if "character_profiles" not in tables:
        # Образы появились позже: у старой базы их просто нет.
        conn.executescript(_PROFILE_SCHEMA)
        log.info("База обновлена: добавлены образы")
    else:
        _migrate_profiles(conn)
    if "image_palettes" not in tables:
        # Палитра — второй признак образа (локация, стиль, предмет).
        conn.executescript(_PALETTE_SCHEMA)
        log.info("База обновлена: добавлены палитры картинок")


def _migrate_profiles(conn: sqlite3.Connection) -> None:
    """Добавить образу вид и разрешить имя быть пустым.

    Таблицу приходится пересоздавать: у SQLite нельзя поменять
    «NOT NULL UNIQUE» на пустое имя и нельзя добавить колонку с ограничением.
    Пересоздание идёт при выключенных внешних ключах, иначе удаление старой
    таблицы стёрло бы связи с картинками.
    """
    columns = {row["name"] for row in conn.execute("PRAGMA table_info(character_profiles)")}
    if "kind" in columns:
        return
    conn.commit()
    conn.execute("PRAGMA foreign_keys = OFF")
    # legacy_alter_table: не трогать ссылки на таблицу в других таблицах —
    # после переименования имя и так станет прежним.
    conn.execute("PRAGMA legacy_alter_table = ON")
    try:
        conn.executescript(
            """
            CREATE TABLE character_profiles_new (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                name       TEXT UNIQUE,
                kind       TEXT NOT NULL DEFAULT 'person',
                note       TEXT NOT NULL DEFAULT '',
                ts         TEXT NOT NULL DEFAULT (datetime('now')),
                updated_at TEXT NOT NULL DEFAULT (datetime('now'))
            );
            INSERT INTO character_profiles_new(id, name, kind, note, ts, updated_at)
                SELECT id, NULLIF(name, ''), 'person', note, ts, updated_at
                FROM character_profiles;
            DROP TABLE character_profiles;
            ALTER TABLE character_profiles_new RENAME TO character_profiles;
            """
        )
    finally:
        conn.execute("PRAGMA legacy_alter_table = OFF")
        conn.execute("PRAGMA foreign_keys = ON")
    log.info("База обновлена: у образов появился вид, имя может быть пустым")


@contextmanager
def transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """Атомарный блок записи; при исключении — откат."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
    except Exception:
        conn.execute("ROLLBACK")
        raise
    else:
        conn.execute("COMMIT")


# --- Небольшие хелперы, чтобы не таскать cursor по всему коду ------------------


def fetch_all(conn: sqlite3.Connection, sql: str, params: tuple | dict = ()) -> list[sqlite3.Row]:
    return conn.execute(sql, params).fetchall()


def fetch_one(conn: sqlite3.Connection, sql: str, params: tuple | dict = ()) -> sqlite3.Row | None:
    return conn.execute(sql, params).fetchone()


def get_kv(conn: sqlite3.Connection, key: str, default: str | None = None) -> str | None:
    row = fetch_one(conn, "SELECT value FROM kv WHERE key = ?", (key,))
    return row["value"] if row else default


def set_kv(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute(
        "INSERT INTO kv(key, value, updated_at) VALUES (?, ?, datetime('now')) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
        (key, value),
    )


def record_message(
    conn: sqlite3.Connection,
    *,
    channel: str,
    chat_id: str,
    role: str,
    text: str,
    persona_id: str = "her",
    pad: tuple[float, float, float] | None = None,
    emotion: str | None = None,
    mood_intensity: float | None = None,
    meta: dict | None = None,
) -> int:
    """Записать реплику. pad — состояние в момент реплики, чтобы чувства были согласованы во времени."""
    import json

    p, a, d = pad if pad else (None, None, None)
    cur = conn.execute(
        """
        INSERT INTO messages(ts, channel, chat_id, persona_id, role, text,
                             pad_p, pad_a, pad_d, emotion, mood_intensity, meta)
        VALUES (datetime('now'), ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            channel,
            chat_id,
            persona_id,
            role,
            text,
            p,
            a,
            d,
            emotion,
            mood_intensity,
            json.dumps(meta, ensure_ascii=False) if meta else None,
        ),
    )
    return int(cur.lastrowid or 0)
