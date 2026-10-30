"""Слой доступа к БД: подключение, инициализация схемы, транзакции.

Одна база — один файл в data/. WAL-режим, чтобы чтение не блокировало запись.

Запросы из async-кода идут через `run_db` и его обёртки: sqlite3 блокирует
поток до конца запроса, а цикл событий не должен стоять из-за чтения памяти.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import itertools
import logging
import sqlite3
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

# БД обслуживает один поток: sqlite3 не терпит, когда одним соединением
# одновременно пользуются два потока (особенно когда один держит транзакцию).
# Один поток это запрещает — и заодно не даёт запросу встать в очередь.
_db_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="db")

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

# Вектора памяти: та же форма, что в schema.sql, но отдельной строкой — ею
# пользуется миграция для баз, созданных до появления нового ключа.
_MEMORY_VECTORS_SCHEMA = """
CREATE TABLE IF NOT EXISTS memory_vectors (
    vec_key   INTEGER PRIMARY KEY,
    record_id INTEGER NOT NULL,
    kind      TEXT NOT NULL,
    dim       INTEGER NOT NULL,
    model     TEXT NOT NULL DEFAULT '',
    vector    BLOB NOT NULL,
    created_at TEXT NOT NULL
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
    load_vec_extension(conn)
    return conn


def load_vec_extension(conn: sqlite3.Connection) -> bool:
    """Загрузить расширение sqlite-vec, если оно установлено.

    Оно нужно только для быстрого векторного поиска по памяти. Если его нет
    или загрузка не удалась, смысловой слой работает на Python-косинусе, так
    что отсутствие расширения не должно ронять сервис.
    """
    try:
        import sqlite_vec
    except ImportError:
        log.debug("sqlite-vec не установлен — векторный поиск будет медленнее")
        return False
    try:
        conn.enable_load_extension(True)
    except (AttributeError, sqlite3.NotSupportedError):
        # Сборка sqlite без поддержки расширений: векторный поиск останется
        # на Python-косинусе.
        return False
    try:
        sqlite_vec.load(conn)
    except Exception as exc:  # noqa: BLE001 - расширение необязательно
        log.debug("sqlite-vec не загрузился: %s", exc)
        return False
    finally:
        with contextlib.suppress(AttributeError, sqlite3.NotSupportedError):
            conn.enable_load_extension(False)
    return True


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
    _migrate_memory_vectors(conn)
    _migrate_image_dedup(conn)


def _migrate_memory_vectors(conn: sqlite3.Connection) -> None:
    """Привести таблицу векторов памяти к новой форме.

    Раньше ключом был id, а у реплик и фактов эти id пересекаются: два разных
    по смыслу текста делили одну строку. Теперь ключ — record_id * 2 + offset,
    и вектор помнит, каким провайдером посчитан: при смене провайдера старые
    векторы нельзя смешивать с новыми.
    """
    columns = {row["name"] for row in conn.execute("PRAGMA table_info(memory_vectors)")}
    if not columns:
        conn.executescript(_MEMORY_VECTORS_SCHEMA)
    elif "vec_key" not in columns:
        conn.execute("ALTER TABLE memory_vectors RENAME TO memory_vectors_legacy")
        conn.executescript(_MEMORY_VECTORS_SCHEMA)
        try:
            conn.execute(
                "INSERT INTO memory_vectors"
                "(vec_key, record_id, kind, dim, model, vector, created_at) "
                "SELECT id * 2 + CASE kind WHEN 'fact' THEN 1 ELSE 0 END, "
                "id, kind, dim, '', vector, created_at FROM memory_vectors_legacy"
            )
        except sqlite3.OperationalError as exc:
            log.warning("Старые векторы памяти не перенеслись: %s", exc)
        conn.execute("DROP TABLE memory_vectors_legacy")
        log.info("База обновлена: вектора памяти переведены на новый ключ")
    elif "model" not in columns:
        conn.execute("ALTER TABLE memory_vectors ADD COLUMN model TEXT NOT NULL DEFAULT ''")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_memory_vectors_kind "
        "ON memory_vectors(kind, vec_key)"
    )


def _merge_attachment(conn: sqlite3.Connection, keeper: int, duplicate: int) -> None:
    """Слить две записи об одном файле в одну.

    Связи и опоры переносятся на сохраняемую запись, отпечаток берётся из
    дубля, если у сохраняемой его ещё нет. Сам дубль удаляется: с его
    отпечатками, палитрой и связями — всё это уносит каскад.
    """
    if (
        conn.execute(
            "SELECT 1 FROM image_vectors WHERE image_id = ?", (keeper,)
        ).fetchone()
        is None
    ):
        conn.execute(
            "INSERT OR IGNORE INTO image_vectors(image_id, model, dim, vector, ts) "
            "SELECT ?, model, dim, vector, ts FROM image_vectors WHERE image_id = ?",
            (keeper, duplicate),
        )
    if (
        conn.execute(
            "SELECT 1 FROM image_palettes WHERE image_id = ?", (keeper,)
        ).fetchone()
        is None
    ):
        conn.execute(
            "INSERT OR IGNORE INTO image_palettes(image_id, model, dim, palette, ts) "
            "SELECT ?, model, dim, palette, ts FROM image_palettes WHERE image_id = ?",
            (keeper, duplicate),
        )
    for link in conn.execute(
        "SELECT kind, target_id, note FROM image_links WHERE image_id = ?",
        (duplicate,),
    ).fetchall():
        conn.execute(
            "INSERT OR IGNORE INTO image_links(image_id, kind, target_id, note) "
            "VALUES (?, ?, ?, ?)",
            (keeper, link["kind"], link["target_id"], link["note"]),
        )
    conn.execute("DELETE FROM image_links WHERE image_id = ?", (duplicate,))
    conn.execute(
        "INSERT OR IGNORE INTO character_profile_images(profile_id, image_id, ts) "
        "SELECT profile_id, ?, ts FROM character_profile_images WHERE image_id = ?",
        (keeper, duplicate),
    )
    conn.execute("DELETE FROM character_profile_images WHERE image_id = ?", (duplicate,))
    conn.execute("DELETE FROM attachments WHERE id = ?", (duplicate,))


def _migrate_image_dedup(conn: sqlite3.Connection) -> None:
    """Схлопнуть дубли картинок и запретить их появление.

    Старые базы могли получить две записи об одном файле: дедуп по sha256
    искал «сначала SELECT, потом INSERT», и две одновременные записи
    проходили мимо него. Теперь отпечаток защищён уникальным индексом, а
    связи — тоже, и гонка больше не создаёт второй записи.
    """
    groups = conn.execute(
        "SELECT sha256 FROM attachments WHERE sha256 != '' "
        "GROUP BY sha256 HAVING COUNT(*) > 1"
    ).fetchall()
    for group in groups:
        digest = str(group["sha256"] or "")
        rows = conn.execute(
            "SELECT id FROM attachments WHERE sha256 = ? ORDER BY id", (digest,)
        ).fetchall()
        keeper = int(rows[0]["id"])
        for extra in rows[1:]:
            _merge_attachment(conn, keeper, int(extra["id"]))
        log.info("База обновлена: дубли картинки %s схлопнуты", digest[:12])
    # Дубли связей: та же гонка, только в image_links.
    conn.execute(
        "DELETE FROM image_links WHERE id NOT IN ("
        "SELECT MIN(id) FROM image_links GROUP BY image_id, kind, COALESCE(target_id, -1)"
        ")"
    )
    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_attachments_sha_unique "
        "ON attachments(sha256) WHERE sha256 != ''"
    )
    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_image_links_unique "
        "ON image_links(image_id, kind, target_id) WHERE target_id IS NOT NULL"
    )
    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_image_links_unique_null "
        "ON image_links(image_id, kind) WHERE target_id IS NULL"
    )


def _migrate_profiles(conn: sqlite3.Connection) -> None:
    """Добавить образу вид и разрешить имя быть пустым.

    Таблицу приходится пересоздавать: у SQLite нельзя поменять
    «NOT NULL UNIQUE» на пустое имя и нельзя добавить колонку с ограничением.
    Пересоздание идёт при выключенных внешних ключах, иначе удаление старой
    таблицы стёрло бы связи с картинками.

    Всё пересоздание — одна транзакция: если процесс упадёт между удалением
    старой таблицы и переименованием новой, образы останутся на месте.
    """
    columns = {row["name"] for row in conn.execute("PRAGMA table_info(character_profiles)")}
    if "kind" in columns:
        return
    # PRAGMA foreign_keys нельзя менять внутри транзакции, поэтому выключаем
    # его до BEGIN и возвращаем как было.
    conn.execute("PRAGMA foreign_keys = OFF")
    # legacy_alter_table: не трогать ссылки на таблицу в других таблицах —
    # после переименования имя и так станет прежним.
    conn.execute("PRAGMA legacy_alter_table = ON")
    try:
        # BEGIN/COMMIT внутри скрипта: executescript сам по себе транзакцию не
        # оборачивает, и падение на середине оставило бы базу без таблицы.
        conn.executescript(
            """
            BEGIN IMMEDIATE;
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
            COMMIT;
            """
        )
    except Exception:
        # Откат: старая таблица с образами остаётся на месте.
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    finally:
        conn.execute("PRAGMA legacy_alter_table = OFF")
        conn.execute("PRAGMA foreign_keys = ON")
    log.info("База обновлена: у образов появился вид, имя может быть пустым")


# Счётчик имён точек сохранения: они должны быть разными, иначе вложенный
# откат съел бы чужую точку.
_savepoint_counter = itertools.count(1)


def _rollback_quietly(conn: sqlite3.Connection, nested: bool, savepoint: str) -> None:
    """Откатить транзакцию, не затерев исходную ошибку.

    Откат — служебное действие: если он сам падает, настоящая причина сбоя
    должна остаться видимой, а не потеряться в «rollback failed».
    """
    try:
        if nested:
            conn.execute(f"ROLLBACK TO {savepoint}")
            conn.execute(f"RELEASE {savepoint}")
        elif conn.in_transaction:
            conn.execute("ROLLBACK")
    except sqlite3.Error:
        log.exception("Не удалось откатить транзакцию")


@contextmanager
def transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """Атомарный блок записи; при исключении — откат.

    Вложенный вызов не открывает вторую транзакцию (SQLite так не умеет):
    вместо неё ставится точка сохранения, и откат внутреннего блока не уносит
    изменения внешнего. Ошибка COMMIT тоже означает откат — иначе соединение
    осталось бы внутри незакрытой транзакции и следующая запись падала бы с
    «cannot start a transaction within a transaction».
    """
    nested = conn.in_transaction
    savepoint = f"companion_sp_{next(_savepoint_counter)}"
    if nested:
        conn.execute(f"SAVEPOINT {savepoint}")
    else:
        conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
    except Exception:
        _rollback_quietly(conn, nested, savepoint)
        raise
    try:
        if nested:
            conn.execute(f"RELEASE {savepoint}")
        else:
            conn.execute("COMMIT")
    except Exception:
        _rollback_quietly(conn, nested, savepoint)
        raise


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


# --- То же самое, но вне цикла событий ------------------------------------------


async def run_db(func: Any, *args: Any, **kwargs: Any) -> Any:
    """Выполнить блокирующий вызов к БД в отдельном потоке.

    sqlite3 ждёт диск и блокирует поток до конца запроса. Если такой вызов
    сделать прямо в async-функции, цикл событий встанет на всё время запроса:
    панель замрёт, а Discord перестанет читать сообщения. Поэтому любой
    блокирующий вызов к БД из async-кода идёт сюда.
    """
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_db_executor, functools.partial(func, *args, **kwargs))


async def fetch_all_async(
    conn: sqlite3.Connection, sql: str, params: tuple | dict = ()
) -> list[sqlite3.Row]:
    """Все строки запроса — без остановки цикла событий."""
    return await run_db(fetch_all, conn, sql, params)


async def fetch_one_async(
    conn: sqlite3.Connection, sql: str, params: tuple | dict = ()
) -> sqlite3.Row | None:
    """Одна строка запроса — без остановки цикла событий."""
    return await run_db(fetch_one, conn, sql, params)


async def execute_async(
    conn: sqlite3.Connection, sql: str, params: tuple | dict = ()
) -> int:
    """Выполнить запрос и вернуть его lastrowid. None — если он пуст."""
    return await run_db(_execute, conn, sql, params)


def _execute(conn: sqlite3.Connection, sql: str, params: tuple | dict = ()) -> int:
    """Выполнить запрос и отдать lastrowid (внутреннее, для потока БД)."""
    cur = conn.execute(sql, params)
    return int(cur.lastrowid or 0)


async def get_kv_async(
    conn: sqlite3.Connection, key: str, default: str | None = None
) -> str | None:
    """Значение из служебной таблицы — без остановки цикла событий."""
    return await run_db(get_kv, conn, key, default)


async def set_kv_async(conn: sqlite3.Connection, key: str, value: str) -> None:
    """Записать значение в служебную таблицу — без остановки цикла событий."""
    await run_db(set_kv, conn, key, value)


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
