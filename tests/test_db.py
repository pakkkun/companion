"""Проверки схемы БД и базовых операций."""

from __future__ import annotations

import sqlite3

import pytest

from companion.db.db import (
    connect,
    get_kv,
    init_db,
    record_message,
    set_kv,
    transaction,
)

EXPECTED_TABLES = {
    "messages",
    "facts",
    "profile",
    "episodes",
    "activities",
    "projects",
    "machine_observations",
    "tool_audit",
    "kv",
    "model_probe",
    "memory_vectors",
}


@pytest.fixture()
def db(tmp_path):
    conn = connect(tmp_path / "test.db")
    init_db(conn)
    yield conn
    conn.close()


def test_schema_created(db: sqlite3.Connection):
    names = {
        row["name"] for row in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
    }
    assert EXPECTED_TABLES <= names


def test_message_roundtrip_keeps_state(db: sqlite3.Connection):
    mid = record_message(
        db,
        channel="telegram",
        chat_id="42",
        role="her",
        text="ну ладно",
        pad=(0.3, 0.2, -0.1),
        emotion="раздражение",
        mood_intensity=0.4,
    )
    row = db.execute("SELECT * FROM messages WHERE id = ?", (mid,)).fetchone()
    assert row["text"] == "ну ладно"
    assert row["pad_p"] == 0.3
    assert row["emotion"] == "раздражение"


def test_fts_index_follows_messages(db: sqlite3.Connection):
    record_message(db, channel="web", chat_id="local", role="user", text="шахматы вечером")
    found = db.execute(
        "SELECT rowid FROM messages_fts WHERE messages_fts MATCH 'шахматы'"
    ).fetchall()
    assert len(found) == 1


def test_transaction_rolls_back(db: sqlite3.Connection):
    with pytest.raises(RuntimeError):
        with transaction(db):
            db.execute(
                "INSERT INTO messages(ts, channel, chat_id, role, text) "
                "VALUES (datetime('now'), 'web', 'local', 'user', 'не должно сохраниться')"
            )
            raise RuntimeError("boom")
    count = db.execute("SELECT COUNT(*) AS c FROM messages").fetchone()["c"]
    assert count == 0


def test_kv_upsert(db: sqlite3.Connection):
    set_kv(db, "model_probe:space-bunny", '{"ok": true}')
    set_kv(db, "model_probe:space-bunny", '{"ok": false}')
    assert get_kv(db, "model_probe:space-bunny") == '{"ok": false}'
    assert get_kv(db, "нет-такого") is None


def test_nested_transaction_keeps_outer_changes(db: sqlite3.Connection):
    """Вложенный блок — точка сохранения: его откат не трогает внешний.

    Иначе упавший внутренний откат уносил бы с собой всё, что внешний
    блок уже записал, — а это уже и записанные факты, и связи.
    """
    with transaction(db):
        db.execute(
            "INSERT INTO messages(ts, channel, chat_id, role, text) "
            "VALUES (datetime('now'), 'web', 'local', 'user', 'внешнее')"
        )
        with pytest.raises(RuntimeError):
            with transaction(db):
                db.execute(
                    "INSERT INTO messages(ts, channel, chat_id, role, text) "
                    "VALUES (datetime('now'), 'web', 'local', 'user', 'внутреннее')"
                )
                raise RuntimeError("внутренний блок упал")
    texts = [row["text"] for row in db.execute("SELECT text FROM messages")]
    assert texts == ["внешнее"]


class _BrokenCommit:
    """Соединение, у которого COMMIT падает.

    Ошибка COMMIT — редкий, но важный случай: если её проглотить, база
    остаётся внутри незакрытой транзакции, и следующая запись падает с
    «cannot start a transaction within a transaction».
    """

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def __getattr__(self, name: str):  # noqa: ANN401 - прокси к соединению
        return getattr(self._conn, name)

    def execute(self, sql: str, *args, **kwargs):  # noqa: ANN002, ANN003
        if str(sql).strip().upper().startswith("COMMIT"):
            raise sqlite3.OperationalError("commit не прошёл")
        return self._conn.execute(sql, *args, **kwargs)


def test_failed_commit_rolls_back(db: sqlite3.Connection):
    """Ошибка COMMIT откатывает изменения и не оставляет транзакцию открытой."""
    broken = _BrokenCommit(db)
    with pytest.raises(sqlite3.OperationalError):
        with transaction(broken):
            db.execute(
                "INSERT INTO messages(ts, channel, chat_id, role, text) "
                "VALUES (datetime('now'), 'web', 'local', 'user', 'не должно сохраниться')"
            )
    count = db.execute("SELECT COUNT(*) AS c FROM messages").fetchone()["c"]
    assert count == 0
    assert not db.in_transaction


def test_old_profile_table_keeps_its_images_when_migrated(tmp_path):
    """Пересоздание таблицы образов не теряет ни образы, ни их картинки.

    Миграция пересоздаёт таблицу целиком: если процесс упадёт между
    удалением старой и переименованием новой, образы исчезли бы вместе со
    связями. Поэтому пересоздание идёт одной транзакцией.
    """
    conn = connect(tmp_path / "old.db")
    init_db(conn)
    cur = conn.execute(
        "INSERT INTO attachments(ts, path, filename) "
        "VALUES (datetime('now'), 'data/attachments/p.png', 'p.png')"
    )
    image_id = int(cur.lastrowid or 0)
    conn.execute("DROP TABLE character_profile_images")
    conn.execute("DROP TABLE character_profiles")
    conn.execute(
        "CREATE TABLE character_profiles ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "name TEXT NOT NULL UNIQUE, "
        "note TEXT NOT NULL DEFAULT '', "
        "ts TEXT NOT NULL DEFAULT (datetime('now')), "
        "updated_at TEXT NOT NULL DEFAULT (datetime('now')))"
    )
    conn.execute(
        "INSERT INTO character_profiles(id, name, note) VALUES (1, 'старый', 'заметка')"
    )
    conn.execute(
        "CREATE TABLE character_profile_images ("
        "profile_id INTEGER NOT NULL REFERENCES character_profiles(id) ON DELETE CASCADE, "
        "image_id INTEGER NOT NULL REFERENCES attachments(id) ON DELETE CASCADE, "
        "ts TEXT NOT NULL DEFAULT (datetime('now')), "
        "PRIMARY KEY (profile_id, image_id))"
    )
    conn.execute(
        "INSERT INTO character_profile_images(profile_id, image_id) VALUES (1, ?)",
        (image_id,),
    )

    init_db(conn)

    row = conn.execute("SELECT id, name, kind FROM character_profiles").fetchone()
    assert row is not None
    assert str(row["name"]) == "старый"
    assert str(row["kind"]) == "person"
    linked = conn.execute(
        "SELECT image_id FROM character_profile_images WHERE profile_id = 1"
    ).fetchall()
    assert [int(item["image_id"]) for item in linked] == [image_id]
    conn.close()


def test_old_duplicate_pictures_are_merged_on_start(tmp_path):
    """Старые дубли картинок схлопываются при старте, связи не теряются.

    Дедуп раньше был «сначала посмотри, потом вставь»: две гонки давали две
    записи об одном файле. Теперь такие дубли сливаются при миграции, а
    уникальный индекс не даёт им появиться снова.
    """
    conn = connect(tmp_path / "dupes.db")
    init_db(conn)
    # База «старая»: уникального индекса ещё нет, дубли возможны.
    conn.execute("DROP INDEX IF EXISTS idx_attachments_sha_unique")
    digest = "b" * 64
    for index, name in enumerate(("one.png", "two.png"), start=1):
        cur = conn.execute(
            "INSERT INTO attachments(ts, path, filename, sha256) "
            "VALUES (datetime('now'), ?, ?, ?)",
            (f"data/attachments/{name}", name, digest),
        )
        image_id = int(cur.lastrowid or 0)
        conn.execute(
            "INSERT INTO image_links(image_id, kind, target_id, note) "
            "VALUES (?, 'fact', ?, 'связь')",
            (image_id, index),
        )

    init_db(conn)

    rows = conn.execute("SELECT id FROM attachments WHERE sha256 = ?", (digest,)).fetchall()
    assert len(rows) == 1
    keeper = int(rows[0]["id"])
    links = conn.execute(
        "SELECT COUNT(*) FROM image_links WHERE image_id = ?", (keeper,)
    ).fetchone()[0]
    assert links == 2
    conn.close()
