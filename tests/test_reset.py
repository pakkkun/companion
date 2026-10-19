"""Сброс состояния: чистый лист по команде, без потери настроек и канала.

Проверка ровно на том, что важно: после сброса она ничего не помнит, полнотекстовый
индекс тоже (иначе удалённые реплики продолжают всплывать в промпте), а служебное
состояние Discord остаётся — ограничение аккаунта и номер последнего прочитанного
сообщения живут дольше любой переписки.
"""

from __future__ import annotations

import pytest

from companion.db.db import connect, init_db, set_kv
from companion.memory import store
from companion.memory.retrieve import retrieve
from companion.reset import reset_state


@pytest.fixture()
def db(tmp_path):
    conn = connect(tmp_path / "r.db")
    init_db(conn)
    yield conn
    conn.close()


def _fill(conn) -> None:
    """Насыпаем всего: переписку, факты, проекты, сводку дня и служебные ключи."""
    store.save_message(conn, channel="web", chat_id="local", role="user", text="привет, я Саша")
    store.save_message(conn, channel="web", chat_id="local", role="her", text="привет")
    store.add_fact(conn, "его зовут Саша", subject="user")
    conn.execute(
        "INSERT INTO projects(title, goal, status, created_at) "
        "VALUES ('свой рассказ', 'писать', 'active', datetime('now'))"
    )
    conn.execute("INSERT INTO episodes(day, summary) VALUES ('2026-10-19', 'день был')")
    set_kv(conn, "discord:last_chat", "1561782365972603040")
    set_kv(conn, "discord:restricted_until", "0")
    set_kv(conn, "sessions:web:local", "{}")
    conn.commit()


def test_reset_clears_memory_and_biography(db):
    _fill(db)
    report = reset_state(db)
    for table in ("messages", "facts", "projects", "episodes"):
        assert db.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0] == 0, table
    assert report["tables"]["messages"] == 2
    assert report["tables"]["projects"] == 1


def test_reset_rebuilds_fulltext_index(db):
    """Без пересборки индекса удалённые реплики продолжают всплывать в промпте."""
    _fill(db)
    assert retrieve(db, "Саша", limit=5)
    reset_state(db)
    assert retrieve(db, "Саша", limit=5) == []


def test_reset_keeps_discord_guard(db):
    _fill(db)
    reset_state(db)
    keys = {row[0] for row in db.execute("SELECT key FROM kv")}
    assert "discord:last_chat" in keys
    assert "discord:restricted_until" in keys
    assert "sessions:web:local" not in keys


def test_reset_removes_diary_files(tmp_path):
    conn = connect(tmp_path / "r2.db")
    init_db(conn)
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "2026-10.md").write_text("мысль: поспала и собрала день", encoding="utf-8")
    report = reset_state(conn, notes)
    assert report["notes"] == ["2026-10.md"]
    assert not (notes / "2026-10.md").exists()
    conn.close()
