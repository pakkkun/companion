"""Реестр сессий: параллельные ходы не затирают друг друга.

Раньше весь реестр лежал в одном ключе kv и перезаписывался целиком: ход в
вебе и сообщение из Discord, идущие одновременно, теряли по счётчику, а
иногда и целую сессию. Теперь у каждой сессии своя запись, а чтение и запись
идут под замком и в одной транзакции.
"""

from __future__ import annotations

import json
import threading

import pytest

from companion.core.session import (
    SESSIONS_INDEX,
    SESSIONS_KEY,
    Session,
    SessionRegistry,
)
from companion.db.db import connect, get_kv, init_db, set_kv
from companion.reset import reset_state


@pytest.fixture()
def db(tmp_path):
    conn = connect(tmp_path / "s.db")
    init_db(conn)
    yield conn
    conn.close()


def test_turns_are_counted(db):
    """Каждый ход увеличивает счётчик своей сессии."""
    registry = SessionRegistry(db)

    first = registry.register_turn("web", "local", "2026-10-29 10:00:00")
    second = registry.register_turn("web", "local", "2026-10-29 10:01:00")

    assert first.turns == 1
    assert second.turns == 2
    assert second.last_user_ts == "2026-10-29 10:01:00"
    assert second.conversation == "web:local"


def test_parallel_turns_do_not_lose_counters(db):
    """Два хода одновременно: оба засчитываются, ни один не теряется."""
    registry = SessionRegistry(db)
    barrier = threading.Barrier(2)

    def turn(ts: str) -> None:
        barrier.wait()
        registry.register_turn("web", "local", ts)

    threads = [
        threading.Thread(target=turn, args=("2026-10-29 10:00:00",)),
        threading.Thread(target=turn, args=("2026-10-29 10:01:00",)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    session = registry.get("web", "local")
    assert session.turns == 2


def test_a_turn_from_another_process_is_not_lost(tmp_path, monkeypatch):
    """Два процесса пишут одну сессию: ход не теряется.

    Первый процесс читает запись и задерживается на записи, второй в это время
    начинает свой ход. Без общей транзакции второй прочитал бы старое число, и
    один из ходов потерялся бы.
    """
    path = tmp_path / "s.db"
    first = connect(path)
    init_db(first)
    second = connect(path)
    try:
        registry_a = SessionRegistry(first)
        registry_b = SessionRegistry(second)
        original_read = SessionRegistry._read
        delay = threading.Event()

        def slow_read(self, channel, chat_id):  # noqa: ANN001, ANN202
            data = original_read(self, channel, chat_id)
            if threading.current_thread().name == "first-turn":
                delay.set()
                # Держим первую транзакцию, пока второй процесс начинает свою.
                delay.wait(timeout=5)
            return data

        monkeypatch.setattr(SessionRegistry, "_read", slow_read)

        def first_turn() -> None:
            registry_a.register_turn("web", "local", "2026-10-29 10:00:00")

        def second_turn() -> None:
            delay.wait(timeout=5)
            registry_b.register_turn("web", "local", "2026-10-29 10:01:00")

        thread_a = threading.Thread(target=first_turn, name="first-turn")
        thread_b = threading.Thread(target=second_turn, name="second-turn")
        thread_a.start()
        thread_b.start()
        thread_a.join(timeout=10)
        thread_b.join(timeout=10)

        assert SessionRegistry(first).get("web", "local").turns == 2
    finally:
        first.close()
        second.close()


def test_sessions_do_not_overwrite_each_other(db):
    """Сессии разных бесед не мешают друг другу."""
    registry = SessionRegistry(db)
    registry.register_turn("web", "local", "2026-10-29 10:00:00")
    registry.register_turn("discord", "123", "2026-10-29 10:00:00")

    registry.save(
        Session(channel="web", chat_id="local", turns=7, conversation="web:local")
    )

    assert registry.get("web", "local").turns == 7
    assert registry.get("discord", "123").turns == 1


def test_all_lists_every_session(db):
    """Все сессии видны в списке — панель показывает их по одной."""
    registry = SessionRegistry(db)
    registry.register_turn("web", "local", "2026-10-29 10:00:00")
    registry.register_turn("discord", "123", "2026-10-29 10:00:00")

    sessions = registry.all()

    assert {(s.channel, s.chat_id) for s in sessions} == {
        ("web", "local"),
        ("discord", "123"),
    }


def test_legacy_registry_is_split_into_separate_records(db):
    """Старый общий реестр разносится по записям и удаляется."""
    legacy = {
        "web:local": {
            "channel": "web",
            "chat_id": "local",
            "persona_id": "her",
            "last_user_ts": "2026-10-20 09:00:00",
            "turns": 12,
            "conversation": "web:local",
        }
    }
    set_kv(db, SESSIONS_KEY, json.dumps(legacy, ensure_ascii=False))

    registry = SessionRegistry(db)

    session = registry.get("web", "local")
    assert session.turns == 12
    assert session.last_user_ts == "2026-10-20 09:00:00"
    assert get_kv(db, SESSIONS_KEY) is None
    assert registry.all()[0].chat_id == "local"


def test_migration_does_not_lose_a_newer_record(db):
    """Если запись сессии уже есть, старый общий реестр её не затирает."""
    registry = SessionRegistry(db)
    registry.register_turn("web", "local", "2026-10-29 10:00:00")
    legacy = {
        "web:local": {
            "channel": "web",
            "chat_id": "local",
            "persona_id": "her",
            "last_user_ts": "2026-10-20 09:00:00",
            "turns": 1,
            "conversation": "web:local",
        }
    }
    set_kv(db, SESSIONS_KEY, json.dumps(legacy, ensure_ascii=False))

    fresh = SessionRegistry(db)

    assert fresh.get("web", "local").turns == 1


def test_reset_clears_session_records(db):
    """Сброс состояния убирает и сессии: отдельные ключи тоже под префиксом."""
    registry = SessionRegistry(db)
    registry.register_turn("web", "local", "2026-10-29 10:00:00")

    reset_state(db)

    assert get_kv(db, SESSIONS_INDEX) is None
    assert SessionRegistry(db).all() == []
