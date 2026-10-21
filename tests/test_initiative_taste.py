"""Инициатива: о чём она пишет первой и как часто."""

from __future__ import annotations

import pytest

from companion.autonomy.initiative import Initiator
from companion.config import load_config
from companion.db.db import connect, init_db

REPO_ROOT = load_config().root


@pytest.fixture()
def db(tmp_path):
    conn = connect(tmp_path / "n.db")
    init_db(conn)
    yield conn
    conn.close()


@pytest.fixture()
def initiator(db):
    return Initiator(load_config(REPO_ROOT), db, router=object())


def _activity(conn, target: str, result: str) -> None:
    conn.execute(
        "INSERT INTO activities(ts, kind, target, result) "
        "VALUES (datetime('now'), 'self', ?, ?)",
        (target, result),
    )
    conn.commit()


def _her_message(conn, text: str) -> None:
    conn.execute(
        "INSERT INTO messages(ts, role, channel, chat_id, text) "
        "VALUES (datetime('now'), 'her', 'discord', '42', ?)",
        (text,),
    )
    conn.commit()


def _now() -> str:
    """Текущее время в том же виде, что и в журнале: тест не должен зависеть от часов."""
    from datetime import UTC, datetime

    return datetime.now(UTC).replace(tzinfo=None).strftime("%Y-%m-%d %H:%M:%S")


def test_her_own_reading_is_not_news(db, initiator):
    """Своё занятие — её дело, а не новость для него."""
    _activity(db, "notes.write", "оставила себе заметку")
    assert initiator._activity_is_worth_mentioning({"target": "notes.write", "ts": _now()}) is False


def test_something_new_is_news(db, initiator):
    """А вот новости — это уже новость."""
    _activity(db, "web.read_news", "про анонсы; победа")
    activity = {"target": "web.read_news", "result": "про анонсы; победа", "ts": _now()}
    assert initiator._activity_is_worth_mentioning(activity) is True


def test_the_same_news_is_not_told_twice(db, initiator):
    """Сказала про новости — второй раз не пересказывает."""
    _activity(db, "web.read_news", "прочитала 6 новостей")
    _her_message(db, "Читала новости, и одна зацепила")
    activity = {
        "target": "web.read_news",
        "result": "прочитала 6 новостей",
        "ts": "2026-10-21 00:00:00",
    }
    assert initiator._activity_is_worth_mentioning(activity) is False


def test_a_fresh_topic_is_still_worth_saying(db, initiator):
    """О чём она ещё не говорила — сказать можно."""
    _activity(db, "web.find_books", "искала книги")
    activity = {
        "target": "web.find_books",
        "result": "искала книги",
        "ts": _now(),
    }
    assert initiator._activity_is_worth_mentioning(activity) is True
