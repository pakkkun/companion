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


def _game(conn, opponent: str) -> None:
    conn.execute(
        "INSERT INTO game_sessions(ts, game, opponent, result) "
        "VALUES (datetime('now'), 'tic_tac_toe', ?, 'win')",
        (opponent,),
    )
    conn.commit()


def test_a_game_with_the_machine_is_not_news(db, initiator):
    """Сыграть с компьютером — её дело, а не новость для него."""
    _activity(db, "games.play", "крестики-нолики; победа")
    _game(db, "компьютер")
    assert initiator._activity_is_worth_mentioning({"target": "games.play", "ts": "2026-10-21 00:00:00"}) is False


def test_a_game_with_him_is_news(db, initiator):
    """А вот партия с ним — это уже новость."""
    _activity(db, "games.play", "крестики-нолики; победа")
    _game(db, "он")
    activity = {"target": "games.play", "result": "крестики-нолики; победа", "ts": "2026-10-21 00:00:00"}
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
        "ts": "2026-10-21 00:00:00",
    }
    assert initiator._activity_is_worth_mentioning(activity) is True
