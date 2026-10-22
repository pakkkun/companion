"""Один ответ на несколько сообщений подряд.

Было: человек написал ссылку и «попробуй посмотреть этот пост» — она ответила
два раза, и второй ответ почти повторял первый.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from companion.config import load_config
from companion.db.db import connect, init_db
from companion.dialogue import _duplicate_reply

REPO_ROOT = load_config().root


@pytest.fixture()
def db(tmp_path: Path):
    conn = connect(tmp_path / "d.db")
    init_db(conn)
    yield conn
    conn.close()


def _said(db, text: str, seconds_ago: float = 30.0) -> None:
    from datetime import UTC, datetime, timedelta

    stamp = (datetime.now(UTC) - timedelta(seconds=seconds_ago)).isoformat(timespec="seconds")
    db.execute(
        "INSERT INTO messages(ts, channel, chat_id, role, text) "
        "VALUES (?, 'web', 'local', 'her', ?)",
        (stamp, text),
    )


def test_the_same_answer_twice_is_a_duplicate(db):
    _said(db, "Открыла. Это не пост, а аккаунт Carmen: в шапке закреп про город серого.")
    same = "Открыла. Это не пост, а аккаунт Carmen: в шапке закреп про город серого."
    assert _duplicate_reply(db, "web", "local", same)


def test_a_different_answer_is_not_a_duplicate(db):
    _said(db, "Открыла. Это не пост, а аккаунт Carmen: в шапке закреп про город серого.")
    other = "Кстати, у меня в базе знаний записано, что ты любишь HoMM V по ночам."
    assert not _duplicate_reply(db, "web", "local", other)


def test_a_short_answer_is_never_a_duplicate(db):
    _said(db, "Ок.")
    assert not _duplicate_reply(db, "web", "local", "Ок.")


def test_an_old_answer_does_not_block(db):
    """Спустя полчаса повторить можно: это уже другой разговор."""
    _said(db, "Открыла. Это не пост, а аккаунт Carmen: в шапке закреп про город серого.", 1800)
    same = "Открыла. Это не пост, а аккаунт Carmen: в шапке закреп про город серого."
    assert not _duplicate_reply(db, "web", "local", same)


def test_another_chat_is_not_a_duplicate(db):
    _said(db, "Открыла. Это не пост, а аккаунт Carmen: в шапке закреп про город серого.")
    same = "Открыла. Это не пост, а аккаунт Carmen: в шапке закреп про город серого."
    assert not _duplicate_reply(db, "discord", "other", same)


def test_the_rule_is_in_the_prompt():
    from companion.core.persona import load_persona

    persona = load_persona(load_config(REPO_ROOT))
    instructions = " ".join(persona.instructions.split())
    assert "не отвечай на каждое по отдельности" in instructions
    assert "один вопрос и один ответ" in instructions
