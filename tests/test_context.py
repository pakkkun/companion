"""Живой контекст: что она знает о его молчании прямо сейчас.

Реальный инцидент: в панели месяцами висела строка «Он не появлялся: 3 часов»,
потому что панель показывала контекст из прошлого хода, а сам счётчик молчания
давно считался иначе. Здесь проверяется именно то, что считается верно.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from companion.config import load_config
from companion.core.clock import db_ts
from companion.db.db import connect, init_db
from companion.dialogue import Dialogue
from companion.memory.store import save_message

REPO_ROOT = load_config().root


@pytest.fixture()
def db(tmp_path):
    conn = connect(tmp_path / "c.db")
    init_db(conn)
    yield conn
    conn.close()


@pytest.fixture()
def cfg():
    return load_config(REPO_ROOT)


@pytest.fixture()
def dialogue(db, cfg):
    # Роутер не нужен: контекст собирается без обращения к модели.
    return Dialogue(cfg, db, None)  # type: ignore[arg-type]


def _context(dialogue: Dialogue):  # noqa: ANN201 - собираем контекст как в панели
    state = dialogue.emotions.load(dialogue.conn)
    return dialogue.build_context("web", "local", state, "")


def test_absence_is_empty_when_he_never_wrote(dialogue):
    """Нет ни одной его реплики — молчания не было, и говорить о нём не о чем."""
    bundle = _context(dialogue)
    assert bundle.absence == ""
    assert "не появлялся" not in bundle.as_text()


def test_absence_counts_real_silence(dialogue):
    save_message(dialogue.conn, channel="web", chat_id="local", role="user", text="привет")
    three_hours_ago = db_ts(datetime.now(UTC) - timedelta(hours=3))
    dialogue.conn.execute("UPDATE messages SET ts = ?", (three_hours_ago,))
    dialogue.conn.commit()
    bundle = _context(dialogue)
    assert bundle.absence == "3 часа"
    assert "Он не появлялся: 3 часа" in bundle.as_text()


def test_absence_is_empty_right_after_he_wrote(dialogue):
    """Он только что писал — молчания нет, даже если до этого её не было."""
    save_message(dialogue.conn, channel="web", chat_id="local", role="user", text="я тут")
    bundle = _context(dialogue)
    assert bundle.absence == ""


def test_mention_comes_into_the_context(dialogue):
    """К ней обратились: в контексте видно, что было в беседе до призыва.

    Это контекст разговора, а не слова, которые ей сказали, — поэтому он
    отдельной строкой, а не частью его реплики.
    """
    state = dialogue.emotions.load(dialogue.conn)
    bundle = dialogue.build_context(
        "discord",
        "discord:42",
        state,
        "@Zera что скажешь?",
        mention="Тебя позвали в беседе.\nЧто было до тега:\n- он: ты тут?",
    )
    text = bundle.as_text()
    assert "Тебя позвали в беседе." in text
    assert "ты тут?" in text
    assert bundle.to_dict()["mention"].startswith("Тебя позвали")
