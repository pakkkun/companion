"""Состояние эмоций переживает перезапуск сервиса."""

from __future__ import annotations

import json
import time

import pytest

from companion.config import load_config
from companion.db.db import connect, init_db
from companion.emotions.core import EmotionCore, EmotionState


@pytest.fixture()
def db(tmp_path):
    conn = connect(tmp_path / "e.db")
    init_db(conn)
    yield conn
    conn.close()


def test_state_roundtrip(db):
    core = EmotionCore(load_config().emotions)
    state = EmotionState(
        pleasure=0.4, arousal=-0.2, dominance=0.3, label="тепло", intensity=0.6, reason="он был мил"
    )
    core.save(db, state)
    loaded = core.load(db)
    assert loaded.label == "тепло"
    assert abs(loaded.pleasure - 0.4) < 1e-6
    assert loaded.reason == "он был мил"


def test_broken_state_falls_back(db):
    db.execute(
        "INSERT INTO kv(key, value, updated_at) VALUES ('emotions:state', 'не json', datetime('now'))"
    )
    state = EmotionCore(load_config().emotions).load(db)
    assert state.label == "спокойно"


def test_empty_db_gives_default_state(db):
    assert EmotionCore(load_config().emotions).load(db).label == "спокойно"


def test_state_is_json_in_storage(db):
    core = EmotionCore(load_config().emotions)
    core.save(db, EmotionState(label="скука"))
    raw = db.execute("SELECT value FROM kv WHERE key='emotions:state'").fetchone()["value"]
    assert json.loads(raw)["label"] == "скука"


def test_recent_state_is_not_decayed_on_load(db):
    """Свежее состояние не должно «остывать» при перезапуске."""
    core = EmotionCore(load_config().emotions)
    now = time.time()
    fresh = EmotionState(pleasure=0.9, label="радость", intensity=0.8, updated_at=now)
    core.save(db, fresh)
    assert core.load(db).pleasure == 0.9
