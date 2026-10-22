"""Её собственная жизнь как источник чувств.

Проверки идут по временной базе (tmp_path), живая база не затрагивается:
тесты не должны оставлять следов в её памяти.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from companion.autonomy.loop import (
    LIFE_SILENCE_COOLDOWN,
    LIFE_SILENCE_HOURS,
    AutonomyLoop,
)
from companion.autonomy.sleep import Phase, SleepController
from companion.config import load_config
from companion.db.db import connect, init_db
from companion.emotions.core import EmotionCore, EmotionState
from companion.emotions.life import (
    LIFE_EVENTS,
    apply_life_event,
    life_event,
    save_state,
    short_reply_streak,
)

REPO_ROOT = load_config().root


@pytest.fixture()
def db(tmp_path: Path):
    conn = connect(tmp_path / "life.db")
    init_db(conn)
    yield conn
    conn.close()


@pytest.fixture()
def core():
    return EmotionCore(load_config(REPO_ROOT).emotions)


@pytest.fixture()
def cfg():
    return load_config(REPO_ROOT)


def _loop(db, cfg):
    loop = AutonomyLoop.__new__(AutonomyLoop)
    loop.conn = db
    loop.config = cfg
    loop.router = None
    loop.gateway = None
    loop.lifecycle = SleepController(cfg, db)
    loop.emotions = EmotionCore(cfg.emotions)
    return loop


# --- сами события -------------------------------------------------------------


def test_every_event_has_a_label_and_a_reason():
    """Событие без повода — просто сдвиг шкалы, а человек так не чувствует."""
    for kind, event in LIFE_EVENTS.items():
        assert event.label, kind
        assert event.reason, kind
        assert 0.0 < event.significance <= 1.0, kind
        assert len(event.deltas) == 3, kind


def test_an_unknown_event_changes_nothing(core, db):
    state = EmotionState(label="спокойно", intensity=0.4)
    after = apply_life_event(core, db, state, "несуществующее")
    assert after.label == state.label
    assert after.intensity == state.intensity


def test_silence_makes_her_anxious(core, db):
    state = apply_life_event(core, db, EmotionState(), "молчание", detail="молчит 5 ч")
    assert state.label == "тревога"
    assert state.intensity > 0.12
    assert "молчит 5 ч" in state.reason


def test_progress_wakes_her_interest(core, db):
    state = apply_life_event(core, db, EmotionState(), "прогресс", detail="двинула проект")
    assert state.label == "интерес"
    assert state.pleasure > 0.1


def test_a_failed_tool_irritates(core, db):
    before = EmotionState().pleasure
    state = apply_life_event(core, db, EmotionState(), "ошибка", detail="страница не открылась")
    assert state.label == "раздражение"
    assert state.pleasure < before


def test_scale_makes_the_event_weaker(core, db):
    strong = apply_life_event(core, db, EmotionState(), "прогресс", scale=1.0)
    weak = apply_life_event(core, db, EmotionState(), "прогресс", scale=0.2)
    assert weak.intensity < strong.intensity


def test_the_event_is_saved_and_logged(core, db):
    state = apply_life_event(core, db, EmotionState(), "вернулся", detail="он вернулся")
    save_state(core, db, state, context="он вернулся")
    assert core.load(db).label == state.label
    rows = db.execute("SELECT payload FROM machine_observations WHERE kind='emotion'").fetchall()
    assert rows


def test_life_event_lookup():
    assert life_event("скука") is None
    assert life_event("пусто") is not None


# --- короткие ответы ---------------------------------------------------------


def _say(db, text: str, channel: str = "web", chat_id: str = "local") -> None:
    db.execute(
        "INSERT INTO messages(ts, channel, chat_id, role, text) "
        "VALUES (datetime('now'), ?, ?, 'user', ?)",
        (channel, chat_id, text),
    )


def test_one_short_reply_is_not_irritation(db):
    """Один «ага» — он просто занят. Раздражает, когда это привычка."""
    _say(db, "ага")
    assert short_reply_streak(db, "web", "local") == 1


def test_three_short_replies_in_a_row(db):
    _say(db, "ага")
    _say(db, "угу")
    _say(db, "ладно")
    assert short_reply_streak(db, "web", "local") == 3


def test_the_streak_stops_at_a_normal_reply(db):
    _say(db, "ага")
    _say(db, "угу")
    _say(db, "а что у тебя там за босс?")
    assert short_reply_streak(db, "web", "local") == 0


def test_the_streak_is_counted_per_conversation(db):
    _say(db, "ага", channel="web", chat_id="local")
    _say(db, "ага", channel="discord:1", chat_id="discord:1")
    assert short_reply_streak(db, "web", "local") == 1
    assert short_reply_streak(db, "discord:1", "discord:1") == 1


# --- в автономии --------------------------------------------------------------


def test_the_silence_event_has_a_cooldown(db, cfg):
    """Тревога из-за тишины не должна накапливаться каждый тик."""
    loop = _loop(db, cfg)
    loop.lifecycle.state.last_user_ts = time.time() - (LIFE_SILENCE_HOURS + 1) * 3600
    loop._feel_silence()
    first = loop.emotions.load(db)
    assert first.label == "тревога"
    # Второй тик подряд — тишина та же, а состояние уже не растёт.
    loop._feel_silence()
    second = loop.emotions.load(db)
    assert second.intensity <= first.intensity + 0.001


def test_no_anxiety_while_she_sleeps(db, cfg):
    """Сон — не тревога."""
    loop = _loop(db, cfg)
    loop.lifecycle.state.phase = Phase.ASLEEP.value
    loop.lifecycle.state.last_user_ts = time.time() - 10 * 3600
    loop._feel_silence()
    assert loop.emotions.load(db).label != "тревога"


def test_short_silence_is_not_anxiety(db, cfg):
    loop = _loop(db, cfg)
    loop.lifecycle.state.last_user_ts = time.time() - 60
    loop._feel_silence()
    assert loop.emotions.load(db).label != "тревога"


def test_the_cooldown_constant_is_sane():
    """Пауза между тревогой по тишине — не меньше, чем час."""
    assert LIFE_SILENCE_COOLDOWN >= 60
