"""Её собственная жизнь как источник чувств.

Проверки идут по временной базе (tmp_path), живая база не затрагивается:
тесты не должны оставлять следов в её памяти.
"""

from __future__ import annotations

import asyncio
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from companion.autonomy.absence import AbsenceContext
from companion.autonomy.loop import AutonomyLoop
from companion.autonomy.sleep import Phase, SleepController
from companion.config import load_config
from companion.core.clock import db_ts
from companion.core.failures import is_technical_failure
from companion.db.db import connect, init_db
from companion.dialogue import Dialogue
from companion.emotions.core import EmotionCore, EmotionState
from companion.emotions.life import (
    LIFE_EVENTS,
    apply_life_event,
    is_silence_reason,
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


def test_a_failed_tool_does_not_change_her_mood(core, db):
    """Провал инструмента — техническая причина, а не событие её жизни."""
    before = EmotionState()
    state = apply_life_event(
        core, db, before, "ошибка", detail="страница не открылась"
    )
    assert state is before
    assert state.label == before.label


def test_technical_failure_context_is_not_in_emotion_history(core, db):
    """«429» и «ни одна модель» — не её чувства, в историю им нельзя."""
    core.log(
        db,
        EmotionState(label="раздражение", intensity=0.5),
        context="Ни одна модель роли 'summary' не ответила: Модель недоступна (429)",
    )
    rows = db.execute(
        "SELECT COUNT(*) AS c FROM machine_observations WHERE kind='emotion'"
    ).fetchone()
    assert rows["c"] == 0


def test_poisoned_state_from_failure_loads_neutral(core, db):
    """Если в состоянии остался технический провал, он не должен её держать."""
    core.save(
        db,
        EmotionState(
            label="раздражение",
            intensity=0.5,
            reason="Ни одна модель роли 'summary' не ответила: 429",
        ),
    )
    state = core.load(db)
    assert state.label != "раздражение"
    assert not is_technical_failure(state.reason)


def test_technical_failure_recognises_provider_errors():
    assert is_technical_failure("Ни одна модель роли 'summary' не ответила")
    assert is_technical_failure("Free usage limit reached")
    assert is_technical_failure("llmflare: timeout")
    assert not is_technical_failure("он не ответил на моё сообщение")
    assert not is_technical_failure("")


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


def test_silence_reason_is_recognised():
    """Повод про молчание узнаётся по тексту, а не по метке эмоции."""
    assert is_silence_reason("он давно не пишет: молчит 3 ч")
    assert is_silence_reason("ОН ДАВНО НЕ ПИШЕТ")
    assert not is_silence_reason("наконец написал после трёх часов молчания")
    assert not is_silence_reason("")


def test_return_replaces_the_silence_reason(core, db):
    """Он написал — повод «молчит 3 ч» больше не правда, и это видно в панели."""
    state = apply_life_event(core, db, EmotionState(), "молчание", detail="молчит 3 ч")
    assert is_silence_reason(state.reason)

    state = apply_life_event(core, db, state, "вернулся", detail="молчал 3 ч")

    assert state.label == "облегчение"
    assert not is_silence_reason(state.reason)
    assert "молчал 3 ч" in state.reason


class _CalmRouter:
    """Модель, которая на его реплику отвечает рядовой оценкой."""

    def last_call(self, role: str):  # noqa: ANN201 - как у настоящего роутера
        return None

    def chain(self, *args, **kwargs):  # noqa: ANN002, ANN003, ANN201
        return []

    def in_slow_lane(self, threshold_ms: int) -> bool:  # noqa: ARG002
        return False

    async def stream(self, *args, **kwargs):  # noqa: ANN002, ANN003, ANN201
        yield "Тут я."

    async def structured(self, role: str, *args, **kwargs):  # noqa: ANN002, ANN003, ANN201
        if role == "thinking":
            return {"thought": "он вернулся", "verdict": "answer", "place": ""}
        return {
            "event": "обычная реплика",
            "emotion": "спокойно",
            "valence": 0.1,
            "arousal": 0.05,
            "dominance": 0.0,
            "significance": 0.2,
            "reason": "он написал",
        }


async def test_his_reply_after_a_long_silence_changes_the_reason(db, cfg):
    """Повод «молчит 3 ч» не должен пережить его возвращение.

    Живой случай: в панели висело «он давно не пишет: молчит 3 ч», хотя он
    только что писал. Его реплика была слишком слабой, чтобы сдвинуть
    состояние, а повод оставался от тревоги — и выглядел как ложь.
    """
    core = EmotionCore(cfg.emotions)
    before = apply_life_event(core, db, EmotionState(), "молчание", detail="молчит 3 ч")
    save_state(core, db, before, context="он молчал")
    assert is_silence_reason(core.load(db).reason)

    three_hours_ago = db_ts(datetime.now(UTC) - timedelta(hours=3))
    db.execute(
        "INSERT INTO messages(ts, channel, chat_id, role, text) "
        "VALUES (?, 'web', 'local', 'user', 'привет')",
        (three_hours_ago,),
    )
    db.commit()

    dialogue = Dialogue(cfg, db, _CalmRouter())  # type: ignore[arg-type]
    await dialogue.handle("web", "local", "Как ты?")

    after = core.load(db)
    assert after.label == "облегчение"
    assert not is_silence_reason(after.reason)
    assert "молчал 3 ч" in after.reason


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


def test_the_silence_event_has_a_cooldown(db, cfg, monkeypatch):
    """Один шаг тишины — одно новое чувство, а не тревога каждый тик."""
    loop = _loop(db, cfg)
    ctx = AbsenceContext(
        hours=4.0,
        since=time.time() - 4 * 3600,
        local_time="15:00",
        hour=15,
        night=False,
        usual_messages=5,
        plans=(),
        last_words="",
    )
    monkeypatch.setattr("companion.autonomy.loop.read_absence", lambda *a, **k: ctx)

    asyncio.run(loop._feel_silence())
    first = loop.emotions.load(db)
    assert first.label == "тревога"
    thoughts = db.execute(
        "SELECT COUNT(*) FROM solo_thoughts WHERE source = 'absence'"
    ).fetchone()[0]
    assert thoughts == 1

    # Второй тик подряд — та же тишина, тот же шаг: состояние не растёт и
    # второй мысли нет.
    asyncio.run(loop._feel_silence())
    second = loop.emotions.load(db)
    assert second.intensity <= first.intensity + 0.001
    assert (
        db.execute("SELECT COUNT(*) FROM solo_thoughts WHERE source = 'absence'").fetchone()[0]
        == 1
    )


def test_no_anxiety_while_she_sleeps(db, cfg, monkeypatch):
    """Сон — не тревога."""
    loop = _loop(db, cfg)
    loop.lifecycle.state.phase = Phase.ASLEEP.value
    monkeypatch.setattr(
        "companion.autonomy.loop.read_absence",
        lambda *a, **k: pytest.fail("во сне она не считает часы его тишины"),
    )
    asyncio.run(loop._feel_silence())
    assert loop.emotions.load(db).label != "тревога"


def test_short_silence_is_not_anxiety(db, cfg):
    asyncio.run(_loop(db, cfg)._feel_silence())
    assert _loop(db, cfg).emotions.load(db).label != "тревога"


def test_the_absence_thresholds_are_sane():
    """Порог и шаг тишины — не мельче часа, иначе тревога дробится в шум."""
    config = load_config(REPO_ROOT).autonomy
    assert config.absence_first_hours >= 1
    assert config.absence_step_hours >= 1
    assert config.absence_max_steps >= 1
