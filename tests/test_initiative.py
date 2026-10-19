"""Инициатива: она пишет первая — но только когда это уместно.

Здесь важнее всего не «чтобы работало», а чтобы она не превратилась в спам-бота:
каждое «не должна» проверяется отдельно.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import replace
from datetime import datetime, timedelta

import pytest

from companion.autonomy.initiative import Initiator
from companion.autonomy.sleep import Phase, SleepController
from companion.config import load_config
from companion.db.db import connect, init_db, set_kv
from companion.memory import store

REPO_ROOT = load_config().root


@pytest.fixture()
def db(tmp_path):
    conn = connect(tmp_path / "i.db")
    init_db(conn)
    yield conn
    conn.close()


@pytest.fixture()
def cfg():
    """Конфиг, в котором тихие часы сейчас не действуют.

    Иначе набор тестов зависит от времени запуска: ночью половина тестов
    падала бы, днём — проходила. Окно с одинаковыми границами не действует
    никогда, а проверка тихих часов в тестах задаёт своё окно явно.
    """
    base = load_config(REPO_ROOT)
    return replace(base, autonomy=replace(base.autonomy, quiet_hours=("03:00", "03:00")))


class FakeRouter:
    async def complete(self, role: str, messages, params=None):  # noqa: ANN001
        return "сыграла партию и проиграла. вот и день"


class BrokenRouter:
    async def complete(self, role: str, messages, params=None):  # noqa: ANN001
        raise RuntimeError("квота")


def set_phase(db: sqlite3.Connection, phase: str, last_user_hours_ago: float | None = None) -> None:
    """Готовим состояние: либо разговор, либо тишина."""
    now = datetime.now().timestamp()
    last = now if last_user_hours_ago is None else now - last_user_hours_ago * 3600
    set_kv(
        db,
        "autonomy:lifecycle",
        json.dumps({"phase": phase, "last_user_ts": last}, ensure_ascii=False),
    )


def add_activity(db: sqlite3.Connection, target: str = "games.play", result: str = "ничья") -> None:
    store.record_activity(db, "self", target=target, result=result, note="сама, без просьбы")


# --- повод ---------------------------------------------------------------------


def test_silence_is_a_good_reason(db, cfg):
    set_phase(db, Phase.IDLE.value, last_user_hours_ago=9)
    assert Initiator(cfg, db, FakeRouter()).may_write(Phase.IDLE.value)[0] is True


def test_nothing_to_say_means_silence(db, cfg):
    """Свежий разговор без её дел — повода нет, значит молчит."""
    set_phase(db, Phase.IDLE.value, last_user_hours_ago=0.2)
    ok, reason = Initiator(cfg, db, FakeRouter()).may_write(Phase.IDLE.value)
    assert ok is False
    assert reason == "нет настоящего повода"


def test_recent_activity_is_a_reason(db, cfg):
    set_phase(db, Phase.IDLE.value, last_user_hours_ago=0.2)
    add_activity(db)
    ok, reason = Initiator(cfg, db, FakeRouter()).may_write(Phase.IDLE.value)
    assert ok is True
    assert "играла" in reason  # по-человечески, а не «games.play»


def test_yesterdays_activity_is_not_a_reason(db, cfg):
    """Вчерашнюю партию пересказывать нечего: повод должен быть свежим."""
    set_phase(db, Phase.IDLE.value, last_user_hours_ago=0.2)
    db.execute(
        "INSERT INTO activities(ts, kind, target, result) "
        "VALUES (datetime('now', '-1 day'), 'self', 'games.play', 'ничья')"
    )
    ok, reason = Initiator(cfg, db, FakeRouter()).may_write(Phase.IDLE.value)
    assert ok is False
    assert reason == "нет настоящего повода"


def test_boring_activity_is_not_a_reason(db, cfg):
    set_phase(db, Phase.IDLE.value, last_user_hours_ago=0.2)
    add_activity(db, target="machine.observe", result="он за компьютером")
    ok, reason = Initiator(cfg, db, FakeRouter()).may_write(Phase.IDLE.value)
    assert ok is False


def test_failed_activity_is_not_a_reason(db, cfg):
    set_phase(db, Phase.IDLE.value, last_user_hours_ago=0.2)
    add_activity(db, result="не вышло: квота")
    ok, _ = Initiator(cfg, db, FakeRouter()).may_write(Phase.IDLE.value)
    assert ok is False


# --- ограничения ----------------------------------------------------------------


def test_never_writes_during_conversation(db, cfg):
    set_phase(db, Phase.AWAKE.value)
    add_activity(db)
    ok, reason = Initiator(cfg, db, FakeRouter()).may_write(Phase.AWAKE.value)
    assert ok is False
    assert reason == "идёт разговор"


def test_never_writes_at_night(db, cfg):
    night = replace(cfg, autonomy=replace(cfg.autonomy, quiet_hours=("00:00", "23:59")))
    set_phase(night and db, Phase.IDLE.value, last_user_hours_ago=9)
    add_activity(db)
    ok, reason = Initiator(night, db, FakeRouter()).may_write(Phase.IDLE.value)
    assert ok is False
    assert reason == "тихие часы"


async def test_personal_request_ignores_quiet_hours(db, cfg):
    """Его личная просьба — и ночь не помеха: человек позвал, ждать нечего."""
    night = replace(cfg, autonomy=replace(cfg.autonomy, quiet_hours=("00:00", "23:59")))
    set_phase(db, Phase.IDLE.value, last_user_hours_ago=9)
    add_activity(db)
    result = await Initiator(night, db, FakeRouter()).write(force=True)
    assert result["wrote"] is True


async def test_no_frequency_limits_left(db, cfg):
    """Ограничений по частоте больше нет: ни кулдауна, ни дневного лимита.

    Предел теперь один — бюджет часа, и он общий со всеми её делами.
    """
    set_phase(db, Phase.IDLE.value, last_user_hours_ago=9)
    add_activity(db)
    initiator = Initiator(cfg, db, FakeRouter())
    first = await initiator.write()
    assert first["wrote"] is True

    # Сразу после этого — можно: никакой паузы и никакого «на сегодня хватит».
    state = initiator._initiative_state()
    state["last_ts"] = 0.0
    initiator._save_state(state)
    second = await initiator.write()
    assert second["wrote"] is True
    assert second["reason"]


async def test_next_possible_is_now_outside_quiet_hours(db, cfg):
    """Ограничений по частоте нет — значит, следующая попытка «сейчас»."""
    initiator = Initiator(cfg, db, FakeRouter())
    assert initiator.next_possible() == "сейчас"


async def test_next_possible_waits_for_the_morning(db, cfg):
    """Ночью она не пишет: панель показывает, когда её ждать."""
    night = replace(cfg, autonomy=replace(cfg.autonomy, quiet_hours=("00:00", "23:59")))
    initiator = Initiator(night, db, FakeRouter())
    assert initiator.next_possible() != "сейчас"


async def test_switch_in_config_keeps_her_quiet(db, cfg):
    set_phase(db, Phase.IDLE.value, last_user_hours_ago=9)
    add_activity(db)
    off = replace(cfg, autonomy=replace(cfg.autonomy, write_first=False))
    result = await Initiator(off, db, FakeRouter()).write()
    assert result["wrote"] is False
    assert result["reason"] == "выключено в конфиге"


# --- текст и запись ---------------------------------------------------------------


async def test_she_stays_quiet_without_a_model(db, cfg):
    """Нет модели — нет выдуманной реплики. Молчание честнее выдумки."""
    set_phase(db, Phase.IDLE.value, last_user_hours_ago=9)
    add_activity(db)
    result = await Initiator(cfg, db, BrokenRouter()).write()
    assert result["wrote"] is False
    assert result["reason"] == "нечего сказать"
    assert db.execute("SELECT COUNT(*) AS c FROM messages").fetchone()["c"] == 0


async def test_written_message_lands_in_chat_as_her_own(db, cfg):
    set_phase(db, Phase.IDLE.value, last_user_hours_ago=9)
    add_activity(db)
    initiator = Initiator(cfg, db, FakeRouter())
    result = await initiator.write()
    assert result["wrote"] is True

    rows = db.execute("SELECT role, text, meta FROM messages").fetchall()
    assert len(rows) == 1
    assert rows[0]["role"] == "her"
    meta = json.loads(rows[0]["meta"])
    assert meta["initiated"] is True
    assert meta["reason"]
    assert initiator.recent(limit=3)[0]["text"] == rows[0]["text"]


async def test_initiative_stays_visible_after_a_long_chat(db, cfg):
    """Обычный разговор не должен стирать её инициативу из панели."""
    set_phase(db, Phase.IDLE.value, last_user_hours_ago=9)
    add_activity(db)
    initiator = Initiator(cfg, db, FakeRouter())
    await initiator.write()

    for i in range(20):
        store.save_message(db, channel="web", chat_id="local", role="her", text=f"обычный ответ {i}")

    recent = initiator.recent(limit=5)
    assert len(recent) == 1, "инициативная реплика должна остаться видимой"
    assert "проиграла" in recent[0]["text"]


async def test_her_own_message_is_not_retrieved_as_his(db, cfg):
    """Реплика, написанная первой, не должна выглядеть как его слова."""
    set_phase(db, Phase.IDLE.value, last_user_hours_ago=9)
    add_activity(db)
    await Initiator(cfg, db, FakeRouter()).write()
    from companion.memory.retrieve import retrieve

    fragments = retrieve(db, "проиграла", limit=5)
    assert all(f.kind != "user" for f in fragments)


async def test_curiosity_is_spent_after_writing(db, cfg):
    set_phase(db, Phase.IDLE.value, last_user_hours_ago=9)
    add_activity(db)
    await Initiator(cfg, db, FakeRouter()).write()
    ctrl = SleepController(cfg, db)
    assert ctrl.state.curiosity_on == datetime.now().date().isoformat()


async def test_tick_can_trigger_a_message(db, cfg, monkeypatch):
    """Тик автономии умеет и написать первой, и сделать дело."""
    from companion.autonomy.loop import AutonomyLoop
    from companion.tools.builtin import register_all
    from companion.tools.gateway import ToolGateway
    from companion.tools.registry import Registry

    # Дневник свежий: иначе долг перебьёт выбор модели, и тест проверял бы не то.
    monkeypatch.setattr("companion.autonomy.loop.notes_age_hours", lambda: 0.1)
    set_phase(db, Phase.IDLE.value, last_user_hours_ago=9)
    add_activity(db)
    router = FakeRouter()
    gateway = ToolGateway(register_all(Registry()), cfg.tool_policy, db)
    loop = AutonomyLoop(
        cfg,
        db,
        router,
        gateway,
        SleepController(cfg, db),
        None,
        Initiator(cfg, db, router),
    )

    class Router(FakeRouter):
        async def structured(self, role, messages, schema, params=None):  # noqa: ANN001
            return {"action": "играть", "detail": "крестики", "mood": "скука"}

    loop.router = Router()
    result = await loop.tick(force=True)
    assert result["wrote_first"]["wrote"] is True
    assert result["acted"] is True
    assert result["tool"] == "games.play"


async def test_hourly_budget_is_the_limit(db, cfg, monkeypatch):
    """Бюджет часа — единственный предел для инициативы.

    Ограничений по частоте нет, поэтому когда бюджет исчерпан, она молчит:
    иначе она бы писала без остановки.
    """
    from companion.autonomy.loop import AutonomyLoop
    from companion.tools.builtin import register_all
    from companion.tools.gateway import ToolGateway
    from companion.tools.registry import Registry

    set_phase(db, Phase.IDLE.value, last_user_hours_ago=9)
    add_activity(db)
    router = FakeRouter()
    gateway = ToolGateway(register_all(Registry()), cfg.tool_policy, db)
    loop = AutonomyLoop(
        cfg,
        db,
        router,
        gateway,
        SleepController(cfg, db),
        None,
        Initiator(cfg, db, router),
    )
    monkeypatch.setattr(loop, "budget_left", lambda: 0)

    result = await loop.tick()
    assert result["wrote_first"]["wrote"] is False
    assert "бюджет" in result["wrote_first"]["reason"]


_ = timedelta  # используется в логике кулдауна через состояние, оставлено для ясности
