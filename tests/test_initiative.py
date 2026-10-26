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
    """Конфиг для тестов инициативы.

    Ночи в часах больше нет, поэтому набор тестов не зависит от времени
    запуска: «он рядом» передаётся явно, а порог присутствия в конфиге
    большой — иначе компьютер бездействующего тестового стенда решил бы,
    что человека рядом нет.
    """
    base = load_config(REPO_ROOT)
    return replace(base, autonomy=replace(base.autonomy, presence_away_seconds=900))


class FakeRouter:
    async def complete(self, role: str, messages, params=None):  # noqa: ANN001
        return "сыграла партию и проиграла. вот и день"


class BrokenRouter:
    async def complete(self, role: str, messages, params=None):  # noqa: ANN001
        raise RuntimeError("квота")


class ToolCallRouter:
    """Вместо реплики модель зовёт инструменты — так однажды улетел сырой JSON."""

    async def complete(self, role: str, messages, params=None):  # noqa: ANN001
        return (
            '{"tool": "discord.chats", "args": {}}'
            '{"tool": "discord.write_dm", "args": {"chat_id": "1", "text": "привет"}}'
        )


def set_phase(db: sqlite3.Connection, phase: str, last_user_hours_ago: float | None = None) -> None:
    """Готовим состояние: либо разговор, либо тишина."""
    now = datetime.now().timestamp()
    last = now if last_user_hours_ago is None else now - last_user_hours_ago * 3600
    set_kv(
        db,
        "autonomy:lifecycle",
        json.dumps({"phase": phase, "last_user_ts": last}, ensure_ascii=False),
    )


def add_activity(db: sqlite3.Connection, target: str = "web.read_news", result: str = "про анонсы") -> None:
    store.record_activity(db, "self", target=target, result=result, note="сама, без просьбы")


def add_her_message(db: sqlite3.Connection, minutes_ago: float = 1) -> None:
    """Её недавняя реплика — чтобы проверить паузу после собственного слова."""
    db.execute(
        "INSERT INTO messages(ts, channel, chat_id, role, text, meta) "
        "VALUES (datetime('now', ?), 'web', 'local', 'her', 'уже сказала', '{}')",
        (f"-{minutes_ago} minutes",),
    )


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
    assert "читала" in reason  # по-человечески, а не «web.read_news»


def test_yesterdays_activity_is_not_a_reason(db, cfg):
    """Вчерашнее занятие пересказывать нечего: повод должен быть свежим."""
    set_phase(db, Phase.IDLE.value, last_user_hours_ago=0.2)
    db.execute(
        "INSERT INTO activities(ts, kind, target, result) "
        "VALUES (datetime('now', '-1 day'), 'self', 'web.read_news', 'про анонсы')"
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


def test_never_writes_when_he_is_away(db, cfg):
    """Его нет рядом — писать в пустоту незачем."""
    set_phase(db, Phase.IDLE.value, last_user_hours_ago=9)
    add_activity(db)
    ok, reason = Initiator(cfg, db, FakeRouter()).may_write(Phase.IDLE.value, around=False)
    assert ok is False
    assert reason == "он отошёл"


def test_she_does_not_write_right_after_her_own_reply(db, cfg):
    """Ответ и инициатива одним залпом — это эхо, а не разговор."""
    set_phase(db, Phase.IDLE.value, last_user_hours_ago=9)
    add_activity(db)
    add_her_message(db, minutes_ago=1)
    ok, reason = Initiator(cfg, db, FakeRouter()).may_write(Phase.IDLE.value)
    assert ok is False
    assert reason == "она только что сказала"


def test_she_may_write_when_the_pause_has_passed(db, cfg):
    """Пауза — не запрет: через четверть часа повод снова работает."""
    set_phase(db, Phase.IDLE.value, last_user_hours_ago=9)
    add_activity(db)
    add_her_message(db, minutes_ago=30)
    ok, _ = Initiator(cfg, db, FakeRouter()).may_write(Phase.IDLE.value)
    assert ok is True


def test_zero_pause_turns_the_guard_off(db, cfg):
    set_phase(db, Phase.IDLE.value, last_user_hours_ago=9)
    add_activity(db)
    add_her_message(db, minutes_ago=1)
    no_pause = replace(
        cfg, autonomy=replace(cfg.autonomy, write_first_after_reply_minutes=0)
    )
    ok, _ = Initiator(no_pause, db, FakeRouter()).may_write(Phase.IDLE.value)
    assert ok is True


async def test_his_request_ignores_the_pause(db, cfg):
    """Он позвал — пауза не повод молчать."""
    set_phase(db, Phase.IDLE.value, last_user_hours_ago=9)
    add_activity(db)
    add_her_message(db, minutes_ago=1)
    result = await Initiator(cfg, db, FakeRouter()).write(force=True)
    assert result["wrote"] is True


async def test_personal_request_ignores_his_absence(db, cfg):
    """Его личная просьба — даже когда его рядом нет: человек позвал, ждать нечего."""
    set_phase(db, Phase.IDLE.value, last_user_hours_ago=9)
    add_activity(db)
    result = await Initiator(cfg, db, FakeRouter()).write(force=True, around=False)
    assert result["wrote"] is True


async def test_a_tool_call_json_never_becomes_her_words(db, cfg):
    """Сырой вызов инструмента — не реплика: он не должен улететь в чат."""
    set_phase(db, Phase.IDLE.value, last_user_hours_ago=9)
    add_activity(db)

    result = await Initiator(cfg, db, ToolCallRouter()).write(force=True)

    assert result["wrote"] is False
    assert db.execute("SELECT COUNT(*) FROM messages WHERE role = 'her'").fetchone()[0] == 0


async def test_no_frequency_limits_left(db, cfg):
    """Ограничений по частоте больше нет: ни кулдауна, ни дневного лимита.

    Предел теперь один — бюджет часа, и он общий со всеми её делами.
    """
    set_phase(db, Phase.IDLE.value, last_user_hours_ago=9)
    add_activity(db)
    initiator = Initiator(cfg, db, FakeRouter())
    first = await initiator.write()
    assert first["wrote"] is True

    # Пауза после собственной реплики — единственное ограничение, и время
    # здесь уже прошло: проверяем именно отсутствие дневного лимита.
    db.execute("UPDATE messages SET ts = datetime('now', '-1 hour') WHERE role = 'her'")
    state = initiator._initiative_state()
    state["last_ts"] = 0.0
    initiator._save_state(state)
    second = await initiator.write()
    assert second["wrote"] is True
    assert second["reason"]


async def test_next_possible_is_now_when_he_is_around(db, cfg):
    """Ограничений по частоте нет — значит, следующая попытка «сейчас»."""
    initiator = Initiator(cfg, db, FakeRouter())
    assert initiator.next_possible(around=True) == "сейчас"


async def test_next_possible_waits_until_he_returns(db, cfg):
    """Его нет рядом: панель показывает, что она ждёт его возвращения."""
    initiator = Initiator(cfg, db, FakeRouter())
    assert initiator.next_possible(around=False) == "когда он вернётся"


async def test_switch_in_config_keeps_her_quiet(db, cfg):
    set_phase(db, Phase.IDLE.value, last_user_hours_ago=9)
    add_activity(db)
    off = replace(cfg, autonomy=replace(cfg.autonomy, write_first=False))
    result = await Initiator(off, db, FakeRouter()).write()
    assert result["wrote"] is False
    assert result["reason"] == "выключено в конфиге"


# --- текст и запись ---------------------------------------------------------------


def test_the_look_she_quotes_keeps_names_whole(db, cfg):
    """В промпт инициативы кадр идёт без второго среза: имена не рвутся.

    Было два среза подряд — 200 знаков при записи и 300 при подстановке
    в промпт. Любой из них мог превратить «Болотный лорд» в «Болотный лор»,
    и она называла это как факт.
    """
    text = (
        "увидела в окне «#болото | Гоев квчег - Discord»: "
        + "а" * 250
        + " Болотный лорд"
    )
    db.execute(
        "INSERT INTO machine_observations(ts, kind, payload) "
        "VALUES (datetime('now'), 'screen', ?)",
        (text,),
    )
    look = Initiator(cfg, db, FakeRouter())._last_look()
    assert "Болотный лорд" in look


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
            return {"action": "читать", "detail": "новости", "mood": "скука"}

    loop.router = Router()
    # Проекты свежие: иначе долг по проекту перебьёт выбор модели.
    db.execute("UPDATE projects SET last_progress_ts = datetime('now')")
    result = await loop.tick(force=True)
    assert result["wrote_first"]["wrote"] is True
    assert result["acted"] is True
    assert result["tool"] == "web.read_news"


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
