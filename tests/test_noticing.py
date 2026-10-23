"""Внимание к нему: она замечает его действия и решает, что с ними делать.

Смысл: раз она живёт, информация приходит к ней сама. Увидев новое, она может
запомнить это о нём, сказать ему или сделать что-то — и может промолчать.
"""

from __future__ import annotations

import pytest

from companion.autonomy.initiative import Initiator
from companion.autonomy.loop import AutonomyLoop
from companion.autonomy.noticing import Noticer, app_name
from companion.autonomy.sleep import SleepController
from companion.config import load_config
from companion.db.db import connect, init_db
from companion.memory import store
from companion.tools.builtin import register_all
from companion.tools.gateway import ToolGateway
from companion.tools.registry import Registry

REPO_ROOT = load_config().root


@pytest.fixture()
def db(tmp_path):
    conn = connect(tmp_path / "n.db")
    init_db(conn)
    yield conn
    conn.close()


@pytest.fixture()
def cfg():
    return load_config(REPO_ROOT)


@pytest.fixture(autouse=True)
def he_is_around(monkeypatch):
    """Тесты не должны зависеть от того, трогал ли кто-то мышь: он рядом."""
    monkeypatch.setattr(
        "companion.autonomy.loop.presence",
        lambda config, **kwargs: {"around": True, "idle_seconds": 0.0},
    )


def fake_snapshot(monkeypatch, *, title="", idle=0.0, processes=()):  # noqa: ANN001
    """Подмена сенсоров: тесты не должны зависеть от того, что происходит на машине."""
    snapshot = {
        "active_window": title,
        "idle_seconds": idle,
        "idle_human": "только что",
        "watched_processes": [{"name": name} for name in processes],
        "summary": "",
    }
    monkeypatch.setattr("companion.machine.sensors.snapshot", lambda *a, **k: snapshot)
    return snapshot


def make_noticer(db, cfg, router=None) -> Noticer:  # noqa: ANN001
    return Noticer(cfg, db, router or object())


# --- что она видит --------------------------------------------------------------


def test_app_name_takes_the_program_not_the_document():
    """«main.py - Visual Studio Code» — это Visual Studio Code."""
    assert app_name("main.py - Visual Studio Code") == "Visual Studio Code"
    assert app_name("Discord") == "Discord"
    assert app_name("") == ""


def test_new_program_is_noticed(db, cfg, monkeypatch):
    fake_snapshot(monkeypatch, title="main.py - Visual Studio Code")
    noticer = make_noticer(db, cfg)
    notes = noticer.sample()
    assert notes == ["он открыл Visual Studio Code"]
    rows = db.execute("SELECT payload FROM machine_observations WHERE kind='machine'").fetchall()
    assert rows[0]["payload"] == "он открыл Visual Studio Code"


def test_nothing_changed_means_nothing_recorded(db, cfg, monkeypatch):
    """Иначе таблица наблюдений заполнится одинаковыми строками."""
    fake_snapshot(monkeypatch, title="Discord")
    noticer = make_noticer(db, cfg)
    noticer.sample()
    assert noticer.sample() == []
    count = db.execute("SELECT COUNT(*) AS c FROM machine_observations").fetchone()["c"]
    assert count == 1


def test_absence_and_return_are_noticed(db, cfg, monkeypatch):
    fake_snapshot(monkeypatch, title="Discord", idle=1000.0)
    noticer = make_noticer(db, cfg)
    assert "он отошёл от компьютера" in noticer.sample()
    fake_snapshot(monkeypatch, title="Discord", idle=5.0)
    assert "он вернулся за компьютер" in noticer.sample()


def test_watched_process_start_is_noticed(db, cfg, monkeypatch):
    fake_snapshot(monkeypatch, title="Discord", processes=["steam.exe"])
    noticer = make_noticer(db, cfg)
    assert "он запустил steam.exe" in noticer.sample()


# --- что она помнит -------------------------------------------------------------


def test_remember_stores_a_fact_about_him(db, cfg):
    noticer = make_noticer(db, cfg)
    result = noticer.remember("он пишет на питоне")
    assert result["ok"] is True
    row = db.execute("SELECT subject, text FROM facts WHERE id = ?", (result["fact_id"],)).fetchone()
    assert row["subject"] == "user"
    assert row["text"] == "он пишет на питоне"


def test_remember_refuses_the_same_fact_twice(db, cfg):
    noticer = make_noticer(db, cfg)
    assert noticer.remember("он пишет на питоне")["ok"] is True
    assert noticer.remember("он пишет на питоне")["ok"] is False


def test_remember_respects_the_daily_limit(db, cfg):
    from dataclasses import replace

    tiny = replace(cfg, autonomy=replace(cfg.autonomy, notice_facts_per_day=1))
    noticer = make_noticer(db, tiny)
    assert noticer.remember("он пишет на питоне")["ok"] is True
    assert noticer.remember("он любит тишину")["ok"] is False


def test_empty_fact_is_not_stored(db, cfg):
    noticer = make_noticer(db, cfg)
    assert noticer.remember("   ")["ok"] is False
    assert db.execute("SELECT COUNT(*) AS c FROM facts").fetchone()["c"] == 0


def test_the_autonomy_passes_the_policy_to_the_tools(cfg):
    """Инструменты должны видеть политику: иначе «снимки запрещены» там, где можно."""
    from companion.autonomy.loop import AutonomyLoop

    loop = AutonomyLoop.__new__(AutonomyLoop)
    loop.config = cfg
    loop.router = None
    loop.reader = None
    loop.tabs = None
    loop.discord = None
    ctx = loop._tool_ctx()
    assert ctx["policy"] is cfg.tool_policy
    assert "screenshot" in (ctx["policy"]["machine_observation"]["allowed"])


# --- что она разобрала ----------------------------------------------------------


def test_pending_hides_what_she_already_saw(db, cfg):
    noticer = make_noticer(db, cfg)
    db.execute(
        "INSERT INTO machine_observations(ts, kind, payload) "
        "VALUES (datetime('now'), 'machine', 'он открыл Discord')"
    )
    assert noticer.pending()[0]["text"] == "он открыл Discord"
    noticer.mark_seen(noticer.latest_id())
    assert noticer.pending() == []


def test_pending_ignores_old_observations(db, cfg):
    """«Он вернулся» три часа назад — не новость."""
    noticer = make_noticer(db, cfg)
    db.execute(
        "INSERT INTO machine_observations(ts, kind, payload) "
        "VALUES (datetime('now', '-3 hours'), 'machine', 'он вернулся за компьютер')"
    )
    assert noticer.pending() == []


def test_pending_ignores_old_screen_looks(db, cfg):
    """Экранный взгляд стареет быстрее: старый кадр — не повод говорить."""
    noticer = make_noticer(db, cfg)
    db.execute(
        "INSERT INTO machine_observations(ts, kind, payload) "
        "VALUES (datetime('now', '-30 minutes'), 'screen', 'увидела в окне «X»: старое')"
    )
    assert noticer.pending() == []


def test_a_fresh_screen_look_is_pending(db, cfg):
    """Свежий взгляд — повод."""
    noticer = make_noticer(db, cfg)
    db.execute(
        "INSERT INTO machine_observations(ts, kind, payload) "
        "VALUES (datetime('now', '-1 minutes'), 'screen', 'увидела в окне «X»: свежее')"
    )
    pending = noticer.pending()
    assert pending[0]["kind"] == "screen"
    assert pending[0]["age"] < 120


# --- её решение -----------------------------------------------------------------


class ReactionRouter:
    """Роутер-заглушка: отвечает решением, что делать с увиденным."""

    def __init__(self, plan: dict) -> None:
        self.plan = plan
        self.calls: list[str] = []

    async def structured(self, role: str, messages, schema, params=None):  # noqa: ANN001
        self.calls.append(str(messages[-1]["content"]))
        return self.plan


def make_loop(db, cfg, router):  # noqa: ANN001
    gateway = ToolGateway(register_all(Registry()), load_config(REPO_ROOT).tool_policy, db)
    initiator = Initiator(cfg, db, router)
    return AutonomyLoop(cfg, db, router, gateway, SleepController(cfg, db), initiator=initiator)


def seed_observation(db, text="он открыл Visual Studio Code"):  # noqa: ANN001
    db.execute(
        "INSERT INTO machine_observations(ts, kind, payload) "
        "VALUES (datetime('now'), 'machine', ?)",
        (text,),
    )


async def test_she_can_remember_on_her_own(db, cfg):
    router = ReactionRouter({"reaction": "запомнить", "fact": "он пишет в Visual Studio Code"})
    loop = make_loop(db, cfg, router)
    seed_observation(db)
    result = await loop._notice()
    assert result["acted"] is True
    assert result["kind"] == "запомнить"
    row = db.execute("SELECT text FROM facts ORDER BY id DESC LIMIT 1").fetchone()
    assert row["text"] == "он пишет в Visual Studio Code"


async def test_she_can_comment_on_what_she_saw(db, cfg):
    router = ReactionRouter({"reaction": "сказать", "message": "Ты опять за кодом?"})
    loop = make_loop(db, cfg, router)
    seed_observation(db)
    result = await loop._notice()
    assert result["acted"] is True
    rows = store.recent_messages(db, "web", "local", limit=5)
    assert rows[-1]["text"] == "Ты опять за кодом?"
    assert "увидела" in rows[-1]["meta"]


async def test_she_may_stay_silent(db, cfg):
    router = ReactionRouter({"reaction": "промолчать"})
    loop = make_loop(db, cfg, router)
    seed_observation(db)
    result = await loop._notice()
    assert result["acted"] is False
    assert db.execute("SELECT COUNT(*) AS c FROM messages").fetchone()["c"] == 0
    # Но увиденное разобрано: об этом она больше не думает.
    assert loop.noticer.pending() == []


async def test_the_reason_she_speaks_is_what_she_saw(db, cfg):
    router = ReactionRouter({"reaction": "сказать", "message": "Опять работаешь?"})
    loop = make_loop(db, cfg, router)
    seed_observation(db, "он отошёл от компьютера")
    await loop._notice()
    rows = store.recent_messages(db, "web", "local", limit=5)
    assert "он отошёл от компьютера" in rows[-1]["meta"]


async def test_she_does_not_speak_to_an_absent_man(db, cfg):
    """Его нет рядом — говорить в пустоту она не станет."""
    router = ReactionRouter({"reaction": "сказать", "message": "Ты опять за кодом?"})
    loop = make_loop(db, cfg, router)
    seed_observation(db)
    result = await loop._notice(around=False)
    assert result["acted"] is False
    assert db.execute("SELECT COUNT(*) AS c FROM messages").fetchone()["c"] == 0


async def test_noticing_can_be_switched_off(db, cfg):
    from dataclasses import replace

    off = replace(cfg, autonomy=replace(cfg.autonomy, notice_enabled=False))
    router = ReactionRouter({"reaction": "запомнить", "fact": "он пишет в Visual Studio Code"})
    loop = make_loop(db, off, router)
    seed_observation(db)
    result = await loop._notice()
    assert result["acted"] is False
    assert db.execute("SELECT COUNT(*) AS c FROM facts").fetchone()["c"] == 0


# --- взгляд на экран -------------------------------------------------------------


def seed_screen_look(db, text="увидела в окне «Clip Studio»: холст пустой"):  # noqa: ANN001
    """Наблюдение от её собственного взгляда на экран."""
    db.execute(
        "INSERT INTO machine_observations(ts, kind, payload) "
        "VALUES (datetime('now'), 'screen', ?)",
        (text,),
    )


def test_a_screen_look_is_an_observation_too(db, cfg):
    """Взгляд на экран — такое же наблюдение, просто другого рода."""
    noticer = make_noticer(db, cfg)
    noticer.record("увидела в окне «Discord»: переписка", kind="screen")
    pending = noticer.pending()
    assert pending[0]["text"] == "увидела в окне «Discord»: переписка"
    assert pending[0]["kind"] == "screen"


def test_a_long_look_keeps_the_name_whole(db, cfg):
    """Раньше наблюдение резалось ровно по 200 знакам — и рвало имена.

    Настоящий случай: в конце списка участников стояло «Болотный лорд»,
    срез приходился на последнюю букву, и она потом называла «Болотный лор».
    """
    noticer = make_noticer(db, cfg)
    head = "увидела в окне «#болото | Гоев квчег - Discord»: "
    # Имя начинается до 200-го знака и заканчивается после — как было на кадре.
    text = head + "а" * (200 - len(head) - 3) + " Болотный лорд"
    noticer.record(text, kind="screen")
    stored = db.execute(
        "SELECT payload FROM machine_observations ORDER BY id DESC LIMIT 1"
    ).fetchone()["payload"]
    assert "Болотный лорд" in stored
    assert len(stored) > 200


def test_a_very_long_look_is_cut_between_words(db, cfg):
    """Если описание всё-таки длиннее лимита, срез идёт по границе слова."""
    noticer = make_noticer(db, cfg)
    noticer.record("увидела в окне «Discord»: " + "слово " * 200, kind="screen")
    stored = db.execute(
        "SELECT payload FROM machine_observations ORDER BY id DESC LIMIT 1"
    ).fetchone()["payload"]
    assert stored.endswith("…")
    assert stored[:-1].endswith("слово")


async def test_what_she_saw_on_screen_can_be_remembered(db, cfg):
    """Прочитанное с экрана она запоминает: он это написал или показал — это его."""
    router = ReactionRouter({"reaction": "запомнить", "fact": "он рисует в Clip Studio"})
    loop = make_loop(db, cfg, router)
    seed_screen_look(db)
    result = await loop._notice()
    assert result["acted"] is True
    assert result["kind"] == "запомнить"
    row = db.execute("SELECT text FROM facts ORDER BY id DESC LIMIT 1").fetchone()
    assert row["text"] == "он рисует в Clip Studio"
