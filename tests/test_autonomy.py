"""Проверки её собственной жизни: сон, проекты, бюджет, тики автономии."""

from __future__ import annotations

import sqlite3
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from companion.autonomy import projects
from companion.autonomy.activities import SELF_ACTIVITY, weighted_choice
from companion.autonomy.loop import AutonomyLoop
from companion.autonomy.sleep import Phase, SleepController
from companion.config import load_config
from companion.db.db import connect, init_db
from companion.memory import store
from companion.memory.dream import Dreamer
from companion.tools.builtin import register_all
from companion.tools.gateway import ToolGateway
from companion.tools.registry import Registry

REPO_ROOT = load_config().root


@pytest.fixture()
def db(tmp_path):
    conn = connect(tmp_path / "a.db")
    init_db(conn)
    yield conn
    conn.close()


@pytest.fixture()
def cfg():
    return load_config(REPO_ROOT)


@pytest.fixture(autouse=True)
def fresh_diary(monkeypatch):
    """Тесты не должны зависеть от настоящего дневника: он пуст и свежий.

    Иначе пустой data/notes превращается в «долг» (надо записать первую мысль),
    и тесты на другие вещи начинают падать в зависимости от состояния папки.
    """
    monkeypatch.setattr("companion.autonomy.loop.notes_age_hours", lambda: 0.1)


@pytest.fixture(autouse=True)
def offline_news(monkeypatch):
    """Новости в тестах — из заглушки: сеть не должна решать, пройдёт тест или нет.

    web.read_news ходит в настоящие RSS-ленты. Один таймаут — и занятия не
    было, записи в журнале нет, а проверка «чем занялась» падает на пустом
    last_action. Правила автономии проверяются не интернетом.
    """
    rss = (
        '<?xml version="1.0" encoding="utf-8"?><rss><channel>'
        "<item><title>Первая новость</title><link>https://example.org/1</link></item>"
        "<item><title>Вторая новость</title><link>https://example.org/2</link></item>"
        "</channel></rss>"
    )

    class _Response:
        text = rss

        def raise_for_status(self) -> None:
            return None

    async def _get(self, url, **kwargs):  # noqa: ANN001, ANN202 - подмена сети
        return _Response()

    monkeypatch.setattr(httpx.AsyncClient, "get", _get)


class FakeRouter:
    """Роутер-заглушка: решение и сводка не должны зависеть от сети."""

    def __init__(self, plan: dict | None = None) -> None:
        self.plan = plan or {"action": "читать", "detail": "новости", "mood": "скука"}
        self.calls: list[tuple[str, str]] = []

    async def structured(self, role: str, messages, schema, params=None):  # noqa: ANN001
        self.calls.append(("structured", role))
        return self.plan

    async def complete(self, role: str, messages, params=None):  # noqa: ANN001
        self.calls.append(("complete", role))
        return "день был обычный"


class ProjectRouter(FakeRouter):
    """Роутер, который умеет и решить, и написать заметку по материалу.

    Заметка должна быть привязана к материалу: иначе её не примет сам
    проект — и это правильно, а не дефект заглушки.
    """

    def __init__(self, note: str, next_step: str = "") -> None:
        super().__init__({"action": "читать", "detail": "новости", "mood": "скука"})
        self.note = note
        self.next_step = next_step

    async def structured(self, role: str, messages, schema, params=None):  # noqa: ANN001
        self.calls.append(("structured", role))
        if "note" in (schema.get("properties") or {}):
            return {"note": self.note, "next_step": self.next_step}
        return self.plan


def make_gateway(conn: sqlite3.Connection) -> ToolGateway:
    policy = load_config(REPO_ROOT).tool_policy
    return ToolGateway(register_all(Registry()), policy, conn)


def _read_something(db: sqlite3.Connection, project_id: int) -> None:
    """Отметка о прочитанном: без неё запись о проекте не засчитывается."""
    projects.record_evidence(db, project_id, "web.read_page", "страница с текстом")


# Материал и заметка для сессии работы над проектом: заметка обязана быть
# привязана к материалу — общее значащее слово здесь есть.
PROJECT_MATERIAL = "Механики игр: выбор Builds и рычаги силы в Elden Ring"
PROJECT_NOTE = "Прочитала «Механики игр»: там разбирают выбор Builds — поняла про рычаги силы."


def _project_with_material(db: sqlite3.Connection, title: str = "разбор его игр") -> int:
    """Проект с материалом: иначе читать ему нечего и сессия не начнётся."""
    created = projects.create_project(db, title, "разобрать выбор Builds в играх")
    project_id = int(created["project"]["id"])
    projects.add_source(db, project_id, "text", PROJECT_MATERIAL)
    return project_id


# --- сон и пробуждение --------------------------------------------------------


def test_message_wakes_her_from_sleep(db, cfg):
    ctrl = SleepController(cfg, db)
    ctrl.state.phase = Phase.ASLEEP.value
    woke = ctrl.on_message()
    assert ctrl.state.phase == Phase.AWAKE.value
    assert woke  # причина пробуждения зафиксирована


def test_long_silence_puts_her_to_sleep(db, cfg):
    """Спит она, когда его нет рядом и он давно не отвечает."""
    ctrl = SleepController(cfg, db)
    ctrl.state.last_user_ts = (datetime.now() - timedelta(hours=9)).timestamp()
    should, reason = ctrl.should_sleep(around=False)
    assert should is True
    assert "тишина" in reason


def test_recent_message_keeps_her_awake(db, cfg):
    ctrl = SleepController(cfg, db)
    ctrl.on_message()
    should, _ = ctrl.should_sleep(around=False)
    assert should is False


def test_she_wakes_when_user_returns_to_pc(db, cfg):
    ctrl = SleepController(cfg, db)
    ctrl.state.phase = Phase.ASLEEP.value
    assert ctrl.on_user_return(3600.0)
    assert ctrl.state.phase == Phase.IDLE.value
    assert ctrl.on_user_return(5.0) == ""  # только что вернулся — не повод


def test_curiosity_is_limited_to_once_a_day(db, cfg):
    ctrl = SleepController(cfg, db)
    ctrl.state.curiosity_on = datetime.now().date().isoformat()
    assert ctrl.may_be_curious() is False
    ctrl.state.curiosity_on = ""
    assert ctrl.may_be_curious() in (True, False)  # зависит от часа, но не падает


def test_sleep_depends_on_his_presence_not_on_the_clock(db, cfg):
    """Ночи в часах нет: решает, рядом ли он.

    Он за компьютером — она не спит, сколько бы тишины ни было. Он отошёл
    надолго — спит.
    """
    ctrl = SleepController(cfg, db)
    now = datetime.now().timestamp()
    ctrl.state.last_user_ts = now - 3600  # час тишины

    # Он рядом: ждать есть кого, спать незачем.
    assert ctrl.should_sleep(now, around=True)[0] is False
    # Он отошёл час назад: отдыхает, но ещё не спит.
    assert ctrl.should_sleep(now, around=False)[0] is False
    # Он отошёл надолго: спит.
    ctrl.state.last_user_ts = now - 9 * 3600
    assert ctrl.should_sleep(now, around=False)[0] is True


def test_presence_reads_the_machine(monkeypatch, cfg):
    """Рядом ли он — берётся из простоя компьютера, а не из часов."""
    from companion.autonomy import presence as presence_mod

    monkeypatch.setattr(
        presence_mod.sensors,
        "snapshot",
        lambda policy: {"idle_seconds": 10.0},
    )
    assert presence_mod.presence(cfg)["around"] is True

    monkeypatch.setattr(
        presence_mod.sensors,
        "snapshot",
        lambda policy: {"idle_seconds": 10_000.0},
    )
    assert presence_mod.presence(cfg)["around"] is False


def test_presence_survives_broken_sensors(monkeypatch, cfg):
    """Сенсоры молчат — считаем, что он рядом: лишняя реплика лучше тишины."""
    from companion.autonomy import presence as presence_mod

    def boom(policy):
        raise RuntimeError("сенсор молчит")

    monkeypatch.setattr(presence_mod.sensors, "snapshot", boom)
    assert presence_mod.presence(cfg)["around"] is True


# --- проекты ------------------------------------------------------------------


def test_she_starts_a_project_herself(db):
    """Проект заводит она: тема — её, и второй раз такую не заводят."""
    first = projects.create_project(db, "разобраться в сне", "прочитать и записать")
    assert first["ok"] is True
    again = projects.create_project(db, "разобраться в сне")
    assert again["ok"] is False
    assert len(projects.list_projects(db, only_active=True)) == 1


def test_loop_seeds_projects_when_configured(db, cfg):
    """Если человек описал проект в конфиге — он заводится."""
    seeded = replace(
        cfg,
        autonomy=replace(
            cfg.autonomy, seed_projects=({"title": "разбор его игр", "goal": "смотреть"},)
        ),
    )
    make_loop(db, seeded)
    assert len(projects.list_projects(db)) == 1


def test_too_many_projects_a_day_is_refused(db):
    """По сотне проектов в день — это уже не замысел, а мусор."""
    for index in range(projects.MAX_PER_DAY):
        assert projects.create_project(db, f"проект {index}")["ok"] is True
    assert projects.create_project(db, "ещё один")["ok"] is False


def test_a_closed_project_stays_but_stops_pulling(db):
    """Закрытый проект не тянет, но остаётся в списке: видно, чем она закончила."""
    created = projects.create_project(db, "свой рассказ", "дописать")
    project_id = int(created["project"]["id"])
    closed = projects.close_project(db, project_id)
    assert closed["ok"] is True
    assert closed["status"] == "done"
    active = projects.list_projects(db, only_active=True)
    assert all(int(item["id"]) != project_id for item in active)
    # Но он не исчез: закрытое видно.
    assert any(int(item["id"]) == project_id for item in projects.list_projects(db))


def test_the_active_projects_are_capped(db):
    """Одновременно живых проектов — не больше десяти."""
    for index in range(projects.MAX_ACTIVE):
        assert projects.create_project(db, f"проект {index}")["ok"] is True
    refused = projects.create_project(db, "одиннадцатый")
    assert refused["ok"] is False
    assert "закончи старые" in refused["reason"]


def test_progress_appends_to_notes(db):
    projects.create_project(db, "свой рассказ")
    project = projects.rotate(db)
    _read_something(db, int(project["id"]))
    updated = projects.add_progress(db, project["id"], "написала абзац")
    assert "написала абзац" in updated["notes"]
    assert updated["last_progress_ts"] is not None


def test_progress_without_reading_is_not_progress(db):
    """Не прочитала — значит, и разбора не было.

    Именно этот механизм держал журнал: она писала «прочитала текст», не
    прочитав ничего, и проверка по грамматике это пропускала.
    """
    projects.create_project(db, "свой рассказ")
    project_id = int(projects.rotate(db)["id"])
    result = projects.add_progress(
        db, project_id, "прочитала текст и записала, как в нём выдаётся чувство"
    )
    assert result["no_evidence"] is True
    row = db.execute(
        "SELECT * FROM projects WHERE id = ?", (project_id,)
    ).fetchone()
    assert row["last_progress_ts"] is None
    assert not (row["notes"] or "")
    # Мысль не потерялась: она стала следующим шагом.
    assert "прочитала текст" in (row["next_step"] or "")


def test_stale_reading_does_not_count(db):
    """Старое прочитанное не обслуживает новую запись: сначала читай, потом пиши."""
    projects.create_project(db, "свой рассказ")
    project_id = int(projects.rotate(db)["id"])
    projects.record_evidence(db, project_id, "web.read_page", "старая страница")
    db.execute(
        "UPDATE kv SET value = ? WHERE key = ?",
        ('{"ts": 1.0, "tool": "web.read_page", "detail": ""}',
         projects.EVIDENCE_KEY.format(project_id)),
    )
    result = projects.add_progress(db, project_id, "разобрала прочитанное")
    assert result["no_evidence"] is True


def test_one_reading_serves_one_note(db):
    """Одно прочитанное — одна запись: иначе журнал снова наполнится отчётами."""
    projects.create_project(db, "свой рассказ")
    project_id = int(projects.rotate(db)["id"])
    _read_something(db, project_id)
    first = projects.add_progress(db, project_id, "разобрала первую страницу")
    assert not first.get("no_evidence")
    second = projects.add_progress(db, project_id, "разобрала вторую страницу")
    assert second["no_evidence"] is True


def test_a_note_about_another_project_is_refused(db):
    """Заметка о чужом проекте в журнал не попадает: проекты путались."""
    created = projects.create_project(db, "Чтение людей")
    other = projects.create_project(db, "Выбор в играх")
    project_id = int(created["project"]["id"])
    _read_something(db, project_id)
    result = projects.add_progress(
        db, project_id, "взяла текст для проекта «Выбор в играх» и записала"
    )
    assert result["wrong_project"] is True
    row = db.execute(
        "SELECT * FROM projects WHERE id = ?", (project_id,)
    ).fetchone()
    assert not (row["notes"] or "")
    assert row["last_progress_ts"] is None
    assert other["ok"] is True


def test_project_sources_are_stored_and_used_once(db):
    """Источники материала: прикрепил — прочитала — взяла другой."""
    projects.create_project(db, "Чтение людей")
    project_id = int(projects.rotate(db)["id"])
    added = projects.add_source(db, project_id, "url", "https://example.org/text")
    assert added["ok"] is True
    assert len(projects.list_sources(db, project_id)) == 1
    first = projects.next_source(db, project_id)
    assert first["value"] == "https://example.org/text"
    projects.mark_source_used(db, project_id, "https://example.org/text")
    assert projects.next_source(db, project_id) is None


def test_source_limit_is_respected(db):
    projects.create_project(db, "Чтение людей")
    project_id = int(projects.rotate(db)["id"])
    for index in range(2):
        result = projects.add_source(
            db, project_id, "query", f"тема {index}", max_sources=2
        )
        assert result["ok"] is True
    refused = projects.add_source(db, project_id, "query", "тема 2", max_sources=2)
    assert refused["ok"] is False


def test_rotate_picks_least_recently_touched(db):
    projects.create_project(db, "первый")
    projects.create_project(db, "второй")
    first = projects.rotate(db)
    _read_something(db, int(first["id"]))
    projects.add_progress(db, first["id"], "поговорила о сне")
    second = projects.rotate(db)
    assert second["id"] != first["id"]


def test_progress_on_missing_project_returns_none(db):
    assert projects.add_progress(db, 999, "несуществующий") is None


def test_project_has_a_next_step_that_is_not_a_report(db):
    """Следующий шаг — план, а не запись о том, что уже сделано."""
    projects.create_project(db, "свой рассказ")
    project = projects.rotate(db)
    _read_something(db, int(project["id"]))
    updated = projects.add_progress(
        db, project["id"], "написала абзац", next_step="придумать финал"
    )
    assert updated["next_step"] == "придумать финал"
    assert "написала абзац" in updated["notes"]
    planned = projects.set_next_step(db, project["id"], "перечитать черновик")
    assert planned["next_step"] == "перечитать черновик"
    assert "перечитать черновик" not in (planned["notes"] or "")


def test_a_plan_is_not_progress(db):
    """«Начну разбирать» — план, а не дело: журнал и долг стоят на месте.

    Именно из-за этого она неделю повторяла «надо начать»: намерение
    записывалось как прогресс и закрывало долг.
    """
    projects.create_project(db, "разбор его игр")
    project_id = int(projects.rotate(db)["id"])
    stand = _age_hours_ago(5)
    db.execute(
        "UPDATE projects SET last_progress_ts = ? WHERE id = ?", (stand, project_id)
    )
    updated = projects.add_progress(
        db, project_id, "начну разбирать механики Elden Ring"
    )
    assert updated["plan_only"] is True
    assert not (updated["notes"] or "")
    assert updated["next_step"] == "начну разбирать механики Elden Ring"
    assert updated["last_progress_ts"] == stand


def test_a_done_note_moves_the_project(db):
    """Отчёт о сделанном — двигает: «записала» это уже не намерение."""
    projects.create_project(db, "разбор его игр")
    project_id = int(projects.rotate(db)["id"])
    _read_something(db, project_id)
    updated = projects.add_progress(
        db, project_id, "записала в базу знаний разбор Elden Ring"
    )
    assert not updated.get("plan_only")
    assert "записала в базу знаний" in (updated["notes"] or "")
    assert updated["last_progress_ts"] is not None


def test_journal_tail_is_readable_and_short(db):
    """Журнал читается последними записями: с них она продолжает, а не с нуля."""
    projects.create_project(db, "своя страница")
    project_id = int(projects.rotate(db)["id"])
    for text in ("поговорила о сне", "записала первый абзац", "свела заметки в план"):
        _read_something(db, project_id)
        projects.add_progress(db, project_id, text)
    # Старые записи писались намерениями: читать их как сделанное нельзя.
    current = db.execute(
        "SELECT notes FROM projects WHERE id = ?", (project_id,)
    ).fetchone()["notes"]
    db.execute(
        "UPDATE projects SET notes = ? WHERE id = ?",
        ("- [20.10 10:00] начну разбирать сны\n" + (current or ""), project_id),
    )
    project = dict(db.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
    tail = projects.journal_tail(project, 2)
    assert len(tail) == 2
    assert tail[-1].endswith("свела заметки в план")
    assert not any(item.startswith("- ") for item in tail)
    assert not any("начну" in item for item in projects.journal_tail(project, 5))
    # Весь журнал целиком по-прежнему доступен.
    assert any("начну" in item for item in projects.journal_tail(project, 5, deeds_only=False))


def test_cooldown_keeps_her_off_the_same_project(db):
    """К одному проекту она не возвращается каждые три минуты."""
    first = int(projects.create_project(db, "первый")["project"]["id"])
    second = int(projects.create_project(db, "второй")["project"]["id"])
    projects.mark_worked(db, first)
    picked = projects.choose_project(db, cooldown_minutes=45)
    assert int(picked["id"]) == second
    projects.mark_worked(db, second)
    assert projects.choose_project(db, cooldown_minutes=45) is None
    # Кулдаун истёк — проект снова в работе.
    projects.mark_worked(db, first, when=0.0)
    projects.mark_worked(db, second, when=0.0)
    assert projects.choose_project(db, cooldown_minutes=45) is not None


def test_a_substantial_result_lands_in_knowledge(db):
    """Сделанное по проекту — в базу знаний, а не только в журнал проекта."""
    projects.create_project(db, "разбор его игр")
    project = dict(projects.rotate(db))
    note = (
        "записала в базу знаний разбор Elden Ring: как читаются ставки в бою "
        "и почему билд важнее урона"
    )
    saved = projects.remember_in_knowledge(db, project, note, min_chars=40)
    assert saved is not None and saved["ok"] is True
    row = db.execute("SELECT * FROM knowledge ORDER BY id DESC LIMIT 1").fetchone()
    assert "Elden Ring" in row["text"]
    assert row["source"] == "свой проект"
    category = db.execute(
        "SELECT name FROM knowledge_categories WHERE id = ?", (row["category_id"],)
    ).fetchone()
    assert category["name"] == "разбор его игр"


def test_a_short_marker_does_not_pollute_knowledge(db):
    """«Вернулась к…» — отметка о присутствии, а не знание."""
    projects.create_project(db, "разбор его игр")
    project = dict(projects.rotate(db))
    assert projects.remember_in_knowledge(db, project, "вернулась к проекту", min_chars=40) is None
    assert db.execute("SELECT COUNT(*) AS c FROM knowledge").fetchone()["c"] == 0


async def test_the_tool_turns_an_intention_into_a_plan(db):
    """Инструмент не двигает проект намерением: оно стало следующим шагом."""
    projects.create_project(db, "разбор его игр")
    project_id = int(projects.rotate(db)["id"])
    tool = register_all(Registry()).get("projects.progress")
    result = await tool.handler(
        conn=db, project_id=project_id, note="начну разбирать механики Elden Ring"
    )
    assert result["ok"] is False
    assert result["plan_only"] is True
    row = db.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
    assert row["last_progress_ts"] is None
    assert "начну разбирать" in (row["next_step"] or "")
    assert not (row["notes"] or "")




def test_weighted_choice_only_returns_known_activity(db):
    from companion.autonomy.activities import SELF_ACTIVITY

    assert weighted_choice() in SELF_ACTIVITY


def test_weighted_choice_respects_exclusion():
    from companion.autonomy.activities import SELF_ACTIVITY

    picked = {weighted_choice(exclude=list(SELF_ACTIVITY[1:])) for _ in range(20)}
    assert picked == {SELF_ACTIVITY[0]}


def test_policy_and_code_agree_on_activities(db, cfg):
    """Расхождение политики и кода — ошибка, а не повод расширить права."""
    loop = make_loop(db, cfg)
    policy = set((cfg.tool_policy.get("autonomy") or {}).get("allowed_self_activity") or [])
    assert policy == set(SELF_ACTIVITY)
    assert loop.allowed == policy


def test_browser_act_is_reachable_from_the_decision(db, cfg):
    """Действие «прокрутить» ведёт в её окно, и что именно делать — задано."""
    from companion.autonomy.loop import ACTION_TO_TOOL, DECISION_SCHEMA

    assert ACTION_TO_TOOL["прокрутить"] == "browser.act"
    description = str((DECISION_SCHEMA["properties"]["action"] or {}).get("description") or "")
    assert "прокрутить" in description
    loop = make_loop(db, cfg)
    args = loop._args_for("browser.act", "хочу прочитать дальше")  # noqa: SLF001
    assert args["action"] == "scroll"
    assert args["dy"] > 0


def test_browser_controls_is_available_without_permission():
    """Список полей и кнопок — обычное чтение, разрешения не нужно."""
    assert "browser.controls" in SELF_ACTIVITY


def test_browser_controls_is_reachable_from_the_decision(db, cfg):
    """Действие «поля» доведено до инструмента: что смотреть — задано."""
    from companion.autonomy.loop import ACTION_TO_TOOL, DECISION_SCHEMA

    assert ACTION_TO_TOOL["поля"] == "browser.controls"
    description = str((DECISION_SCHEMA["properties"]["action"] or {}).get("description") or "")
    assert "поля" in description
    loop = make_loop(db, cfg)
    args = loop._args_for("browser.controls", "хочу посмотреть, что на странице")  # noqa: SLF001
    assert args["limit"] > 0


def test_policy_can_narrow_but_not_widen(db, cfg):
    from dataclasses import replace

    narrow = replace(
        cfg,
        tool_policy={
            **cfg.tool_policy,
            "autonomy": {"allowed_self_activity": ["web.read_news", "shell.exec"]},
        },
    )
    loop = make_loop(db, narrow)
    assert loop.allowed == {"web.read_news"}  # shell.exec не в коде — в разрешение не попадает


def test_the_forbidden_list_in_the_policy_is_obeyed(db, cfg):
    """Запрет в политике — запрет, а не украшение.

    Раньше forbidden_self_activity не читался никем: список в политике
    выглядел как запрет, а на деле ничего не запрещал.
    """
    from dataclasses import replace

    narrow = replace(
        cfg,
        tool_policy={
            **cfg.tool_policy,
            "autonomy": {
                "allowed_self_activity": list(SELF_ACTIVITY),
                "forbidden_self_activity": ["web.read_news"],
            },
        },
    )
    loop = make_loop(db, narrow)
    assert "web.read_news" not in loop.allowed
    assert "web.read_twitter" in loop.allowed


def test_an_empty_allowance_means_nothing_is_allowed(db, cfg):
    """Политика, запрещающая всё, запрещает всё.

    Раньше пустое пересечение возвращало список кода — и запрет отменялся
    сам собой.
    """
    from dataclasses import replace

    narrow = replace(
        cfg,
        tool_policy={
            **cfg.tool_policy,
            "autonomy": {"allowed_self_activity": []},
        },
    )
    loop = make_loop(db, narrow)
    assert loop.allowed == set()


# --- тик автономии --------------------------------------------------------------


def make_loop(db, cfg, router=None):  # noqa: ANN001
    gateway = make_gateway(db)
    ctrl = SleepController(cfg, db)
    return AutonomyLoop(cfg, db, router or FakeRouter(), gateway, ctrl)


async def test_tick_during_conversation_does_nothing(db, cfg):
    loop = make_loop(db, cfg)
    loop.lifecycle.on_message()
    loop.lifecycle.state.phase = Phase.AWAKE.value
    result = await loop.tick()
    assert result["acted"] is False
    assert result["reason"] == "идёт разговор"


async def test_tick_performs_real_activity(db, cfg):
    router = FakeRouter()
    loop = make_loop(db, cfg, router)
    _touch_all_projects(db)
    result = await loop.tick(force=True)
    assert result["acted"] is True
    assert result["tool"] == "web.read_news"
    rows = db.execute("SELECT * FROM activities WHERE kind='self'").fetchall()
    assert len(rows) == 1  # занятие попало в журнал, а не только в ответ


async def test_she_rests_when_he_is_away(db, cfg, monkeypatch):
    """Его нет рядом — она не шумит, а отдыхает."""
    monkeypatch.setattr(
        "companion.autonomy.loop.presence",
        lambda config, **kwargs: {"around": False, "idle_seconds": 10_000.0},
    )
    loop = make_loop(db, cfg)
    result = await loop.tick()
    assert result["acted"] is False
    assert "отошёл" in result["reason"]


async def test_she_thinks_when_he_is_away_and_the_diary_is_stale(db, cfg, monkeypatch):
    """Когда его нет рядом, она рефлексирует — но только если есть что записать."""
    monkeypatch.setattr(
        "companion.autonomy.loop.presence",
        lambda config, **kwargs: {"around": False, "idle_seconds": 10_000.0},
    )
    monkeypatch.setattr("companion.autonomy.loop.notes_age_hours", lambda: 99.0)
    loop = make_loop(db, cfg, FakeRouter({"action": "думать", "detail": "о своём", "mood": "скука"}))
    # Проект свежий: долг должен быть за дневником, а не за проектом.
    _touch_all_projects(db)
    result = await loop.tick()
    assert result["acted"] is True
    assert result["tool"] == "self.reflect"


async def test_hourly_budget_counts_recent_activities(db, cfg):
    loop = make_loop(db, cfg)
    assert loop.budget_left() == cfg.autonomy.hourly_call_budget
    db.execute(
        "INSERT INTO activities(ts, kind, target) VALUES (datetime('now'), 'self', 'web.read_news')"
    )
    assert loop.budget_left() == cfg.autonomy.hourly_call_budget - 1


async def test_budget_blocks_autonomy(db, cfg):
    from dataclasses import replace

    tiny = replace(cfg, autonomy=replace(cfg.autonomy, hourly_call_budget=1))
    loop = make_loop(db, tiny)
    db.execute(
        "INSERT INTO activities(ts, kind, target) VALUES (datetime('now'), 'self', 'web.read_news')"
    )
    assert loop.budget_left() == 0
    result = await loop.tick()
    assert result["acted"] is False
    assert result["reason"] == "бюджет часа исчерпан"


async def test_she_can_decide_to_do_nothing(db, cfg):
    router = FakeRouter({"action": "ничего", "detail": "лень", "mood": "скука"})
    loop = make_loop(db, cfg, router)
    result = await loop.tick(force=True)
    assert result["acted"] is False
    assert result["reason"] == "решила ничего не делать"


async def test_model_failure_falls_back_to_random_activity(db, cfg):
    class BrokenRouter(FakeRouter):
        async def structured(self, role, messages, schema, params=None):  # noqa: ANN001
            raise TimeoutError("модель молчит")

    loop = make_loop(db, cfg, BrokenRouter())
    result = await loop.tick(force=True)
    assert "plan" in result
    assert result["plan"]["action"] in {"играть", "читать", "искать", "следить", "работать", "думать"}


# --- инициатива: в какой канал она пишет первой --------------------------------


class FakeInitiator:
    """Инициатива-заглушка: важно, в какой канал ушла реплика."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    async def write(
        self, channel: str = "web", chat_id: str = "local", *, around: bool = True
    ) -> dict:
        self.calls.append((channel, chat_id))
        return {"wrote": True, "text": "я тут"}


async def test_initiative_defaults_to_web(db, cfg):
    loop = make_loop(db, cfg)
    initiator = FakeInitiator()
    loop.initiator = initiator
    await loop._maybe_write_first()
    assert initiator.calls == [("web", "local")]


async def test_initiative_goes_where_he_was(db, cfg):
    """Если он только что был в Discord, она пишет первой туда же."""
    loop = make_loop(db, cfg)
    initiator = FakeInitiator()
    loop.initiator = initiator
    loop.initiative_target = lambda: ("discord", "discord:42")
    await loop._maybe_write_first()
    assert initiator.calls == [("discord", "discord:42")]


async def test_initiative_in_discord_is_actually_delivered(db, cfg):
    """«Написала первой» значит, что реплику увидели, а не что она записалась в память."""
    loop = make_loop(db, cfg)
    loop.initiator = FakeInitiator()
    loop.initiative_target = lambda: ("discord", "discord:42")
    delivered: list[tuple[str, str]] = []

    async def deliver(chat_id: str, text: str) -> bool:
        delivered.append((chat_id, text))
        return True

    loop.deliver = deliver
    await loop._maybe_write_first()
    assert delivered == [("discord:42", "я тут")]


async def test_broken_channel_target_does_not_break_the_tick(db, cfg):
    def broken() -> tuple[str, str]:
        raise RuntimeError("канал упал")

    loop = make_loop(db, cfg)
    initiator = FakeInitiator()
    loop.initiator = initiator
    loop.initiative_target = broken
    await loop._maybe_write_first()
    assert initiator.calls == [("web", "local")]


# --- долги: что тянет её, пока она свободна ------------------------------------


def _age_hours_ago(hours: float) -> str:
    """Отметка времени в базе — там UTC."""
    return (datetime.now(UTC) - timedelta(hours=hours)).strftime("%Y-%m-%d %H:%M:%S")


def _touch_all_projects(db) -> None:
    """Все проекты свежие — чтобы долгом был ровно один."""
    db.execute("UPDATE projects SET last_progress_ts = datetime('now')")


def test_duty_picks_the_project_that_stood(db, cfg, monkeypatch):
    monkeypatch.setattr("companion.autonomy.loop.notes_age_hours", lambda: 0.1)
    projects.create_project(db, "разбор его игр")
    projects.create_project(db, "своя страница")
    loop = make_loop(db, cfg)
    _touch_all_projects(db)
    db.execute("UPDATE projects SET last_progress_ts = ? WHERE id = 1", (_age_hours_ago(5),))
    duty = loop.duty()
    assert duty is not None
    assert duty["tool"] == "projects.progress"
    assert duty["project_id"] == 1
    assert "стоит" in duty["why"]


def test_no_duty_when_nothing_stalled(db, cfg, monkeypatch):
    monkeypatch.setattr("companion.autonomy.loop.notes_age_hours", lambda: 0.1)
    projects.create_project(db, "разбор его игр")
    loop = make_loop(db, cfg)
    _touch_all_projects(db)
    assert loop.duty() is None


def test_diary_duty_when_notes_are_stale(db, cfg, monkeypatch):
    monkeypatch.setattr("companion.autonomy.loop.notes_age_hours", lambda: 9.0)
    loop = make_loop(db, cfg)
    _touch_all_projects(db)
    duty = loop.duty()
    assert duty is not None
    assert duty["tool"] == "self.reflect"
    assert "дневник" in duty["why"]


async def test_duty_overrides_reading_news(db, cfg, monkeypatch):
    """Пока есть долг, «почитать новости» его не отменяет."""
    monkeypatch.setattr("companion.autonomy.loop.notes_age_hours", lambda: 0.1)
    router = ProjectRouter(PROJECT_NOTE, "собрать примеры сборок")
    project_id = _project_with_material(db)
    loop = make_loop(db, cfg, router)
    _touch_all_projects(db)
    db.execute(
        "UPDATE projects SET last_progress_ts = ? WHERE id = ?",
        (_age_hours_ago(5), project_id),
    )
    result = await loop.tick(force=True)
    assert result["tool"] == "projects.progress"
    row = db.execute(
        "SELECT * FROM activities WHERE kind='self' ORDER BY id DESC LIMIT 1"
    ).fetchone()
    assert row["target"] == "projects.progress"


async def test_duty_works_on_the_project_it_names(db, cfg, monkeypatch):
    """Заметка и шаг должны быть про один и тот же проект."""
    monkeypatch.setattr("companion.autonomy.loop.notes_age_hours", lambda: 0.1)
    router = ProjectRouter(PROJECT_NOTE, "собрать примеры сборок")
    project_id = _project_with_material(db)
    loop = make_loop(db, cfg, router)
    _touch_all_projects(db)
    db.execute(
        "UPDATE projects SET last_progress_ts = ? WHERE id = ?",
        (_age_hours_ago(5), project_id),
    )
    await loop.tick(force=True)
    row = db.execute(
        "SELECT * FROM projects WHERE id = ?", (project_id,)
    ).fetchone()
    # В журнале — заметка о материале, а не отчёт «вернулась к проекту».
    assert "Механики игр" in (row["notes"] or "")
    assert row["last_progress_ts"] is not None


async def test_diary_thought_is_about_real_deeds(db, cfg, tmp_path, monkeypatch):
    """Мысль в дневнике — про то, что правда было, а не про выдуманный вечер."""
    from dataclasses import replace

    real = load_config(REPO_ROOT)
    fake = replace(real, paths=replace(real.paths, data_dir=tmp_path))
    monkeypatch.setattr("companion.config.load_config", lambda *a, **k: fake)

    class CapturingRouter:
        def __init__(self) -> None:
            self.messages: list[dict] = []

        async def complete(self, role, messages, params=None):  # noqa: ANN001
            self.messages = messages
            return "думаю о своём проекте и о том, что читала"

    db.execute(
        "INSERT INTO activities(ts, kind, target, result) "
        "VALUES (datetime('now'), 'self', 'web.read_news', 'читала новости; она')"
    )
    store.save_message(db, channel="web", chat_id="local", role="her", text="я жду ответа")
    router = CapturingRouter()
    tool = register_all(Registry()).get("self.reflect")
    result = await tool.handler(conn=db, ctx={"router": router})
    assert result["ok"] is True
    prompt = router.messages[1]["content"]
    assert "читала новости" in prompt  # журнал её настоящих дел
    assert "не выдумывай" in router.messages[0]["content"].lower()
    notes = list((tmp_path / "notes").glob("*.md"))
    assert notes and "мысль:" in notes[0].read_text(encoding="utf-8")


async def test_reflect_prompt_is_about_her(db, cfg, tmp_path, monkeypatch):
    """Дневник — про неё: её дела, её проекты и её заметки.

    Раньше в запись шла переписка, и каждая мысль выходила «про него».
    """
    from dataclasses import replace

    real = load_config(REPO_ROOT)
    fake = replace(real, paths=replace(real.paths, data_dir=tmp_path))
    monkeypatch.setattr("companion.config.load_config", lambda *a, **k: fake)

    class CapturingRouter:
        def __init__(self) -> None:
            self.messages: list[dict] = []

        async def complete(self, role, messages, params=None):  # noqa: ANN001
            self.messages = messages
            return "думаю о своём проекте: он стоит, а я всё не начну"

    store.save_message(db, channel="web", chat_id="local", role="user", text="Привет. Кто ты?")
    projects.create_project(db, "разбор его игр", "смотреть и записывать")
    router = CapturingRouter()
    tool = register_all(Registry()).get("self.reflect")
    result = await tool.handler(conn=db, ctx={"router": router})
    assert result["ok"] is True
    prompt = router.messages[1]["content"]
    assert "разбор его игр" in prompt
    assert "твои проекты" in prompt.lower()
    assert "о себе" in prompt.lower()
    # Его слова в дневник больше не идут: мысль должна быть о ней.
    assert "Привет. Кто ты?" not in prompt


async def test_the_diary_refuses_an_unsupported_period(db, cfg, tmp_path, monkeypatch):
    """Дневник проходит ту же проверку срока, что и мысль.

    Раньше запись шла мимо проверки, и в дневнике оставалось «третью неделю»
    про проект, который заведён сегодня утром.
    """
    from dataclasses import replace

    real = load_config(REPO_ROOT)
    fake = replace(real, paths=replace(real.paths, data_dir=tmp_path))
    monkeypatch.setattr("companion.config.load_config", lambda *a, **k: fake)

    class StubbornRouter:
        """Модель, которая упорно повторяет неподтверждённый срок."""

        async def complete(self, role, messages, params=None):  # noqa: ANN001
            return (
                "Проект «Выбор в играх» у меня стоит третью неделю, и я всё "
                "не начинаю его разбирать как следует."
            )

    projects.create_project(db, "Выбор в играх", "разбирать решения")
    tool = register_all(Registry()).get("self.reflect")
    result = await tool.handler(conn=db, ctx={"router": StubbornRouter()})
    assert result["ok"] is False
    assert "срок" in result["reason"]
    notes = list((tmp_path / "notes").glob("*.md"))
    assert not notes or "третью неделю" not in notes[0].read_text(encoding="utf-8")


def test_memory_fragments_say_whose_words_are_whose(db):
    """В памяти тоже: чьи слова — видно по подписи."""
    from companion.memory.retrieve import retrieve

    store.save_message(db, channel="web", chat_id="local", role="user", text="я люблю тишину")
    store.save_message(db, channel="web", chat_id="local", role="her", text="я слышу твою тишину")
    texts = [fragment.text for fragment in retrieve(db, "тишину", limit=5)]
    assert "он: я люблю тишину" in texts
    assert any(text.startswith("она: ") for text in texts)


# --- честность «чем занялась» ---------------------------------------------------


def test_journal_lines_read_like_her_day():
    """Журнал читает и она, и панель: «source: tass» там лишнее."""
    from companion.autonomy.activities import describe_activity, summarize_result

    text = summarize_result({"source": "tass", "items": ["Роспотребнадзор призвал", "Алгоритм"]})
    assert text.startswith("источник: tass")
    assert "source" not in text
    assert describe_activity("web.read_news", text).startswith("читала новости")

    note = summarize_result({"ok": True, "project": "разбор игр", "note": "сделала шаг"})
    assert "разбор игр" in note
    assert "note" not in note


async def test_last_action_is_a_real_activity(db, cfg):
    """«Чем занялась» — это факт из журнала, а не план модели."""
    loop = make_loop(db, cfg, FakeRouter())
    _touch_all_projects(db)
    await loop.tick(force=True)
    assert loop.last_action["target"] == "web.read_news"
    assert loop.last_action["action"] == "читала новости"
    assert "читала" in loop.last_action["detail"]


async def test_plan_is_not_reported_as_done(db, cfg):
    """Модель может захотеть чаю. Чая нет — значит, и в панели его быть не должно."""
    router = FakeRouter({"action": "выпить чай", "detail": "чай", "mood": "спокойно"})
    loop = make_loop(db, cfg, router)
    _touch_all_projects(db)
    result = await loop.tick(force=True)

    assert result["acted"] is False
    assert loop.last_action == {}, "не делала — значит, и записано быть нечего"
    assert "чай" in loop.last_plan["action"]


async def test_plan_does_not_erase_the_real_action(db, cfg):
    loop = make_loop(db, cfg, FakeRouter())
    _touch_all_projects(db)
    await loop.tick(force=True)
    done = loop.last_action["target"]

    idle = make_loop(db, cfg, FakeRouter({"action": "чай", "detail": "чай", "mood": "скука"}))
    await idle.tick(force=True)
    assert idle.last_action["target"] == done


async def test_last_action_is_known_after_restart(db, cfg):
    """После перезапуска панель всё равно знает, чем она занималась."""
    loop = make_loop(db, cfg, FakeRouter())
    _touch_all_projects(db)
    await loop.tick(force=True)
    fresh = make_loop(db, cfg, FakeRouter())
    assert fresh.last_action["target"] == "web.read_news"

# --- сон как суточная сводка ----------------------------------------------------


async def test_dream_summarizes_day_once(db, cfg):
    store.save_message(db, channel="web", chat_id="local", role="user", text="привет, как дела")
    dreamer = Dreamer(cfg, db, FakeRouter())
    first = await dreamer.run_once()
    assert first["ok"] is True and first.get("skipped") is not True
    second = await dreamer.run_once()
    assert second["skipped"] is True
    assert len(dreamer.episodes()) == 1


async def test_dream_declines_importance_but_keeps_pinned(db, cfg):
    store.add_fact(db, "его зовут Саша", subject="user", pinned=True, importance=1.0)
    store.add_fact(db, "он любит тишину", subject="user", importance=0.7)
    Dreamer(cfg, db, FakeRouter())._decay_importance()
    rows = {row["text"]: row for row in db.execute("SELECT * FROM facts").fetchall()}
    assert rows["его зовут Саша"]["importance"] == 1.0
    assert rows["он любит тишину"]["importance"] < 0.7


async def test_dream_skips_day_without_events(db, cfg):
    """Пустому дню не нужна сводка: она ушла бы в промпт как «его история»."""
    dreamer = Dreamer(cfg, db, FakeRouter())
    result = await dreamer.run_once()
    assert result["ok"] is True
    assert result.get("skipped") is True
    assert dreamer.episodes() == []


async def test_dream_with_a_foreign_database_keeps_files_and_backups(
    db, cfg, tmp_path, monkeypatch
):
    """Сон с чужой базой не убирает файлы и не копирует настоящую базу.

    Так тесты однажды унесли весь архив вложений: сон сверил диск с временной
    базой, где нет ни одной картинки, и счёл все файлы сиротами. Настоящая база
    об этом не узнавала: строки остались, а файлов не стало.
    """
    from companion.memory import images

    folder = tmp_path / "attachments"
    folder.mkdir()
    monkeypatch.setattr(images, "ATTACHMENT_DIR", str(folder))
    photo = folder / "photo.png"
    photo.write_bytes(b"\x89PNG\r\n\x1a\n")
    import os
    import time

    old = time.time() - 7200
    os.utime(photo, (old, old))

    store.save_message(db, channel="web", chat_id="local", role="user", text="привет")
    backups = cfg.root / "data" / "backups"
    before = len(list(backups.glob("companion-*.db"))) if backups.is_dir() else 0

    await Dreamer(cfg, db, FakeRouter()).run_once()

    assert photo.exists(), "сон с чужой базой не должен уносить файлы"
    after = len(list(backups.glob("companion-*.db"))) if backups.is_dir() else 0
    assert after == before, "сон с чужой базой не должен копировать настоящую базу"
