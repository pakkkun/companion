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
from companion.emotions.core import EmotionState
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


def _context(dialogue: Dialogue):  # собираем контекст как в панели - собираем контекст как в панели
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


def test_the_pause_before_the_turn_is_measured_before_saving(dialogue):
    """Пауза считается до записи его новой реплики.

    Иначе последняя метка — его же слово, и после трёх часов тишины выходит
    «он только что писал»: и в промпте, и в поводе эмоции.
    """
    save_message(dialogue.conn, channel="web", chat_id="local", role="user", text="привет")
    dialogue.conn.execute(
        "UPDATE messages SET ts = ?", (db_ts(datetime.now(UTC) - timedelta(hours=3)),)
    )
    dialogue.conn.commit()

    assert dialogue._silence_before_turn() >= 3 * 3600 - 60

    # Новая реплика записана — пауза кончилась.
    save_message(dialogue.conn, channel="web", chat_id="local", role="user", text="я снова тут")
    assert dialogue._silence_before_turn() < 60


def test_a_long_pause_counts_as_a_return(dialogue):
    """Долгая пауза — событие её жизни, а не рядовая реплика."""
    assert dialogue._came_back(3 * 3600, EmotionState())
    assert not dialogue._came_back(60, EmotionState())


def test_a_stale_silence_reason_is_cancelled_by_his_words(dialogue):
    """Даже короткая реплика отменяет прошлый повод про молчание."""
    stale = EmotionState(
        label="тревога", intensity=0.4, reason="он давно не пишет: молчит 3 ч"
    )
    assert dialogue._came_back(60, stale)


def test_the_context_sees_the_pause_before_his_reply(dialogue):
    """В промпт идёт настоящая пауза, а не ноль после сохранения реплики."""
    state = dialogue.emotions.load(dialogue.conn)
    bundle = dialogue.build_context(
        "web", "local", state, "", absence_seconds=3 * 3600
    )
    assert bundle.absence == "3 часа"
    assert "Он не появлялся: 3 часа" in bundle.as_text()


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


def test_her_projects_are_in_the_conversation(dialogue):
    """На вопрос «как проекты?» у неё есть журнал и план, а не пустота.

    Раньше проектов в контексте чата не было вовсе: она опиралась только на
    дневник и каждый раз начинала с чистого листа.
    """
    from companion.autonomy import projects

    created = projects.create_project(
        dialogue.conn, "разбор его игр", "записать в базу знаний, что поняла"
    )
    project_id = int(created["project"]["id"])
    # Запись о проекте засчитывается только после прочитанного: иначе журнал
    # наполнялся отчётами о чтении, которого не было.
    projects.record_evidence(dialogue.conn, project_id, "web.read_page", "страница")
    projects.add_progress(
        dialogue.conn,
        project_id,
        "записала разбор Elden Ring в базу знаний",
        next_step="разобрать билды",
    )
    bundle = _context(dialogue)
    text = bundle.as_text()
    assert "Твои проекты" in text
    assert "разбор его игр" in text
    assert "записала разбор Elden Ring" in text
    assert "следующий шаг: разобрать билды" in text
    assert "разбор его игр" in bundle.to_dict()["projects"]
