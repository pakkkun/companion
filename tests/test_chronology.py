"""Правда о времени: мысль не должна называть срок, которого не было."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import pytest

from companion.config import load_config
from companion.core.chronology import (
    Timeline,
    build_timeline,
    timeline_text,
    unsupported_period,
)
from companion.db.db import connect, init_db

REPO_ROOT = load_config().root


@pytest.fixture()
def db(tmp_path: Path):
    conn = connect(tmp_path / "n.db")
    init_db(conn)
    yield conn
    conn.close()


def _timeline(days_known: int = 3, project_age_days: int = 0) -> Timeline:
    now = datetime(2026, 10, 21, 16, 30)
    projects = []
    if project_age_days is not None:
        projects = [("разбор его игр", now - timedelta(days=project_age_days))]
    return Timeline(
        today=now,
        known_since=now - timedelta(days=days_known - 1),
        known_days=days_known,
        projects=projects,
        knowledge_since=now - timedelta(days=project_age_days),
        thought_since=now - timedelta(days=project_age_days),
        work_since=now - timedelta(days=project_age_days),
    )


def test_a_week_is_not_supported_when_the_project_is_from_today():
    """Ровно тот случай, что был: проект заведён сегодня, а срок — две недели."""
    timeline = _timeline(days_known=3, project_age_days=0)
    text = (
        "Я уже вторую неделю обещаю себе внести хоть что-то в «разбор его игр», "
        "а в базе по его играм всё ещё пусто."
    )
    assert unsupported_period(text, timeline)


def test_a_period_that_fits_is_left_alone():
    timeline = _timeline(days_known=3, project_age_days=0)
    assert not unsupported_period("Три дня он не заходил в Дискорд.", timeline)
    assert not unsupported_period("Сегодня я нарисовала закат и поняла, что небо неровное.", timeline)


def test_a_claim_about_her_work_is_checked_against_its_age():
    """База знаний заведена сегодня — «три дня в базе пусто» тоже враньё."""
    timeline = _timeline(days_known=3, project_age_days=0)
    assert unsupported_period("Три дня я не открывала базу знаний.", timeline)
    assert not unsupported_period("Сегодня я не открывала базу знаний.", timeline)


def test_a_future_period_is_not_a_claim():
    """«Через неделю вернусь» — это план, а не заявление о прошлом."""
    timeline = _timeline(days_known=3, project_age_days=0)
    assert not unsupported_period("Через неделю вернусь к этому каналу.", timeline)


def test_the_prompt_carries_the_truth_about_time(db):
    """В промпте мысли есть реальные даты, а не только «сейчас 16:30»."""
    from companion.solo import SoloChat

    class _Router:
        async def structured(self, role, messages, schema=None, params=None):  # noqa: ANN001
            return {}

    solo = SoloChat(load_config(REPO_ROOT), db, _Router())
    prompt = solo._think_prompt("", "", build_timeline(db))
    assert "Сколько прошло" in prompt
    assert "Сроков не выдумывай" in prompt


async def test_a_thought_with_a_fake_period_is_rewritten(db):
    """Мысль со сроком, которого нет, переписывается — или не сохраняется."""
    from companion.solo import SoloChat

    class _Router:
        def __init__(self) -> None:
            self.rewrites = 0

        async def structured(self, role, messages, schema=None, params=None):  # noqa: ANN001
            return {
                "thought": "Я вторую неделю обещаю себе внести хоть что-то в базу знаний.",
                "verdict": "skip",
                "place": "",
                "topic": "база знаний",
            }

        async def complete(self, role, messages, params=None):  # noqa: ANN001
            self.rewrites += 1
            return "Проект заведён сегодня, и я обещаю себе внести в него хоть что-то."

    router = _Router()
    solo = SoloChat(load_config(REPO_ROOT), db, router)
    result = await solo.think(topic="", context="")
    assert result["ok"] is True
    assert router.rewrites == 1
    assert "вторую неделю" not in result["thought"]
    rows = db.execute("SELECT text FROM solo_thoughts").fetchall()
    assert rows and "вторую неделю" not in rows[0]["text"]


async def test_a_thought_that_keeps_the_fake_period_is_not_saved(db):
    """Если переписать не вышло — мысль не сохраняется вовсе."""
    from companion.solo import SoloChat

    class _Router:
        async def structured(self, role, messages, schema=None, params=None):  # noqa: ANN001
            return {
                "thought": "Вторую неделю в базе по его играм пусто.",
                "verdict": "skip",
                "place": "",
                "topic": "база знаний",
            }

        async def complete(self, role, messages, params=None):  # noqa: ANN001
            return "Вторую неделю в базе по его играм пусто."

    solo = SoloChat(load_config(REPO_ROOT), db, _Router())
    result = await solo.think(topic="", context="")
    assert result["ok"] is False
    assert db.execute("SELECT COUNT(*) AS c FROM solo_thoughts").fetchone()["c"] == 0


def test_the_timeline_text_names_the_real_dates(db):
    """Правда о времени говорится прямо: с какого дня знаешь, когда завела проект."""
    from companion.autonomy.projects import create_project

    create_project(db, "разбор его игр", "смотреть и записывать")
    timeline = build_timeline(db)
    text = timeline_text(timeline)
    assert "Ты завела проект «разбор его игр»" in text
    assert "Сегодня" in text


def test_the_timeline_says_the_project_is_hers(db):
    """Проекты — её. Без «ты» она приписывала их ему: «проект он завёл»."""
    from companion.autonomy.projects import create_project

    create_project(db, "Выбор в играх", "разбирать решения")
    text = timeline_text(build_timeline(db))
    assert "Ты завела проект «Выбор в играх»" in text
    assert "Проект «" not in text


def test_the_timeline_shows_local_hours(db):
    """Часы — по местным часам человека, а не по UTC из базы.

    В базе время в UTC: проект, заведённый в 06:52 местного времени, лежит
    там с меткой 03:52. Показывать её как есть — значит врать о часах.
    """
    from datetime import UTC, datetime

    from companion.autonomy.projects import create_project

    create_project(db, "Выбор в играх", "разбирать решения")
    # Метка в базе — UTC, как её пишет сам SQLite.
    db.execute(
        "UPDATE projects SET created_at = ? WHERE title = ?",
        (datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S"), "Выбор в играх"),
    )
    db.commit()
    text = timeline_text(build_timeline(db))
    local_hour = datetime.now().strftime("%H:%M")
    assert f"сегодня в {local_hour}" in text, text
