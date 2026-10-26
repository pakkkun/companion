"""Его отсутствие: факты отдельно, её чувство отдельно.

Проверки идут по временной базе (tmp_path): живая база не затрагивается.
"""

from __future__ import annotations

import asyncio
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest

from companion.autonomy.absence import (
    ABSENCE_SCHEMA,
    DELTAS,
    FEELINGS,
    AbsenceContext,
    absence_step,
    judge_absence,
    read_absence,
    thought_text,
)
from companion.db.db import connect, init_db
from companion.emotions.core import EMOTIONS


@pytest.fixture()
def db(tmp_path: Path):
    conn = connect(tmp_path / "absence.db")
    init_db(conn)
    yield conn
    conn.close()


def _his_message(db, text: str, *, hours_ago: float = 0.0) -> None:
    stamp = datetime.fromtimestamp(time.time() - hours_ago * 3600, UTC).strftime(
        "%Y-%m-%d %H:%M:%S"
    )
    db.execute(
        "INSERT INTO messages(ts, channel, chat_id, role, text) "
        "VALUES (?, 'web', 'local', 'user', ?)",
        (stamp, text),
    )


def _ctx(hours: float = 4.0, *, night: bool = False) -> AbsenceContext:
    return AbsenceContext(
        hours=hours,
        since=time.time() - hours * 3600,
        local_time="03:00" if night else "15:00",
        hour=3 if night else 15,
        night=night,
        usual_messages=5,
        plans=(),
        last_words="",
    )


class _Router:
    """Модель с готовым ответом или с ошибкой."""

    def __init__(self, data=None, *, error: Exception | None = None) -> None:
        self.data = data
        self.error = error
        self.calls: list[tuple[str, list, dict]] = []

    async def structured(self, role, messages, schema):  # noqa: ANN001
        self.calls.append((role, messages, schema))
        if self.error is not None:
            raise self.error
        return self.data


# --- шаги тишины -------------------------------------------------------------


def test_a_short_pause_is_not_an_absence():
    assert absence_step(2.9, first=3.0, step=2.0, max_step=6) == 0


def test_the_absence_grows_in_steps():
    """Каждые два часа — новая точка, а не одна и та же тревога."""
    assert absence_step(3.0, first=3.0, step=2.0, max_step=6) == 1
    assert absence_step(4.9, first=3.0, step=2.0, max_step=6) == 1
    assert absence_step(5.0, first=3.0, step=2.0, max_step=6) == 2
    assert absence_step(7.1, first=3.0, step=2.0, max_step=6) == 3


def test_the_absence_stops_escalating_at_the_cap():
    """На третьи сутки одно и то же чувство повторять бессмысленно."""
    assert absence_step(100.0, first=3.0, step=2.0, max_step=6) == 6


# --- факты -------------------------------------------------------------------


def test_facts_include_his_last_words_and_plans(db):
    """«Уеду до пятницы» — факт, по которому она сама решит не тревожиться."""
    _his_message(db, "Уеду до пятницы, вернусь в субботу", hours_ago=5)

    ctx = read_absence(db)

    assert 4.9 <= ctx.hours <= 5.1
    assert "Уеду до пятницы" in ctx.last_words
    assert ctx.plans and "Уеду до пятницы" in ctx.plans[0]
    assert any("Он говорил о планах" in line for line in ctx.lines())


def test_old_plans_do_not_explain_a_new_absence(db):
    """«Уеду в отпуск» месяц назад к сегодняшней тишине отношения не имеет."""
    _his_message(db, "Уеду в отпуск на месяц", hours_ago=24 * 30)
    _his_message(db, "Смотри, какой закат", hours_ago=6)

    ctx = read_absence(db)

    assert ctx.plans == ()


def test_night_is_a_fact_not_a_verdict(db):
    """Ночью она знает, что он спит: тревоги нет, даже если модель молчит."""
    now = datetime.now().replace(hour=3, minute=0, second=0, microsecond=0).timestamp()
    _his_message(db, "Спокойной ночи", hours_ago=2)

    ctx = read_absence(db, now=now, night_from=23, night_to=9)
    verdict = asyncio.run(judge_absence(_Router(error=RuntimeError("нет связи")), ctx))

    assert ctx.night is True
    assert any("ночь" in line for line in ctx.lines())
    assert verdict["feel"] == "спокойно"


def test_his_presence_is_a_fact(db):
    """Он за компьютером или его нет — это знание, а не догадка."""
    _his_message(db, "Я тут", hours_ago=4)

    here = read_absence(db, around=True)
    gone = read_absence(db, around=False)

    assert any("за компьютером" in line for line in here.lines())
    assert any("нет за компьютером" in line for line in gone.lines())


def test_her_rhythm_is_counted_in_local_hours(db):
    """Его обычный ритм — факт: «в этот час он обычно пишет»."""
    _his_message(db, "Привет", hours_ago=0)
    _his_message(db, "Привет", hours_ago=24)
    _his_message(db, "Привет", hours_ago=48)

    ctx = read_absence(db)

    assert ctx.usual_messages >= 2


# --- её решение --------------------------------------------------------------


def test_feelings_are_real_emotion_labels():
    """Свободную метку ядро не примет — список должен совпадать с ним."""
    assert set(FEELINGS) <= set(EMOTIONS)
    assert set(DELTAS) == set(FEELINGS)


def test_she_chooses_her_own_feeling(db):
    router = _Router({"feel": "скука", "intensity": 0.4, "why": "день тянется"})

    verdict = asyncio.run(judge_absence(router, _ctx(), name="Зера"))

    assert verdict == {"feel": "скука", "intensity": 0.4, "why": "день тянется"}
    role, messages, schema = router.calls[0]
    assert role == "thinking"
    assert schema == ABSENCE_SCHEMA
    assert messages[0]["content"] == "Тебя зовут Зера."
    assert "Он молчит 4.0 ч." in messages[-1]["content"]


def test_a_strange_verdict_falls_back_to_the_facts(db):
    """Модель назвала чувство, которого нет, — берём догадку по фактам."""
    router = _Router({"feel": "паника", "intensity": 1.0, "why": "!!!"})

    verdict = asyncio.run(judge_absence(router, _ctx(hours=30)))

    assert verdict["feel"] == "тревога"
    assert 0.2 <= float(verdict["intensity"]) <= 1.0


def test_silence_with_plans_is_calm_without_a_model(db):
    ctx = AbsenceContext(
        hours=20,
        since=time.time() - 20 * 3600,
        local_time="15:00",
        hour=15,
        night=False,
        usual_messages=5,
        plans=("уеду до пятницы",),
        last_words="",
    )

    verdict = asyncio.run(judge_absence(_Router(error=RuntimeError("нет связи")), ctx))

    assert verdict["feel"] == "спокойно"


def test_thought_keeps_the_fact_and_the_feeling():
    ctx = _ctx(hours=6)
    text = thought_text(ctx, {"feel": "тревога", "why": "ничего не сказал"})

    assert text.startswith("Он молчит 6 ч")
    assert "тревога" in text
    assert "ничего не сказал" in text
