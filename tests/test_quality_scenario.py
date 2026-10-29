"""Интеграционный «день»: повторный прогон не ломает личность.

Сценарий идёт через настоящее ядро диалога: оценка эмоции, состояние,
память, мысли, журнал. Модель в тесте фейковая и детерминированная, поэтому
сравнивать два прогона можно: если отпечатки разошлись, значит в ядре есть
зависимость от случайности, и это уже поломка характера.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from companion.config import load_config
from companion.db.db import connect, init_db
from companion.quality.scenario import (
    DAY,
    run_day,
    scenario_config,
)

REPO_ROOT = load_config().root


@pytest.fixture()
def db(tmp_path: Path):
    conn = connect(tmp_path / "day.db")
    init_db(conn)
    yield conn
    conn.close()


@pytest.fixture()
def cfg():
    return scenario_config(load_config(REPO_ROOT))


def _run(cfg, db):
    import asyncio

    return asyncio.run(run_day(cfg, db))


# --- прогон ------------------------------------------------------------------


def test_day_has_fifty_turns():
    assert len(DAY) == 50


def test_day_runs_through_the_core(cfg, db):
    """Каждый ход доходит до реплики: ядро не теряет сообщения."""
    snapshot = _run(cfg, db)
    assert len(snapshot.turns) == len(DAY)
    assert [turn.reply for turn in snapshot.turns].count("") == 0
    assert not [turn for turn in snapshot.turns if turn.failed]


def test_two_runs_give_the_same_state(cfg, tmp_path: Path):
    """Критерий фазы: повторные прогоны не ломают личность."""
    first = _run(cfg, _fresh(tmp_path / "one.db"))
    second = _run(cfg, _fresh(tmp_path / "two.db"))
    assert first.fingerprint() == second.fingerprint()
    assert first.emotion == second.emotion
    assert first.facts == second.facts
    assert [turn.reply for turn in first.turns] == [turn.reply for turn in second.turns]


def _fresh(path: Path) -> sqlite3.Connection:
    conn = connect(path)
    init_db(conn)
    return conn


def test_state_changes_over_the_day(cfg, db):
    """День не оставляет её в том же состоянии, в каком был утром."""
    snapshot = _run(cfg, db)
    assert snapshot.messages >= len(DAY)
    assert snapshot.emotion.get("label")
    # Мысли и журнал — тоже следы дня: без них снимок ничего не говорит.
    assert snapshot.thoughts or snapshot.activities or snapshot.facts


def test_replies_stay_inside_the_rules(cfg, db):
    """Реплики остаются её голосом: без разметки, не пустые, не простыни."""
    snapshot = _run(cfg, db)
    for turn in snapshot.turns:
        reply = turn.reply
        assert reply.strip(), "пустая реплика"
        assert "```" not in reply
        assert not reply.lstrip().startswith("#")
        assert "*" not in reply, "описание действия вместо живой речи"


def test_repeated_ending_is_cut():
    """Концовка, которую она повторяет много раз подряд, срезается."""
    from companion.emotions.expression import anti_repeat

    reply = "ну ладно, я всё это поняла"
    recent = ["я поняла"] * 8
    assert anti_repeat(reply, recent) != reply
    assert anti_repeat(reply, recent).endswith("поняла") is False
