"""Изучение непонятного: инструмент есть, но включается только её решением.

Внешнего планировщика нет: ни таймера, ни фонового шага, который заставляет
её что-то изучать. Инструмент `concept.study` — это её собственная
возможность, а не обязанность.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from companion.cognition.concepts import ConceptConfig, ConceptLearner
from companion.db.db import connect, init_db
from companion.tools.builtin import register_all
from companion.tools.registry import Registry


@pytest.fixture()
def db(tmp_path: Path):
    conn = connect(tmp_path / "study.db")
    init_db(conn)
    yield conn
    conn.close()


def _tool():
    return register_all(Registry()).get("concept.study")


@pytest.mark.asyncio()
async def test_study_tool_is_registered():
    tool = _tool()
    assert tool is not None
    assert "subject" in tool.schema["properties"]


@pytest.mark.asyncio()
async def test_study_refuses_when_internet_study_is_off(db):
    from companion.config import load_config

    cfg = load_config()
    assert cfg.cognition.concepts_web_enabled is False
    tool = _tool()
    result = await tool.handler(
        subject="Стокгольм",
        ctx={"conn": db, "tabs": None},
    )
    assert result["ok"] is False
    assert "concepts_web_enabled" in result["reason"]


@pytest.mark.asyncio()
async def test_study_needs_a_browser(db, monkeypatch):
    from companion.config import load_config

    cfg = load_config()
    cfg = dataclasses.replace(
        cfg, cognition=dataclasses.replace(cfg.cognition, concepts_web_enabled=True)
    )
    monkeypatch.setattr("companion.config.load_config", lambda: cfg)
    tool = _tool()
    result = await tool.handler(
        subject="Стокгольм",
        ctx={"conn": db, "tabs": None},
    )
    assert result["ok"] is False
    assert "браузер" in result["reason"]


def test_attempted_question_loses_interest(db):
    """Дважды спросила и не получила ответа — вопрос её больше не тянет."""
    learner = ConceptLearner(db, ConceptConfig(question_salience=0.4))
    learner.observe("Он переехал в Стокгольм", significance=0.9)
    before = learner.pull()
    assert before > 0
    learner.mark_asked("стокгольм")
    learner.mark_asked("стокгольм")
    after = learner.pull()
    assert after < before


def test_studying_weakens_the_pull_but_keeps_the_question(db):
    learner = ConceptLearner(db, ConceptConfig(question_salience=0.4))
    learner.observe("Он переехал в Стокгольм", significance=0.9)
    before = learner.pull()
    learner.mark_studied("стокгольм")
    assert learner.pull() < before
    assert learner.open_questions()
