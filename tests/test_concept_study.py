"""Фоновое изучение непонятного: выключено по умолчанию, включено — ищет."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from companion.cognition.concepts import ConceptConfig, ConceptLearner
from companion.db.db import connect, init_db


@pytest.fixture()
def db(tmp_path: Path):
    conn = connect(tmp_path / "study.db")
    init_db(conn)
    yield conn
    conn.close()


class _FakeResult:
    def __init__(self, ok: bool, value: dict) -> None:
        self.ok = ok
        self.value = value


class _FakeGateway:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    async def execute(self, name, args, channel=None, ctx=None):
        self.calls.append((name, dict(args)))
        return _FakeResult(True, {"ok": True, "subject": args.get("subject", "")})


def _loop(cfg, conn, gateway):
    from companion.autonomy.loop import AutonomyLoop

    loop = AutonomyLoop.__new__(AutonomyLoop)
    loop.config = cfg
    loop.conn = conn
    loop.gateway = gateway
    loop.router = None
    loop.reader = None
    loop.tabs = None
    loop.discord = None
    return loop


@pytest.mark.asyncio()
async def test_study_is_off_by_default(db):
    from companion.config import load_config

    cfg = load_config()
    assert cfg.cognition.concepts_web_enabled is False
    gateway = _FakeGateway()
    loop = _loop(cfg, db, gateway)
    result = await loop._maybe_study_concepts()
    assert result == {"acted": False}
    assert gateway.calls == []


@pytest.mark.asyncio()
async def test_study_uses_open_questions_when_allowed(db):
    from companion.config import load_config

    cfg = load_config()
    cfg = dataclasses.replace(
        cfg,
        cognition=dataclasses.replace(
            cfg.cognition, concepts_web_enabled=True, concepts_web_max_questions=2
        ),
    )
    learner = ConceptLearner(db, ConceptConfig(question_salience=0.4))
    learner.observe("Он переехал в Стокгольм", significance=0.9)
    assert learner.questions()

    gateway = _FakeGateway()
    loop = _loop(cfg, db, gateway)
    result = await loop._maybe_study_concepts()
    assert result["acted"] is True
    assert gateway.calls
    assert gateway.calls[0][0] == "concept.study"
    assert gateway.calls[0][1]["subject"]
