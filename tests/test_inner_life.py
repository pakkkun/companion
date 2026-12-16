"""Её внутренняя жизнь: мысли идут и без него, а сон оставляет монолог."""

from __future__ import annotations

from pathlib import Path

import pytest

from companion.config import load_config
from companion.db.db import connect, init_db

REPO_ROOT = load_config().root


@pytest.fixture()
def db(tmp_path: Path):
    conn = connect(tmp_path / "n.db")
    init_db(conn)
    yield conn
    conn.close()


class _Router:
    """Модель, которая отвечает предсказуемо."""

    def __init__(self) -> None:
        self.calls: list[list[dict]] = []

    async def structured(self, role: str, messages, schema=None, params=None):
        self.calls.append(messages)
        return {
            "thought": "Думаю о своём проекте, а он опять копается в коде.",
            "verdict": "skip",
            "place": "",
            "topic": "свой проект",
        }

    async def complete(self, role: str, messages, params=None):
        self.calls.append(messages)
        return "День вышел обычный, но я закончила одну запись."


def _loop(db, router):
    from companion.autonomy.loop import AutonomyLoop
    from companion.solo import SoloChat

    loop = AutonomyLoop.__new__(AutonomyLoop)
    loop.conn = db
    loop.config = load_config(REPO_ROOT)
    loop.router = router
    loop.solo = SoloChat(loop.config, db, router)
    loop.last_action = {}
    loop.lifecycle = None
    return loop


async def test_she_thinks_even_when_he_is_away(db):
    """Её мысли не зависят от того, сидит ли он за компьютером."""
    router = _Router()
    loop = _loop(db, router)
    result = await loop._maybe_think(around=False)
    assert result["ok"] is True
    assert "своём проекте" in result["thought"]
    assert result["topic"] == "свой проект"


async def test_her_own_definition_becomes_a_hypothesis_immediately(db):
    """Вывод из монолога проверяем, а не ждём случайного следующего хода."""

    class DefinitionRouter(_Router):
        async def structured(self, role: str, messages, schema=None, params=None):
            return {
                "thought": "Кажется, Холст — это место для спокойной пробы.",
                "verdict": "skip",
                "place": "",
                "topic": "свой холст",
                "basis": [],
                "confidence": 0.4,
                "question": "Верно ли я понимаю свой проект?",
            }

    loop = _loop(db, DefinitionRouter())
    result = await loop._maybe_think(around=False)
    assert result["ok"] is True
    assert result["learning"]["hypotheses"]
    from companion.cognition.verification import VerificationLoop

    assert VerificationLoop(db).stats()["pending"] == 1


async def test_unfixed_echo_does_not_reenter_concept_learning(db):
    """Слабая попытка видна, но не становится новым опытом."""

    class EchoRouter(_Router):
        async def structured(self, role: str, messages, schema=None, params=None):
            return {
                "thought": "Я хочу понять, что такое Стокгольм.",
                "verdict": "skip",
                "place": "",
                "topic": "Стокгольм",
                "basis": ["Он переехал в Стокгольм"],
                "confidence": 0.9,
                "question": "Что такое Стокгольм?",
            }

    from companion.cognition.concepts import ConceptLearner

    ConceptLearner(db).observe("Он переехал в Стокгольм", significance=0.9)
    before = len(ConceptLearner(db).concepts)
    loop = _loop(db, EchoRouter())
    result = await loop._maybe_think(around=False)
    assert result["learnable"] is False
    assert result["learning"] == {
        "taught": [],
        "learned": False,
        "hypotheses": [],
        "skipped": "thought_quality",
    }
    assert len(ConceptLearner(db).concepts) == before


async def test_rejected_hypothesis_is_reflected_once_and_replaced(db):
    from companion.cognition.concepts import ConceptLearner
    from companion.cognition.verification import VerificationLoop

    learner = ConceptLearner(db)
    verification = VerificationLoop(db)
    verification.register_statement(subject="Сарказм", statement="Это похвала.")
    verification.note_reply("Верно ли, что сарказм — это похвала?")
    verification.resolve("нет", learner)
    loop = _loop(db, _Router())
    topic, context = loop._think_topic()
    assert loop._active_inner_topic.source == "verification"
    assert "отклонена" in context
    result = await loop._maybe_think(force=True, around=False)
    assert result["ok"] is True
    # Новый вывод о том же предмете занял место старого отклонения: следующий
    # тик не обязан бесконечно возвращаться к одной и той же ошибке.
    assert VerificationLoop(db).rejected_to_reflect() == []


async def test_her_own_inquiry_is_kept_with_the_hypothesis(db):
    class CuriousRouter(_Router):
        async def structured(self, role: str, messages, schema=None, params=None):
            return {
                "thought": "Холст даёт мне спокойное место для новой пробы.",
                "verdict": "skip",
                "place": "",
                "topic": "свой холст",
                "basis": [],
                "confidence": 0.4,
                "question": "Какой пробой я хочу начать?",
            }

    loop = _loop(db, CuriousRouter())
    result = await loop._maybe_think(force=True, around=False)
    hypothesis = result["learning"]["hypotheses"][0]
    assert hypothesis["inquiry"] == "Какой пробой я хочу начать?"
    assert hypothesis["question"] == ""
    assert hypothesis["thought_id"] == result["id"]


def test_the_thought_context_starts_with_her_world(db):
    """Сначала её проекты, его компьютер — в самом конце."""
    from companion.autonomy.projects import create_project

    create_project(db, "разбор его игр", "смотреть и записывать")

    loop = _loop(db, _Router())
    topic, context = loop._think_topic()
    assert topic == ""
    assert context.index("Твои проекты") < context.index("На его компьютере")
    assert "разбор его игр" in context


async def test_sleep_leaves_a_thought_of_its_own(db):
    """Сон — тоже монолог: в одиночном чате остаётся мысль о дне."""
    from companion.memory.dream import Dreamer

    router = _Router()
    dreamer = Dreamer(load_config(REPO_ROOT), db, router)
    assert await dreamer._leave_thought("день был обычный")
    rows = db.execute("SELECT topic, text, source FROM solo_thoughts").fetchall()
    assert rows
    assert rows[0]["source"] == "sleep"
    # Сводка дня уходит в мысль как знание, а не как ответ ему.
    assert "день был обычный" in rows[0]["text"] or "проекте" in rows[0]["text"]
