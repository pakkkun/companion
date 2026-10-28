"""Общий дедлайн хода: сколько весь ход может длиться.

У каждой роли свой таймаут на запрос, но ход — это много запросов подряд:
оценка эмоции, мысль, ответ, разбор картинки, круги инструментов. Сложенные
вместе, они тянули ход на минуты, и человек ждал в пустоту.

Бюджет один на весь ход: он виден всем вложенным вызовам через контекст,
таймаут запроса подрезается до остатка, а по истечении она честно говорит,
что не успела, вместо «модель недоступна».
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import replace

import pytest

from companion.config import load_config
from companion.core.bus import DialogueStream
from companion.db.db import connect, init_db
from companion.dialogue import Dialogue
from companion.llm.budget import (
    TurnBudget,
    TurnBudgetExceeded,
    current_budget,
    use_budget,
)
from companion.llm.client import LLMError, ModelSpec
from companion.llm.router import Router

REPO_ROOT = load_config().root


@pytest.fixture()
def db(tmp_path):
    conn = connect(tmp_path / "d.db")
    init_db(conn)
    yield conn
    conn.close()


@pytest.fixture()
def cfg():
    base = load_config(REPO_ROOT)
    # Мысль — тоже вызов модели: в тестах про дедлайн она только мешает.
    return replace(base, solo=replace(base.solo, think_before_reply=False))


def _spec() -> ModelSpec:
    return ModelSpec(
        "a",
        "id-a",
        "openai_chat",
        "zero_retention",
        "http://127.0.0.1:9/v1",
        {},
        api_key_default="test-key",
    )


# --- сам бюджет ----------------------------------------------------------------


def test_the_budget_counts_down_and_expires():
    budget = TurnBudget.seconds(10.0, label="web:local")
    assert budget.remaining() > 0
    assert budget.expired() is False
    budget.check()

    short = TurnBudget.seconds(0.0)
    assert short.expired() is True
    with pytest.raises(TurnBudgetExceeded):
        short.check()


def test_an_expired_budget_says_it_did_not_fit_in_time():
    budget = TurnBudget.seconds(0.0, label="discord:1")
    with pytest.raises(TurnBudgetExceeded) as err:
        budget.check()
    # В сообщении видно, где не уложилась: иначе непонятно, что случилось.
    assert "discord:1" in str(err.value)


def test_the_timeout_is_cut_to_what_is_left():
    budget = TurnBudget.seconds(2.0)
    assert budget.clamp(25.0) <= 2.0
    assert budget.clamp(0.5) == 0.5

    expired = TurnBudget.seconds(0.0)
    assert expired.clamp(10.0) == 0.0


def test_the_budget_is_visible_to_nested_calls():
    """Вложенный вызов должен видеть тот же дедлайн, а не свой."""
    budget = TurnBudget.seconds(30.0, label="ход")
    with use_budget(budget):
        assert current_budget() is budget
    # Вне хода бюджета нет: фоновые дела не должны им делиться.
    assert current_budget() is None


# --- роутер --------------------------------------------------------------------


@pytest.mark.asyncio()
async def test_an_expired_budget_stops_the_call_before_the_model(cfg, monkeypatch):
    """Истёкший дедлайн не даёт даже начать запрос: человек уже ушёл."""
    called: list[str] = []

    class _Client:
        async def complete(self, messages, params=None):  # noqa: ANN001
            called.append("complete")
            return "ответ"

    router = Router(cfg)
    monkeypatch.setattr(router, "chain", lambda role, personal=True: [_spec()])
    monkeypatch.setattr(
        "companion.llm.router.build_client", lambda spec, key, timeout: _Client()
    )

    budget = TurnBudget.seconds(0.0, label="ход")
    with pytest.raises(TurnBudgetExceeded):
        await router.complete("dialog", [{"role": "user", "content": "привет"}], budget=budget)
    assert called == []


@pytest.mark.asyncio()
async def test_the_request_timeout_is_cut_to_the_rest_of_the_turn(cfg, monkeypatch):
    """Таймаут запроса длиннее остатка хода бессмыслен: он всё равно не успеет."""
    timeouts: list[int] = []

    class _Client:
        async def complete(self, messages, params=None):  # noqa: ANN001
            return "ответ"

    def build(spec, key, timeout):  # noqa: ANN001
        timeouts.append(int(timeout))
        return _Client()

    router = Router(cfg)
    monkeypatch.setattr(router, "chain", lambda role, personal=True: [_spec()])
    monkeypatch.setattr("companion.llm.router.build_client", build)

    budget = TurnBudget.seconds(1.5, label="ход")
    await router.complete("dialog", [{"role": "user", "content": "привет"}], budget=budget)
    assert timeouts and timeouts[0] <= 1500


@pytest.mark.asyncio()
async def test_the_turn_budget_is_found_without_being_passed(cfg, monkeypatch):
    """Вложенный вызов сам берёт бюджет хода: передавать его вручную не нужно."""
    seen: list[float] = []

    class _Client:
        async def complete(self, messages, params=None):  # noqa: ANN001
            budget = current_budget()
            seen.append(budget.remaining() if budget else -1.0)
            return "ответ"

    router = Router(cfg)
    monkeypatch.setattr(router, "chain", lambda role, personal=True: [_spec()])
    monkeypatch.setattr(
        "companion.llm.router.build_client", lambda spec, key, timeout: _Client()
    )

    budget = TurnBudget.seconds(30.0, label="ход")
    with use_budget(budget):
        await router.complete("dialog", [{"role": "user", "content": "привет"}])
    assert seen and seen[0] > 0


@pytest.mark.asyncio()
async def test_the_cascade_stops_when_the_turn_is_over(cfg, monkeypatch):
    """Каскад не должен перебирать все модели после истечения дедлайна."""
    attempts: list[str] = []

    class _Client:
        async def complete(self, messages, params=None):  # noqa: ANN001
            attempts.append("complete")
            raise OSError("соединение отклонено")

    router = Router(cfg)
    monkeypatch.setattr(router, "chain", lambda role, personal=True: [_spec(), _spec()])
    monkeypatch.setattr(
        "companion.llm.router.build_client", lambda spec, key, timeout: _Client()
    )

    budget = TurnBudget.seconds(0.0, label="ход")
    with pytest.raises(TurnBudgetExceeded):
        await router.complete("dialog", [{"role": "user", "content": "привет"}], budget=budget)
    assert attempts == []


# --- диалог --------------------------------------------------------------------


class _BudgetRouter:
    """Модель отвечает слишком поздно: ход не укладывается в дедлайн."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def last_call(self, role: str):
        return None

    def chain(self, *args, **kwargs):
        return []

    def in_slow_lane(self, threshold_ms: int) -> bool:
        return False

    def role_timeout_seconds(self, role: str) -> float:
        return 5.0

    def supports_vision(self, role: str, *, personal: bool = True) -> bool:
        return True

    async def structured(self, role: str, *args, **kwargs):
        self.calls.append(role)
        raise TurnBudgetExceeded("Не уложилась во время: оценка эмоции")

    async def stream(self, role: str, messages, params=None, **kwargs):
        self.calls.append(role)
        raise TurnBudgetExceeded("Не уложилась во время: ответ")
        yield  # pragma: no cover - нужен, чтобы функция осталась генератором


@pytest.mark.asyncio()
async def test_the_reply_says_she_did_not_make_it_in_time(db: sqlite3.Connection, cfg):
    """Честное «не успела» вместо «модель недоступна»: человек зря не ищет поломку."""
    dialogue = Dialogue(cfg, db, _BudgetRouter())
    stream = DialogueStream()

    await dialogue.handle("web", "local", "привет", stream, owner=True)

    events = []
    while not stream.queue.empty():
        events.append(stream.queue.get_nowait())
    errors = [event for event in events if event.type == "error"]
    assert errors, "отказ должен дойти до человека"
    reason = errors[-1].data["reason"]
    assert "не успела" in reason
    assert "недоступна" not in reason


@pytest.mark.asyncio()
async def test_the_budget_is_given_to_the_whole_turn(db: sqlite3.Connection, cfg):
    """Внутри хода бюджет есть: без него вложенные вызовы ничего не ограничивают."""
    seen: list[object] = []

    class _WatchingRouter(_BudgetRouter):
        async def structured(self, role: str, *args, **kwargs):
            seen.append(current_budget())
            raise LLMError("модель молчит")

        async def stream(self, role: str, messages, params=None, **kwargs):
            seen.append(current_budget())
            raise LLMError("модель молчит")
            yield  # pragma: no cover - нужен, чтобы функция осталась генератором

    dialogue = Dialogue(cfg, db, _WatchingRouter())
    await dialogue.handle("web", "local", "привет", DialogueStream(), owner=True)

    assert seen, "диалог должен был позвать модель"
    assert all(budget is not None for budget in seen)
    assert all(isinstance(budget, TurnBudget) for budget in seen)


@pytest.mark.asyncio()
async def test_the_turn_budget_comes_from_the_config(db: sqlite3.Connection, cfg):
    """Дедлайн хода задаётся конфигом, а не зашит в код."""
    assert cfg.llm.turn_deadline_seconds > 0
    # В конфиге он тоже есть: без него значение молча взялось бы из умолчания.
    raw = load_config(REPO_ROOT)
    assert raw.llm.turn_deadline_seconds == cfg.llm.turn_deadline_seconds


@pytest.mark.asyncio()
async def test_a_turn_that_fits_the_deadline_is_not_cut(db: sqlite3.Connection, cfg):
    """Обычный ход внутри дедлайна идёт как прежде: бюджет не мешает."""
    class _FastRouter(_BudgetRouter):
        async def structured(self, role: str, *args, **kwargs):
            return {"emotion": "спокойно", "valence": 0.0, "arousal": 0.0, "dominance": 0.0,
                    "significance": 0.1, "reason": "обычная реплика"}

        async def stream(self, role: str, messages, params=None, **kwargs):
            self.calls.append(role)
            yield "Привет."

    dialogue = Dialogue(cfg, db, _FastRouter())
    stream = DialogueStream()
    await dialogue.handle("web", "local", "привет", stream, owner=True)

    assert stream.final_text == "Привет."


def test_the_budget_is_not_left_behind_after_the_turn():
    """Бюджет хода не должен протекать в следующий: иначе второй ход будет короче."""
    budget = TurnBudget.seconds(30.0)
    with use_budget(budget):
        assert current_budget() is budget
    assert current_budget() is None
    assert time.monotonic() > 0
