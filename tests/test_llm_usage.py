"""Расход квоты: считаются попытки, и счётчики переживают перезапуск.

Раньше лимит из models.yaml считался по удачным ответам: запрос, который
упал с таймаутом или 429, стоил провайдеру квоты, но не стоил нам лимита.
Кроме того, счётчики жили в памяти процесса, поэтому перезапуск сервиса
выглядел так, будто лимиты не тронуты.

Теперь попытка — это запрос к провайдеру (включая внутренние повторы
клиента), а счётчики лежат в БД.
"""

from __future__ import annotations

import sqlite3
from dataclasses import replace

import pytest

from companion.config import load_config
from companion.db.db import connect, init_db
from companion.llm import probe
from companion.llm.client import LLMUnavailable, ModelSpec
from companion.llm.router import PROBE_ROLE, BudgetExceeded, Router, Usage

REPO_ROOT = load_config().root


@pytest.fixture()
def cfg():
    return load_config(REPO_ROOT)


@pytest.fixture()
def db(tmp_path):
    conn = connect(tmp_path / "d.db")
    init_db(conn)
    yield conn
    conn.close()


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


def _limited(cfg, hourly: int = 1) -> object:
    """Конфиг с лимитом роли: столько попыток в час."""
    return replace(
        cfg,
        models={
            **cfg.models,
            "budgets": {"per_hour": {"dialog": hourly}, "per_day": {}},
        },
    )


class _Client:
    """Клиент без счётчика запросов: одна попытка — один запрос."""

    def __init__(self, text: str = "ответ", fail: bool = False) -> None:
        self.text = text
        self.fail = fail

    async def complete(self, messages, params=None):  # noqa: ANN001
        if self.fail:
            raise LLMUnavailable("модель недоступна")
        return self.text


class _RetryingClient:
    """Клиент, который сам повторил запрос: к провайдеру ушло два."""

    def __init__(self) -> None:
        self.requests = 0

    async def complete(self, messages, params=None):  # noqa: ANN001
        self.requests += 2
        return "ответ"


# --- учёт попыток --------------------------------------------------------------


@pytest.mark.asyncio()
async def test_a_failed_attempt_costs_the_budget(cfg, monkeypatch):
    """Провал — тоже запрос к провайдеру: он съел квоту."""
    router = Router(cfg)
    monkeypatch.setattr(router, "chain", lambda role, personal=True: [_spec()])
    monkeypatch.setattr(
        "companion.llm.router.build_client",
        lambda spec, key, timeout: _Client(fail=True),
    )

    with pytest.raises(LLMUnavailable):
        await router.complete("dialog", [{"role": "user", "content": "привет"}])

    assert router.usage.hourly("dialog") == 1
    assert router.usage.daily("dialog") == 1


@pytest.mark.asyncio()
async def test_the_client_retries_are_counted_as_well(cfg, monkeypatch):
    """Внутренний повтор клиента — тоже запрос: два обращения, две единицы."""
    router = Router(cfg)
    monkeypatch.setattr(router, "chain", lambda role, personal=True: [_spec()])
    monkeypatch.setattr(
        "companion.llm.router.build_client",
        lambda spec, key, timeout: _RetryingClient(),
    )

    await router.complete("dialog", [{"role": "user", "content": "привет"}])

    assert router.usage.hourly("dialog") == 2


@pytest.mark.asyncio()
async def test_a_failed_attempt_exhausts_the_limit(cfg, monkeypatch):
    """Лимит кончился после неудачи: следующая попытка уже не должна идти."""
    router = Router(_limited(cfg, hourly=1))
    monkeypatch.setattr(router, "chain", lambda role, personal=True: [_spec()])
    monkeypatch.setattr(
        "companion.llm.router.build_client",
        lambda spec, key, timeout: _Client(fail=True),
    )

    with pytest.raises(LLMUnavailable):
        await router.complete("dialog", [{"role": "user", "content": "привет"}])
    with pytest.raises(BudgetExceeded):
        await router.complete("dialog", [{"role": "user", "content": "ещё раз"}])


@pytest.mark.asyncio()
async def test_the_cascade_stops_when_the_limit_is_gone(cfg, monkeypatch):
    """Каскад не должен перебирать модели после исчерпанного лимита."""
    attempts: list[str] = []

    class _Counting(_Client):
        async def complete(self, messages, params=None):  # noqa: ANN001
            attempts.append("complete")
            raise LLMUnavailable("модель недоступна")

    router = Router(_limited(cfg, hourly=1))
    monkeypatch.setattr(router, "chain", lambda role, personal=True: [_spec(), _spec()])
    monkeypatch.setattr(
        "companion.llm.router.build_client",
        lambda spec, key, timeout: _Counting(),
    )

    # Первая попытка съела лимит, вторая уже не должна уходить к провайдеру.
    with pytest.raises(BudgetExceeded):
        await router.complete("dialog", [{"role": "user", "content": "привет"}])
    assert len(attempts) == 1


# --- персистентность -----------------------------------------------------------


def test_the_counters_survive_a_restart(cfg, db: sqlite3.Connection):
    """Перезапуск сервиса не обнуляет счётчики: квота у провайдера ушла."""
    router = Router(cfg)
    router.bind_usage(db)
    router.usage.bump("dialog", 3)
    router.save_usage(db)

    fresh = Router(cfg)
    fresh.bind_usage(db)
    assert fresh.usage.hourly("dialog") == 3
    assert fresh.usage.daily("dialog") == 3


@pytest.mark.asyncio()
async def test_a_restart_does_not_give_the_budget_back(cfg, db: sqlite3.Connection, monkeypatch):
    """Лимит из models.yaml после перезапуска остаётся исчерпанным."""
    limited = _limited(cfg, hourly=1)
    router = Router(limited)
    router.bind_usage(db)
    monkeypatch.setattr(router, "chain", lambda role, personal=True: [_spec()])
    monkeypatch.setattr(
        "companion.llm.router.build_client",
        lambda spec, key, timeout: _Client(fail=True),
    )
    with pytest.raises(LLMUnavailable):
        await router.complete("dialog", [{"role": "user", "content": "привет"}])

    fresh = Router(limited)
    fresh.bind_usage(db)
    monkeypatch.setattr(fresh, "chain", lambda role, personal=True: [_spec()])
    monkeypatch.setattr(
        "companion.llm.router.build_client",
        lambda spec, key, timeout: _Client(fail=True),
    )
    with pytest.raises(BudgetExceeded):
        await fresh.complete("dialog", [{"role": "user", "content": "ещё раз"}])


def test_the_counters_are_reset_when_the_hour_changes(cfg, db: sqlite3.Connection):
    """Час сменился — часовой счётчик чист, суточный помнит."""
    router = Router(cfg)
    router.bind_usage(db)
    router.usage.bump("dialog", 5)
    router.save_usage(db)

    router.usage.hour["_hour"] = "2000-01-01T00"
    router.save_usage(db)

    fresh = Router(cfg)
    fresh.bind_usage(db)
    assert fresh.usage.hourly("dialog") == 0
    assert fresh.usage.daily("dialog") == 5


def test_broken_counters_do_not_break_the_service(cfg, db: sqlite3.Connection):
    """Мусор в БД не должен ронять сервис: счётчики просто не читаются."""
    from companion.db.db import set_kv
    from companion.llm.router import USAGE_KEY

    set_kv(db, USAGE_KEY, "не json")
    router = Router(cfg)
    router.bind_usage(db)
    assert router.usage.hourly("dialog") == 0


# --- пробы ---------------------------------------------------------------------


@pytest.mark.asyncio()
async def test_the_probe_costs_the_budget(cfg, monkeypatch):
    """Проба шлёт настоящие запросы: их расход тоже должен быть виден."""
    usage = Usage()

    class _ProbeClient:
        def __init__(self) -> None:
            self.requests = 0

    async def reachable(client):  # noqa: ARG001
        client.requests += 1
        return True, 100.0

    async def stream_ok(client, max_tokens=600):  # noqa: ARG001
        client.requests += 1
        return {"ok": True}

    async def json_check(*args, **kwargs):  # noqa: ARG001
        return {"ok": True}

    monkeypatch.setattr(probe, "_check_reachable", reachable)
    monkeypatch.setattr(probe, "_check_stream", stream_ok)
    monkeypatch.setattr(probe, "_check_json_schema", json_check)
    monkeypatch.setattr(probe, "_check_tool_plan", json_check)
    monkeypatch.setattr(probe, "build_client", lambda *a, **k: _ProbeClient())
    monkeypatch.setattr(probe, "_key", lambda spec=None: "test-key")

    await probe.probe_model(cfg, "llm-minimax", usage=usage)

    assert usage.hourly(PROBE_ROLE) == 2


@pytest.mark.asyncio()
async def test_the_probe_stops_when_its_limit_is_gone(cfg, db: sqlite3.Connection, monkeypatch):
    """Пробы не должны выедать квоту ролей: у них свой предел."""
    limited = replace(
        cfg,
        models={
            **cfg.models,
            "budgets": {"per_hour": {PROBE_ROLE: 1}, "per_day": {}},
        },
    )
    router = Router(limited)
    router.bind_usage(db)
    router.usage.bump(PROBE_ROLE, 1)

    async def never(*args, **kwargs):  # noqa: ARG001
        raise AssertionError("проба не должна была запускаться")

    monkeypatch.setattr(probe, "probe_model", never)

    results = await probe.run_probes(limited, db, ["llm-minimax"], router=router)
    assert results == []
