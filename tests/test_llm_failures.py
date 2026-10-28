"""Диагностика рантайма: отказы по типам и два эндпоинта.

Раньше отказ модели был просто «модель не ответила»: таймаут, исчерпанная
квота провайдера, пустой ответ и отказ модели выглядели одинаково. По такому
логу нельзя понять, что чинить — провайдера, промпт или лимит.

Теперь роутер считает отказы по типам, а `/api/health` и `/api/router/stats`
показывают состояние целиком: база, очередь, CLIP, OCR, роли и квота.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from companion.config import load_config
from companion.db.db import connect, init_db
from companion.llm.client import (
    LLMAuthError,
    LLMQuotaExceeded,
    LLMTimeout,
    LLMUnavailable,
    ModelSpec,
)
from companion.llm.router import BudgetExceeded, Router, VisionRefused
from companion.web.server import create_app

REPO_ROOT = Path(__file__).resolve().parents[1]
PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 32


@pytest.fixture()
def cfg():
    return load_config(REPO_ROOT)


@pytest.fixture()
def db(tmp_path):
    conn = connect(tmp_path / "d.db")
    init_db(conn)
    yield conn
    conn.close()


def _spec(alias: str = "llm-minimax", *, vision: bool = True) -> ModelSpec:
    return ModelSpec(
        alias,
        "id-a",
        "openai_chat",
        "zero_retention",
        "http://127.0.0.1:9/v1",
        {"vision": vision},
        api_key_default="test-key",
    )


class _Failing:
    """Клиент, который всегда падает с одной и той же ошибкой."""

    def __init__(self, error: Exception) -> None:
        self.error = error

    async def complete(self, messages, params=None):  # noqa: ANN001, ARG002
        raise self.error


class _Text:
    """Клиент, который отвечает заранее заданным текстом."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.last_served_by = ""

    async def complete(self, messages, params=None):  # noqa: ANN001, ARG002
        return self.text


def _wire(monkeypatch, client) -> None:
    monkeypatch.setattr(
        "companion.llm.router.build_client",
        lambda spec, key, timeout: client,  # noqa: ARG005
    )


# --- отказы по типам ------------------------------------------------------------


@pytest.mark.asyncio()
async def test_a_timeout_is_counted_as_a_timeout(cfg, monkeypatch):
    """Молчание модели — отдельная поломка, а не «недоступна»."""
    router = Router(cfg)
    monkeypatch.setattr(router, "chain", lambda role, personal=True: [_spec()])
    _wire(monkeypatch, _Failing(LLMTimeout("не ответила вовремя")))

    with pytest.raises(LLMUnavailable):
        await router.complete("dialog", [{"role": "user", "content": "привет"}])

    stats = router.failure_stats()
    assert stats["total"]["timeout"] == 1
    assert stats["by_role"]["dialog"]["timeout"] == 1


@pytest.mark.asyncio()
async def test_the_provider_quota_is_counted_as_a_quota(cfg, monkeypatch):
    """Квота провайдера кончилась — это «quota», а не «unavailable»."""
    router = Router(cfg)
    monkeypatch.setattr(router, "chain", lambda role, personal=True: [_spec()])
    _wire(monkeypatch, _Failing(LLMQuotaExceeded("free limit reached")))

    with pytest.raises(LLMUnavailable):
        await router.complete("dialog", [{"role": "user", "content": "привет"}])

    assert router.failure_stats()["total"]["quota"] == 1


@pytest.mark.asyncio()
async def test_a_rejected_key_is_counted_as_an_auth_problem(cfg, monkeypatch):
    """Отказ ключа — это «auth»: чинить надо ключ, а не модель."""
    router = Router(cfg)
    monkeypatch.setattr(router, "chain", lambda role, personal=True: [_spec()])
    _wire(monkeypatch, _Failing(LLMAuthError("ключ отклонён")))

    with pytest.raises(LLMUnavailable):
        await router.complete("dialog", [{"role": "user", "content": "привет"}])

    assert router.failure_stats()["total"]["auth"] == 1


@pytest.mark.asyncio()
async def test_an_exhausted_limit_is_counted_as_a_budget_problem(cfg, monkeypatch):
    """Исчерпанный лимит роли — это «budget», а не поломка модели."""
    limited = replace(
        cfg,
        models={
            **cfg.models,
            "budgets": {"per_hour": {"dialog": 1}, "per_day": {}},
        },
    )
    router = Router(limited)
    monkeypatch.setattr(router, "chain", lambda role, personal=True: [_spec()])
    _wire(monkeypatch, _Text("ответ"))

    await router.complete("dialog", [{"role": "user", "content": "привет"}])
    with pytest.raises(BudgetExceeded):
        await router.complete("dialog", [{"role": "user", "content": "ещё раз"}])

    assert router.failure_stats()["total"]["budget"] == 1


@pytest.mark.asyncio()
async def test_an_empty_vision_answer_is_counted_as_empty(cfg, monkeypatch):
    """Пустой ответ — не то же самое, что отказ: модель ответила, но ничем."""
    router = Router(cfg)
    monkeypatch.setattr(router, "chain", lambda role, personal=True: [_spec()])
    _wire(monkeypatch, _Text("   "))

    with pytest.raises(LLMUnavailable):
        await router.describe_image_result("vision", PNG, "опиши")

    assert router.failure_stats()["total"]["empty"] == 1


@pytest.mark.asyncio()
async def test_a_refusal_is_counted_as_a_refusal(cfg, monkeypatch):
    """Отказ модели виден отдельным счётчиком: он не чинится ни таймаутом."""
    router = Router(cfg)
    monkeypatch.setattr(router, "chain", lambda role, personal=True: [_spec()])
    _wire(monkeypatch, _Text("Извините, но я не могу выполнить этот запрос."))

    with pytest.raises(VisionRefused):
        await router.describe_image_result("vision", PNG, "опиши")

    assert router.failure_stats()["total"]["refusal"] == 1


@pytest.mark.asyncio()
async def test_a_substituted_model_is_counted_separately(cfg, monkeypatch):
    """Шлюз отдал другую модель — это «substituted», а не «unavailable»."""
    router = Router(cfg)
    monkeypatch.setattr(router, "chain", lambda role, personal=True: [_spec()])
    client = _Text("описание")
    client.last_served_by = "other/model"
    _wire(monkeypatch, client)

    with pytest.raises(LLMUnavailable):
        await router.describe_image_result("vision", PNG, "опиши")

    assert router.failure_stats()["total"]["substituted"] == 1


def test_the_stats_are_split_by_role(cfg):
    """По ролям видно, кто именно ломается: диалог или слежение."""
    router = Router(cfg)
    router.record_failure("dialog", "timeout")
    router.record_failure("dialog", "timeout")
    router.record_failure("vision_watch", "empty")

    stats = router.failure_stats()
    assert stats["by_role"]["dialog"]["timeout"] == 2
    assert stats["by_role"]["vision_watch"]["empty"] == 1
    assert stats["total"]["timeout"] == 2
    assert stats["total"]["empty"] == 1


def test_the_role_view_shows_who_answered(cfg):
    """По роли видно, кто ответил последним и сколько было отказов."""
    router = Router(cfg)
    router.record_call("dialog", 120.0, True, "llm-minimax")
    router.record_call("dialog", 300.0, False, "llm-vl")
    router.record_failure("dialog", "timeout")

    roles = router.role_stats()
    assert roles["dialog"]["last_model"] == "llm-minimax"
    assert roles["dialog"]["calls"] == 2
    assert roles["dialog"]["ok"] == 1
    assert roles["dialog"]["failed"] == 1
    assert roles["dialog"]["failures"]["timeout"] == 1


# --- эндпоинты -----------------------------------------------------------------


def _client(cfg) -> TestClient:
    """Клиент без lifespan: полный старт поднимает автономию и браузер Discord.

    Контекстный менеджер у TestClient запускает lifespan, а это значит —
    автономию, пробы моделей и браузер Discord. Для проверки эндпоинтов это
    лишнее и опасно, поэтому lifespan не включаем: приложение отвечает и
    без него, а состояние «заводится» честно показывается в ответе.
    """
    app = create_app(cfg)
    return TestClient(app)


def test_health_reports_the_parts_of_the_service(cfg):
    """Диагностика отвечает и показывает, что именно живно."""
    client = _client(cfg)
    payload = client.get("/api/health").json()

    assert payload["status"] in {"starting", "ok", "degraded"}
    assert "uptime_seconds" in payload
    assert "db" in payload
    assert "queue" in payload
    assert "clip" in payload
    assert "ocr" in payload
    assert "roles" in payload


def test_health_says_starting_before_the_database_is_open(cfg):
    """До подключения к базе сервис честно говорит, что он ещё заводится."""
    client = _client(cfg)
    payload = client.get("/api/health").json()

    assert payload["status"] == "starting"
    assert payload["counters"] == {}


def test_router_stats_show_roles_budget_and_failures(cfg, db):
    """Статистика роутера: роли, квота, отказы и очередь — всё в одном месте."""
    app = create_app(cfg)
    router = Router(cfg)
    router.bind_usage(db)
    router.record_call("dialog", 100.0, True, "llm-minimax")
    router.record_failure("dialog", "timeout")
    state = app.state.companion_state
    state["conn"] = db
    state["router"] = router

    client = TestClient(app)
    payload = client.get("/api/router/stats").json()

    assert payload["status"] == "ok"
    assert payload["roles"]["dialog"]["last_model"] == "llm-minimax"
    assert payload["failures"]["total"]["timeout"] == 1
    assert payload["queue"]["max"] == cfg.llm.max_concurrency
    assert payload["budget"]["dialog"]["hour_limit"] is not None
    assert payload["limits"]["per_hour"]["dialog"] is not None


def test_router_stats_says_starting_without_a_router(cfg):
    """Без роутера статистика пустая, но не падает: диагностика не должна ронять сервис."""
    client = _client(cfg)
    payload = client.get("/api/router/stats").json()

    assert payload["status"] == "starting"
    assert payload["roles"] == {}
    assert payload["recent"] == []
