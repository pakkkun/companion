"""Путь к бесплатным моделям через шлюз LLMflare.

Шлюз выглядит как обычный HTTP-провайдер, поэтому проверяем ровно то, что
отличает его от остальных: ключ из окружения, приоритет параметров,
приватность free_tier и то, что каскад остаётся рабочим, если шлюз выключен.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import replace

import pytest

from companion.config import load_config
from companion.llm.client import LLMAuthError, LLMUnavailable, ModelSpec, _more_tokens
from companion.llm.router import (
    ChunkCounter,
    Router,
    _api_key,
    _await_first_text,
    _first_chunk_timeout,
    _params,
    _thinking_chunk_timeout,
)

REPO_ROOT = load_config().root


@pytest.fixture()
def cfg():
    return load_config(REPO_ROOT)


def test_gateway_is_plain_http(cfg):
    provider = cfg.models["providers"]["llmflare"]
    assert provider["base_url"].endswith("/v1")
    assert provider["transport"] == "http"
    assert provider["api_key_env"] == "LLMFLARE_API_KEY"


def test_gateway_models_are_declared_free_tier(cfg):
    """NVIDIA записывает trial-запросы: модели не должны выглядеть zero-retention."""
    aliases = [a for a, m in cfg.models["models"].items() if m.get("provider") == "llmflare"]
    assert aliases, "в models.yaml нет моделей шлюза"
    for alias in aliases:
        spec = Router(cfg).spec_for(alias)
        assert spec.privacy == "free_tier"


def test_gateway_models_lead_the_roles(cfg):
    """Шлюз — единственный живой путь, поэтому он первый во всех ролях."""
    roles = cfg.role_models()
    for role in ("dialog", "appraisal", "vision"):
        assert roles[role]["primary"].startswith("llm-"), role


def test_key_comes_from_env(cfg, monkeypatch):
    monkeypatch.setenv("LLMFLARE_API_KEY", "из-окружения")
    assert _api_key(Router(cfg).spec_for("llm-minimax")) == "из-окружения"


def test_missing_key_fails_honestly(cfg, monkeypatch):
    monkeypatch.delenv("LLMFLARE_API_KEY", raising=False)
    with pytest.raises(LLMAuthError):
        _api_key(Router(cfg).spec_for("llm-minimax"))


def test_missing_provider_is_not_silently_redirected():
    """Модель без провайдера не должна молча уходить на чужой адрес."""
    spec = ModelSpec("x", "id", "openai_chat", "standard", "https://x", {})
    with pytest.raises(LLMAuthError):
        _api_key(spec)


def test_params_precedence_model_then_role_then_call(cfg):
    """Роль может переопределить модель, разовый вызов — всё остальное."""
    spec = Router(cfg).spec_for("llm-minimax")
    role = {"params": {"temperature": 0.2, "reasoning_effort": None}}
    merged = _params(spec, role, {"temperature": 0.9})
    assert merged["temperature"] == 0.9
    assert merged["reasoning_effort"] is None  # роль сняла параметр модели


def test_role_timeouts_allow_the_slow_free_lane(cfg):
    """Медленный бесплатный апстрим не должен ронять диалог.

    Ultra отвечает за 5–13 с, и ждать её можно. А первое слово — нет:
    в диалоге запас нужен на размышления, но не на все 90 с. Поэтому общий
    таймаут длинный, а на первый кусок — заметно короче.
    """
    for role in ("dialog", "autonomy", "summary"):
        spec = cfg.role_models()[role]
        assert int(spec["timeout_ms"]) >= 30000, f"{role}: таймаут меньше медленной полосы"
    for role in ("dialog",):
        spec = cfg.role_models()[role]
        first = int(spec["first_chunk_timeout_ms"])
        assert first <= 25000, f"{role}: первое слово ждём слишком долго"
        assert first < int(spec["timeout_ms"]), f"{role}: первый кусок не короче всего ответа"
    appraisal = cfg.role_models()["appraisal"]
    assert int(appraisal["timeout_ms"]) < 30000, "оценка эмоции обязана быть короткой"


def test_slow_lane_is_measured_not_guessed(cfg):
    """Роутер обязан знать, что модель вязнет: на этом строится экономия вызовов."""
    router = Router(cfg)
    assert router.in_slow_lane(1000) is False  # ещё ничего не мерили
    router.record_call("dialog", 40_000, True)
    assert router.in_slow_lane(12_000) is True
    router.record_call("dialog", 900, True)
    assert router.in_slow_lane(12_000) is False


def test_last_call_remembers_the_role(cfg):
    """Решение про оценку эмоции смотрит на последний вызов своей роли."""
    router = Router(cfg)
    assert router.last_call("appraisal") is None
    router.record_call("dialog", 900, True)
    router.record_call("appraisal", 6_000, True)
    assert router.last_call("appraisal") == (6_000, True)
    router.record_call("appraisal", 7_000, False)
    assert router.last_call("appraisal") == (7_000, False)


async def test_slow_lane_switches_appraisal_to_heuristic(cfg):
    """В медной полосе эмоция считается эвристикой: лишний вызов модели слишком дорог."""
    from companion.dialogue import Dialogue

    router = Router(cfg)
    router.record_call("dialog", 45_000, True)
    dialogue = Dialogue.__new__(Dialogue)
    dialogue.config = cfg
    dialogue.router = router
    dialogue._appraisal_turn = 1
    dialogue._appraisal_skip_until = 0
    assert dialogue._use_appraisal_model() is False

    router.record_call("dialog", 800, True)
    assert dialogue._use_appraisal_model() is True

    always = replace(cfg, emotions=replace(cfg.emotions, appraisal_model="always"))
    dialogue.config = always
    router.record_call("dialog", 45_000, True)
    assert dialogue._use_appraisal_model() is True

    never = replace(cfg, emotions=replace(cfg.emotions, appraisal_model="never"))
    dialogue.config = never
    router.record_call("dialog", 800, True)
    assert dialogue._use_appraisal_model() is False


async def test_slow_appraisal_is_not_retried_every_turn(cfg):
    """Вязкая оценка эмоции не должна повторяться ход за ходом."""
    from companion.dialogue import Dialogue

    router = Router(cfg)
    router.record_call("dialog", 800, True)
    router.record_call("appraisal", 45_000, False)  # модель не ответила вовсе
    dialogue = Dialogue.__new__(Dialogue)
    dialogue.config = cfg
    dialogue.router = router
    dialogue._appraisal_turn = 1
    dialogue._appraisal_skip_until = 0
    assert dialogue._use_appraisal_model() is False
    # Следующие ходы тоже обходятся без модели: эвристика честная, минута ожидания — нет.
    dialogue._appraisal_turn = 2
    assert dialogue._use_appraisal_model() is False
    dialogue._appraisal_turn = 3
    assert dialogue._use_appraisal_model() is False


async def test_heuristic_appraisal_does_not_call_the_model():
    """Эвристика обязана быть настоящей заменой, а не ещё одним вызовом."""
    from companion.emotions.appraisal import Appraiser

    class ExplodingRouter:
        async def structured(self, *args, **kwargs):  # noqa: ANN002, ANN003
            raise AssertionError("модель не должна вызываться")

    appraisal = await Appraiser(ExplodingRouter()).evaluate("ты меня забыла?", use_model=False)
    assert appraisal.source == "heuristic"
    assert "модель занята" in appraisal.reason
    assert appraisal.deltas  # состояние всё равно сдвигается


def test_first_chunk_timeout_is_role_decided(cfg):
    spec = Router(cfg).spec_for("llm-minimax")
    assert _first_chunk_timeout(spec, {"first_chunk_timeout_ms": 25000}) == 25.0
    assert 0 < _first_chunk_timeout(spec, {}) < 30


def test_thinking_leash_is_off_unless_the_role_asks(cfg):
    """Без явного числа роль ведёт себя как раньше: один поводок на всё."""
    assert _thinking_chunk_timeout({}) == 0.0
    assert _thinking_chunk_timeout({"first_chunk_thinking_ms": 75000}) == 75.0


async def test_thinking_stream_is_not_mistaken_for_silence():
    """Размышления в потоке продлевают поводок: модель жива, просто думает."""
    ticks = ChunkCounter()

    async def agen():
        for _ in range(8):
            await asyncio.sleep(0.05)
            ticks.bump()
        yield "наконец-то текст"

    text = await _await_first_text(
        agen(), silent_s=0.1, thinking_s=2.0, ticks=ticks
    )
    assert text == "наконец-то текст"


async def test_silent_stream_is_cut_on_the_short_leash():
    """Тишина без чанков — по-прежнему повод переключиться на запасную модель."""

    async def agen():
        await asyncio.sleep(10)
        yield "никогда"

    started = time.monotonic()
    with pytest.raises(TimeoutError):
        await _await_first_text(
            agen(), silent_s=0.05, thinking_s=5.0, ticks=ChunkCounter()
        )
    assert time.monotonic() - started < 1


def test_more_tokens_triples_and_is_capped():
    assert _more_tokens({"max_tokens": 400}) == 1200
    assert _more_tokens({"max_output_tokens": 500}) == 1500
    assert _more_tokens({}) == 2400
    assert _more_tokens({"max_tokens": 90_000}) == 64_000


async def test_chain_survives_one_dead_model(cfg, monkeypatch):
    """Первая модель не ответила — каскад обязан дойти до следующей, а не упасть."""
    monkeypatch.setattr("companion.llm.router.build_client", lambda spec, key, timeout: _Client(spec))
    text = await Router(cfg).complete("dialog", [{"role": "user", "content": "привет"}])
    assert text == "ответ запасной модели"


class _Client:
    """Первый вызов падает, второй отвечает: так виден живой каскад."""

    calls = 0

    def __init__(self, spec: ModelSpec) -> None:
        self.spec = spec

    async def complete(self, messages, params=None):  # noqa: ANN001
        type(self).calls += 1
        if type(self).calls == 1:
            raise OSError("соединение отклонено")
        return "ответ запасной модели"

    async def structured(self, messages, schema, params=None, retries=1):  # noqa: ANN001
        type(self).calls += 1
        if type(self).calls == 1:
            raise OSError("соединение отклонено")
        return {}


async def test_all_gateway_models_fail_honestly(cfg, monkeypatch):
    """Если не отвечает никто — это честная ошибка, а не выдуманная реплика."""
    monkeypatch.setattr(
        "companion.llm.router.build_client", lambda spec, key, timeout: _DeadClient(spec)
    )
    with pytest.raises(LLMUnavailable) as err:
        await Router(cfg).complete("dialog", [{"role": "user", "content": "привет"}])
    assert "не ответила" in str(err.value)


async def test_dead_gateway_is_reported_honestly(cfg, monkeypatch):
    """Вся цепочка через шлюз: в ошибке должно быть видно, что дело в шлюзе."""
    monkeypatch.setattr(
        "companion.llm.router.build_client",
        lambda spec, key, timeout: _DeadClient(spec),
    )
    with pytest.raises(LLMUnavailable) as err:
        await Router(cfg).complete("dialog", [{"role": "user", "content": "привет"}])
    assert "шлюз" in str(err.value)
    assert cfg.models["providers"]["llmflare"]["base_url"] in str(err.value)


class _DeadClient:
    def __init__(self, spec: ModelSpec) -> None:
        self.spec = spec

    async def complete(self, messages, params=None):  # noqa: ANN001
        raise OSError("All connection attempts failed")
