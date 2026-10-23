"""Путь к бесплатным моделям через локальный zen-proxy.

Он выглядит как обычный HTTP-провайдер, поэтому проверяем ровно то, что
отличает его от остальных: ключ по умолчанию, отсутствие секретов, приоритет
параметров и то, что каскад остаётся рабочим, если прокси выключен.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from companion.config import load_config
from companion.llm.client import LLMAuthError, LLMUnavailable, ModelSpec, _more_tokens
from companion.llm.router import Router, _api_key, _first_chunk_timeout, _params

REPO_ROOT = load_config().root


@pytest.fixture()
def cfg():
    return load_config(REPO_ROOT)


def test_zen_provider_is_local_http(cfg):
    provider = cfg.models["providers"]["zen_proxy"]
    assert provider["base_url"] == "http://127.0.0.1:8787/v1"
    assert provider["transport"] == "http"


def test_zen_models_are_zero_retention(cfg):
    """Тот же апстрим opencode.ai/inference, что и у CLI-пути: личные каналы допустимы."""
    aliases = [a for a, m in cfg.models["models"].items() if m.get("provider") == "zen_proxy"]
    assert aliases, "в models.yaml нет моделей zen-proxy"
    for alias in aliases:
        assert cfg.model_alias(alias)["privacy"] == "zero_retention"


def test_zen_models_lead_the_roles(cfg):
    """Прокси быстрее CLI, поэтому он идёт первым — иначе квота CLI убьёт диалог."""
    roles = cfg.role_models()
    assert roles["dialog"]["primary"].startswith("zen-")
    assert roles["appraisal"]["primary"].startswith("zen-")


def test_no_secret_needed_for_zen(cfg, monkeypatch):
    monkeypatch.delenv("ZEN_PROXY_KEY", raising=False)
    spec = Router(cfg).spec_for("zen-deepseek")
    assert _api_key(spec) == "public"


def test_env_key_overrides_default(cfg, monkeypatch):
    monkeypatch.setenv("ZEN_PROXY_KEY", "из-окружения")
    assert _api_key(Router(cfg).spec_for("zen-deepseek")) == "из-окружения"


def test_missing_key_without_default_still_fails(monkeypatch):
    """Прокси без ключа работает, но это не повод забыть про остальных провайдеров."""
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    spec = ModelSpec("x", "id", "openai_chat", "standard", "https://x", {})
    with pytest.raises(LLMAuthError):
        _api_key(spec)


def test_params_precedence_model_then_role_then_call(cfg):
    """Роль может переопределить модель, разовый вызов — всё остальное."""
    spec = Router(cfg).spec_for("zen-deepseek")
    role = {"params": {"temperature": 0.2, "reasoning_effort": None}}
    merged = _params(spec, role, {"temperature": 0.9})
    assert merged["temperature"] == 0.9
    assert merged["reasoning_effort"] is None  # роль сняла параметр модели


def test_role_timeouts_allow_the_slow_free_lane(cfg):
    """Медленный бесплатный апстрим не должен ронять диалог.

    Полный ответ иногда идёт 35–45 с, и ждать его можно. А первое слово — нет:
    23.10 glm молчал все 90 с, а ответ за 3 с дал deepseek. Поэтому общий
    таймаут длинный, а на первый кусок — короткий: ход успевает перейти к живой
    модели, пока человек ещё смотрит на «печатает…».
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
    spec = Router(cfg).spec_for("zen-deepseek")
    assert _first_chunk_timeout(spec, {"first_chunk_timeout_ms": 25000}) == 25.0
    assert 0 < _first_chunk_timeout(spec, {}) < 30
    cli = ModelSpec("c", "i", "openai_chat", "zero_retention", "x", {}, transport="opencode_cli")
    assert _first_chunk_timeout(cli, {}) >= 30  # CLI медленный, это ожидаемо


def test_more_tokens_triples_and_is_capped():
    assert _more_tokens({"max_tokens": 400}) == 1200
    assert _more_tokens({"max_output_tokens": 500}) == 1500
    assert _more_tokens({}) == 2400
    assert _more_tokens({"max_tokens": 90_000}) == 64_000


async def test_chain_survives_a_dead_proxy(cfg, monkeypatch):
    """Прокси выключен — каскад обязан дойти до следующей модели, а не упасть."""
    monkeypatch.setattr("companion.llm.router.build_client", lambda spec, key, timeout: _Client(spec))
    text = await Router(cfg).complete("dialog", [{"role": "user", "content": "привет"}])
    assert text == "ответ запасной модели"


class _Client:
    """Прокси лежит (порт 9 — заглушка), остальные модели отвечают как обычно."""

    def __init__(self, spec: ModelSpec) -> None:
        self.spec = spec

    async def complete(self, messages, params=None):  # noqa: ANN001
        if "127.0.0.1:9" in self.spec.base_url:
            raise OSError("127.0.0.1:9 — соединение отклонено")
        return "ответ запасной модели"

    async def structured(self, messages, schema, params=None, retries=1):  # noqa: ANN001
        if "127.0.0.1:9" in self.spec.base_url:
            raise OSError("127.0.0.1:9 — соединение отклонено")
        return {}


async def test_all_zen_models_fail_honestly(cfg, monkeypatch):
    """Если не отвечает никто — это честная ошибка, а не выдуманная реплика."""
    monkeypatch.setattr(
        "companion.llm.router.build_client", lambda spec, key, timeout: _DeadClient(spec)
    )
    with pytest.raises(LLMUnavailable) as err:
        await Router(cfg).complete("dialog", [{"role": "user", "content": "привет"}])
    assert "не ответила" in str(err.value)


async def test_dead_proxy_is_reported_honestly(cfg, monkeypatch):
    """Вся цепочка через прокси: пользователь должен знать, что дело в прокси."""
    monkeypatch.setattr(
        "companion.llm.router.build_client",
        lambda spec, key, timeout: _DeadClient(spec),
    )
    with pytest.raises(LLMUnavailable) as err:
        await Router(cfg).complete("dialog", [{"role": "user", "content": "привет"}])
    assert "zen-proxy" in str(err.value)


class _DeadClient:
    def __init__(self, spec: ModelSpec) -> None:
        self.spec = spec

    async def complete(self, messages, params=None):  # noqa: ANN001
        raise OSError("All connection attempts failed")