"""Проверки LLM-слоя без обращения к сети."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from companion.config import load_config
from companion.llm.client import (
    LLMBadOutput,
    LLMError,
    ModelSpec,
    OpenAICompatClient,
    validate_json,
)
from companion.llm.router import Router

REPO_ROOT = Path(__file__).resolve().parent.parent

SCHEMA = {
    "type": "object",
    "properties": {"mood": {"type": "string"}, "intensity": {"type": "number"}},
    "required": ["mood", "intensity"],
}


def _sse(chunks: list[dict]) -> str:
    """Тело потока в формате SSE."""
    lines = [f"data: {json.dumps(chunk, ensure_ascii=False)}" for chunk in chunks]
    return "\n\n".join([*lines, "data: [DONE]"]) + "\n\n"


def test_validate_json_plain():
    assert validate_json('{"mood": "спокойно", "intensity": 0.2}', SCHEMA)["mood"] == "спокойно"


def test_validate_json_from_markdown_fence():
    raw = '```json\n{"mood": "радость", "intensity": 0.8}\n```'
    assert validate_json(raw, SCHEMA)["intensity"] == 0.8


def test_validate_json_rejects_missing_field():
    with pytest.raises(LLMBadOutput):
        validate_json('{"mood": "скука"}', SCHEMA)


def test_validate_json_rejects_garbage():
    with pytest.raises(LLMBadOutput):
        validate_json("просто текст без json", SCHEMA)


async def test_json_schema_capability_enables_guided_structured_output():
    class CaptureClient(OpenAICompatClient):
        async def complete(self, messages, params=None):
            self.captured = params
            return '{"mood": "спокойно", "intensity": 0.2}'

    spec = ModelSpec("local", "id", "openai_chat", "zero_retention", "http://local", {"json_schema": True})
    client = CaptureClient(spec, "key")
    result = await client.structured([], SCHEMA, retries=0)
    assert result["mood"] == "спокойно"
    assert client.captured["response_format"]["type"] == "json_schema"
    assert client.captured["response_format"]["json_schema"]["schema"] == SCHEMA


async def test_without_json_schema_capability_response_format_is_removed():
    class CaptureClient(OpenAICompatClient):
        async def complete(self, messages, params=None):
            self.captured = params
            return '{"mood": "спокойно", "intensity": 0.2}'

    spec = ModelSpec("remote", "id", "openai_chat", "standard", "https://x", {})
    client = CaptureClient(spec, "key")
    await client.structured([], SCHEMA, {"response_format": {"type": "json_object"}}, retries=0)
    assert "response_format" not in client.captured


def test_spec_safety_flags():
    safe = ModelSpec("a", "id-a", "openai_chat", "zero_retention", "https://x", {})
    unsafe = ModelSpec("b", "id-b", "openai_chat", "standard", "https://x", {})
    assert safe.is_personal_safe is True
    assert unsafe.is_personal_safe is False


def test_personal_channels_follow_the_privacy_switch():
    """В личные каналы попадают только модели, разрешённые переключателем.

    Сейчас переключатель включён явно: NVIDIA записывает trial-запросы, и без
    него в личных каналах не осталось бы ни одной модели.
    """
    cfg = load_config(REPO_ROOT)
    chain = Router(cfg).chain("dialog", personal=True)
    assert chain
    assert cfg.models["privacy"]["allow_non_zero_retention"] is True
    assert chain[0].alias == "llm-minimax"


def test_privacy_switch_releases_free_providers():
    """С переключателем в личные каналы допускаются модели без zero-retention — но только явно."""
    import copy

    cfg = load_config(REPO_ROOT)
    models = copy.deepcopy(cfg.models)
    models.setdefault("privacy", {})["allow_non_zero_retention"] = True
    models["models"]["test-standard"] = {
        **models["models"]["llm-minimax"],
        "privacy": "standard",
    }
    models["roles"]["dialog"]["fallbacks"] = [
        "test-standard",
        *(models["roles"]["dialog"].get("fallbacks") or []),
    ]

    from companion.config import AppConfig

    loose = AppConfig(**{**cfg.__dict__, "models": models})
    aliases = [s.alias for s in Router(loose).chain("dialog", personal=True)]
    assert "test-standard" in aliases
    # А без переключателя та же модель в личный канал не попадает.
    strict = AppConfig(**{**cfg.__dict__, "models": {**models, "privacy": {"allow_non_zero_retention": False}}})
    try:
        strict_aliases = [s.alias for s in Router(strict).chain("dialog", personal=True)]
    except LLMError:
        # Строгий режим может не оставить ни одной модели: это и есть запрет.
        strict_aliases = []
    assert "test-standard" not in strict_aliases


def test_router_chain_includes_fallbacks():
    cfg = load_config(REPO_ROOT)
    chain = Router(cfg).chain("dialog", personal=True)
    assert len(chain) >= 2, "нужен каскад: одна модель не должна быть точкой отказа"


def test_router_skips_failed_probe():
    """Провалившаяся проба выкидывает модель из ротации."""
    from companion.llm.router import ProbeResult

    cfg = load_config(REPO_ROOT)
    spec = Router(cfg).spec_for("llm-minimax")
    router = Router(
        cfg, probes={"llm-minimax": ProbeResult(ok=False, details={"model_id": spec.id})}
    )
    chain = router.chain("dialog", personal=True)
    assert "llm-minimax" not in [s.alias for s in chain]
    assert chain  # остальные модели остались


def test_stale_probe_is_ignored():
    """Проба, сделанная до смены транспорта, не должна влиять на ротацию."""
    from companion.llm.router import ProbeResult

    cfg = load_config(REPO_ROOT)
    spec = Router(cfg).spec_for("llm-minimax")
    router = Router(
        cfg,
        probes={
            "llm-minimax": ProbeResult(
                ok=False, details={"model_id": spec.id, "transport": "transport-that-was-before"}
            )
        },
    )
    aliases = [s.alias for s in router.chain("dialog", personal=True)]
    assert "llm-minimax" in aliases


@pytest.mark.asyncio
async def test_stream_repeats_when_the_model_only_thought(monkeypatch):
    """Модель, съевшая ответ размышлениями, получает второй шанс с лимитом побольше.

    Без этого каскад считает модель сломанной и отвечает чужим голосом.
    """
    import httpx

    from companion.llm.client import OpenAICompatClient

    real_client = httpx.AsyncClient
    calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content))
        if len(calls) == 1:
            body = _sse([{"choices": [{"index": 0, "delta": {"reasoning_content": "думаю"}}]}])
        else:
            body = _sse([{"choices": [{"index": 0, "delta": {"content": "привет"}}]}])
        return httpx.Response(200, content=body.encode("utf-8"))

    def fake_client(**kwargs):
        return real_client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr("companion.llm.client.httpx.AsyncClient", fake_client)

    spec = ModelSpec("a", "id-a", "openai_chat", "zero_retention", "http://127.0.0.1:9/v1", {})
    client = OpenAICompatClient(spec, "key", timeout_ms=1000)
    pieces = [
        piece
        async for piece in client.stream_chat(
            [{"role": "user", "content": "привет"}], {"max_output_tokens": 400}
        )
    ]
    assert "".join(pieces) == "привет"
    assert len(calls) == 2
    # Лимит вырос втрое; шлюзу уходит одно имя — max_tokens.
    assert calls[1]["max_tokens"] == 1200
    assert "max_output_tokens" not in calls[1]


@pytest.mark.asyncio
async def test_stream_does_not_repeat_when_the_answer_came(monkeypatch):
    """Ответ пришёл с первого раза — второй запрос не делаем."""
    import httpx

    from companion.llm.client import OpenAICompatClient

    real_client = httpx.AsyncClient
    calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content))
        body = _sse(
            [
                {"choices": [{"index": 0, "delta": {"reasoning_content": "думаю"}}]},
                {"choices": [{"index": 0, "delta": {"content": "привет"}}]},
            ]
        )
        return httpx.Response(200, content=body.encode("utf-8"))

    def fake_client(**kwargs):
        return real_client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr("companion.llm.client.httpx.AsyncClient", fake_client)

    spec = ModelSpec("a", "id-a", "openai_chat", "zero_retention", "http://127.0.0.1:9/v1", {})
    client = OpenAICompatClient(spec, "key", timeout_ms=1000)
    pieces = [
        piece
        async for piece in client.stream_chat(
            [{"role": "user", "content": "привет"}], {"max_output_tokens": 400}
        )
    ]
    assert "".join(pieces) == "привет"
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_stream_error_says_what_went_wrong(monkeypatch):
    """Ошибка в потоке — это понятная ошибка, а не падение внутри httpx.

    Тело потока не прочитано, и обращение к .text без aread() падало с
    httpx.ResponseNotRead: причина терялась, а ход диалога обрывался.
    """
    import httpx

    from companion.llm.client import LLMError, OpenAICompatClient

    real_client = httpx.AsyncClient

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, content=b'{"error": "context too long"}')

    def fake_client(**kwargs):
        return real_client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr("companion.llm.client.httpx.AsyncClient", fake_client)

    spec = ModelSpec("a", "id-a", "openai_chat", "zero_retention", "http://127.0.0.1:9/v1", {})
    client = OpenAICompatClient(spec, "key", timeout_ms=1000)
    with pytest.raises(LLMError) as excinfo:
        async for _ in client.stream_chat([{"role": "user", "content": "привет"}]):
            pass
    assert "400" in str(excinfo.value)
    assert "context too long" in str(excinfo.value)


@pytest.mark.asyncio
async def test_timeout_is_a_readable_model_failure(monkeypatch):
    """Таймаут сети — это отказ модели, а не падение программы.

    httpx на таймауте отдаёт исключение с пустым текстом, и оно не является
    OSError: без обёртки каскад обрывался на первой модели, запасные модели
    не пробовались, а в лог попадала пустая строка вместо причины.
    """
    import httpx

    from companion.llm.client import LLMUnavailable, OpenAICompatClient

    real_client = httpx.AsyncClient

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("нет ответа", request=request)

    def fake_client(**kwargs):
        return real_client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr("companion.llm.client.httpx.AsyncClient", fake_client)

    spec = ModelSpec("a", "id-a", "openai_chat", "zero_retention", "http://127.0.0.1:9/v1", {})
    client = OpenAICompatClient(spec, "key", timeout_ms=1000)
    with pytest.raises(LLMUnavailable) as excinfo:
        await client.complete([{"role": "user", "content": "привет"}])
    assert "не ответила вовремя" in str(excinfo.value)


def test_free_usage_limit_is_not_a_plain_rate_limit():
    """Free-limit и обычный 429 — разные вещи: в логах это должно быть видно."""
    from companion.llm.client import is_quota_message

    assert is_quota_message("provider.free-limit: Free usage limit reached")
    assert is_quota_message("Free usage limit reached. Subscribe to OpenCode Go")
    assert is_quota_message(
        '{"type":"error","error":{"type":"free_usage_limit_error",'
        '"message":"all free models are rate-limited"}}'
    )
    assert not is_quota_message("429 Too Many Requests")
    assert not is_quota_message("rate limit exceeded")


@pytest.mark.asyncio
async def test_free_limit_body_is_kept_for_diagnostics(monkeypatch):
    """Тело 429 не теряется: по нему видно, что именно кончилось."""
    import httpx

    from companion.llm.client import LLMQuotaExceeded, OpenAICompatClient

    real_client = httpx.AsyncClient

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            content=json.dumps(
                {
                    "error": {
                        "type": "provider.free-limit",
                        "message": "Free usage limit reached",
                    }
                }
            ).encode(),
        )

    def fake_client(**kwargs):
        return real_client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr("companion.llm.client.httpx.AsyncClient", fake_client)

    spec = ModelSpec("a", "id-a", "openai_chat", "zero_retention", "http://127.0.0.1:9/v1", {})
    client = OpenAICompatClient(spec, "key", timeout_ms=1000)
    with pytest.raises(LLMQuotaExceeded) as excinfo:
        await client.complete([{"role": "user", "content": "привет"}])
    assert "Free usage limit reached" in str(excinfo.value)


@pytest.mark.asyncio
async def test_generic_429_is_not_mistaken_for_exhausted_quota(monkeypatch):
    """Обычный rate limit не должен выглядеть как исчерпанная квота."""
    import httpx

    from companion.llm.client import LLMQuotaExceeded, LLMUnavailable, OpenAICompatClient

    real_client = httpx.AsyncClient

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, content=b"Too Many Requests")

    def fake_client(**kwargs):
        return real_client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr("companion.llm.client.httpx.AsyncClient", fake_client)

    spec = ModelSpec("a", "id-a", "openai_chat", "zero_retention", "http://127.0.0.1:9/v1", {})
    client = OpenAICompatClient(spec, "key", timeout_ms=1000)
    with pytest.raises(LLMUnavailable) as excinfo:
        await client.complete([{"role": "user", "content": "привет"}])
    assert not isinstance(excinfo.value, LLMQuotaExceeded)
    assert "Too Many Requests" in str(excinfo.value)


@pytest.mark.asyncio
async def test_timeout_does_not_break_the_cascade(monkeypatch):
    """Зависшая модель не должна обрывать каскад: следующая модель отвечает.

    Раньше таймаут первой модели ронял весь вызов, и зрение переставало
    работать вовсе, хотя запасные модели были на месте.
    """
    import httpx

    cfg = load_config(REPO_ROOT)
    router = Router(cfg)

    real_client = httpx.AsyncClient

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        if payload.get("model") == "id-a":
            # Первая модель приняла запрос и замолчала.
            raise httpx.ReadTimeout("нет ответа", request=request)
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "описание кадра"}}]}
        )

    def fake_client(**kwargs):
        return real_client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr("companion.llm.client.httpx.AsyncClient", fake_client)

    specs = [
        ModelSpec(
            "a", "id-a", "openai_chat", "zero_retention", "http://127.0.0.1:9/v1", {},
            api_key_default="test-key",
        ),
        ModelSpec(
            "b", "id-b", "openai_chat", "zero_retention", "http://127.0.0.1:9/v1", {},
            api_key_default="test-key",
        ),
    ]
    monkeypatch.setattr(router, "chain", lambda role, personal=True: specs)

    text = await router.complete("dialog", [{"role": "user", "content": "привет"}])
    assert text == "описание кадра"


@pytest.mark.asyncio
async def test_a_model_without_a_key_does_not_break_the_cascade(monkeypatch):
    """Модель без ключа — просто не годится: следующая должна ответить.

    Ключ берётся до try, и отсутствующая переменная обрывала всю цепочку:
    запасные модели не пробовались никогда.
    """
    cfg = load_config(REPO_ROOT)
    router = Router(cfg)

    class Working:
        async def complete(self, messages, params=None):
            return "ответ запасной модели"

    specs = [
        ModelSpec(
            "a", "id-a", "openai_chat", "zero_retention", "http://127.0.0.1:9/v1", {},
            api_key_env="ТОЧНО_НЕТ_ТАКОЙ_ПЕРЕМЕННОЙ",
        ),
        ModelSpec(
            "b", "id-b", "openai_chat", "zero_retention", "http://127.0.0.1:9/v1", {},
            api_key_default="test-key",
        ),
    ]
    monkeypatch.setattr(router, "chain", lambda role, personal=True: specs)
    monkeypatch.setattr(
        "companion.llm.router.build_client",
        lambda spec, key, timeout: Working() if spec.alias == "b" else None,
    )

    text = await router.complete("dialog", [{"role": "user", "content": "привет"}])
    assert text == "ответ запасной модели"


@pytest.mark.asyncio
async def test_a_reply_that_is_not_json_is_a_model_failure(monkeypatch):
    """Ответ без JSON — отказ модели, а не падение программы.

    Раньше JSONDecodeError вылетал из клиента и обрывал каскад целиком.
    """
    import httpx

    from companion.llm.client import LLMError

    real_client = httpx.AsyncClient

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content="не json вовсе".encode())

    def fake_client(**kwargs):
        return real_client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr("companion.llm.client.httpx.AsyncClient", fake_client)

    spec = ModelSpec("a", "id-a", "openai_chat", "zero_retention", "http://127.0.0.1:9/v1", {})
    client = OpenAICompatClient(spec, "key", timeout_ms=1000)
    with pytest.raises(LLMError):
        await client.complete([{"role": "user", "content": "привет"}])


def test_the_hourly_budget_resets_every_hour():
    """Часовой лимит — это лимит на час, а не на сутки.

    Раньше счётчик сбрасывался только при смене даты: к вечеру «лимит на
    час» исчерпывался и она переставала отвечать до полуночи.
    """
    from companion.llm.router import Usage

    usage = Usage()
    usage.reset_if_needed()
    usage.bump("dialog")
    usage.bump("dialog")
    usage.reset_if_needed()
    assert usage.hourly("dialog") == 2
    # Смена часа — счётчик чист, сутки помнят.
    usage.hour["_hour"] = "2000-01-01T00"
    usage.reset_if_needed()
    assert usage.hourly("dialog") == 0
    assert usage.daily("dialog") == 2
    # Смена суток — чист и тот, и другой.
    usage.day["_day"] = "2000-01-01"
    usage.reset_if_needed()
    assert usage.hourly("dialog") == 0
    assert usage.daily("dialog") == 0


def test_an_old_probe_verdict_is_not_trusted_forever():
    """Вердикт пры старый — модели больше не доверяют.

    Раньше срок жизни пробы не применялся вовсе: сломанная модель могла
    выпасть из ротации навсегда.
    """
    from datetime import UTC, datetime, timedelta

    from companion.llm.router import ProbeResult

    cfg = load_config(REPO_ROOT)
    router = Router(cfg)
    spec = router.spec_for("llm-minimax")
    fresh = ProbeResult(
        ok=False,
        probed_at=datetime.now(UTC).isoformat(timespec="seconds"),
        details={"model_id": spec.id},
    )
    stale = ProbeResult(
        ok=False,
        probed_at=(datetime.now(UTC) - timedelta(days=30)).isoformat(timespec="seconds"),
        details={"model_id": spec.id},
    )
    assert router._probe_is_current(fresh, spec) is True
    # Старый вердикт забыт: модель снова в ротации, пока её не перепроверили.
    assert router._probe_is_current(stale, spec) is False
    # Свежий вердикт «не прошла» — модель из ротации выпадает.
    router.probes = {"llm-minimax": fresh}
    assert "llm-minimax" not in [s.alias for s in router.chain("dialog", personal=False)]
    # Забытый вердикт её возвращает.
    router.probes = {"llm-minimax": stale}
    assert "llm-minimax" in [s.alias for s in router.chain("dialog", personal=False)]
