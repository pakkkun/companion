"""Проверки LLM-слоя без обращения к сети."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from companion.config import load_config
from companion.llm.client import LLMBadOutput, ModelSpec, validate_json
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


def test_spec_safety_flags():
    safe = ModelSpec("a", "id-a", "openai_chat", "zero_retention", "https://x", {})
    unsafe = ModelSpec("b", "id-b", "openai_chat", "standard", "https://x", {})
    assert safe.is_personal_safe is True
    assert unsafe.is_personal_safe is False


def test_router_skips_non_zero_retention_for_personal_channels():
    """Личные каналы не должны попадать на модели без zero-retention, пока
    пользователь не включил явный переключатель privacy.allow_non_zero_retention."""
    cfg = load_config(REPO_ROOT)
    chain = Router(cfg).chain("dialog", personal=True)
    assert all(spec.is_personal_safe for spec in chain)
    assert chain[0].alias == "zen-minimax"


def test_privacy_switch_releases_free_providers():
    """С переключателем в личные каналы допускаются Gemini/Groq — но только явно."""
    import copy

    cfg = load_config(REPO_ROOT)
    models = copy.deepcopy(cfg.models)
    models.setdefault("privacy", {})["allow_non_zero_retention"] = True

    from companion.config import AppConfig

    loose = AppConfig(**{**cfg.__dict__, "models": models})
    aliases = [s.alias for s in Router(loose).chain("dialog", personal=True)]
    assert "minimax-m3.1-flash" in aliases
    assert any(a in aliases for a in ("gemini-flash", "groq-fast"))


def test_router_chain_includes_fallbacks():
    cfg = load_config(REPO_ROOT)
    chain = Router(cfg).chain("dialog", personal=True)
    assert len(chain) >= 2, "нужен каскад: одна модель не должна быть точкой отказа"


def test_router_skips_failed_probe():
    """Провалившаяся проба выкидывает модель из ротации."""
    from companion.llm.router import ProbeResult

    cfg = load_config(REPO_ROOT)
    router = Router(
        cfg, probes={"minimax-m3.1-flash": ProbeResult(ok=False, details={"model_id": "minimax-m3.1-flash-free"})}
    )
    chain = router.chain("dialog", personal=True)
    assert "minimax-m3.1-flash" not in [s.alias for s in chain]
    assert chain  # остальные модели остались


def test_stale_probe_is_ignored():
    """Проба, сделанная до смены транспорта, не должна влиять на ротацию."""
    from companion.llm.router import ProbeResult

    cfg = load_config(REPO_ROOT)
    router = Router(
        cfg,
        probes={
            "minimax-m3.1-flash": ProbeResult(
                ok=False, details={"model_id": "minimax-m3.1-flash-free", "transport": "http"}
            )
        },
    )
    aliases = [s.alias for s in router.chain("dialog", personal=True)]
    assert "minimax-m3.1-flash" in aliases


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
    # Лимит вырос втрое и в обоих именах: иначе модель снова не уложится.
    assert calls[1]["max_tokens"] == 1200
    assert calls[1]["max_output_tokens"] == 1200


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
