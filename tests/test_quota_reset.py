"""Сброс бесплатной квоты: внешний инструмент, но под нашим контролем."""

from __future__ import annotations

import asyncio
import hashlib
import sys
from contextlib import suppress
from pathlib import Path

import pytest

from companion.config import QuotaResetConfig, load_config
from companion.llm.client import LLMQuotaExceeded, LLMUnavailable
from companion.llm.quota_reset import QuotaResetService
from companion.llm.router import Router


def _python_hash() -> str:
    return hashlib.sha256(Path(sys.executable).read_bytes()).hexdigest()


def _config(tmp_path: Path, **overrides) -> QuotaResetConfig:
    values = {
        "enabled": True,
        "executable": str(Path(sys.executable)),
        "args": ("-c", "raise SystemExit(0)"),
        "sha256": _python_hash(),
        "timeout_seconds": 10.0,
        "cooldown_seconds": 0.0,
        "max_runs_per_hour": 3,
        "failure_markers": ("[ERROR]",),
        "extra_path": "",
        "sync_url": "",
        "sync_timeout_seconds": 10.0,
        "sync_attempts": 1,
        "sync_retry_seconds": 0.0,
    }
    values.update(overrides)
    return QuotaResetConfig(**values)


def test_quota_reset_section_is_in_config():
    cfg = load_config()
    reset = cfg.llm.quota_reset
    assert reset.enabled is True
    assert reset.executable == "tools/oplire/oplire-v2.6.0.exe"
    assert reset.args == ("reset",)
    assert reset.sha256.startswith("1135C52A")
    assert "[ERROR]" in reset.failure_markers
    assert reset.extra_path.endswith("Cloudflare WARP")
    assert reset.sync_url.endswith("/api/sync")
    assert reset.sync_attempts == 3


@pytest.mark.asyncio()
async def test_disabled_reset_does_nothing(tmp_path):
    service = QuotaResetService(_config(tmp_path, enabled=False), tmp_path)
    assert await service.reset() is False
    result = await service.reset_manual()
    assert result["ok"] is False
    assert "выключен" in str(result["reason"])


@pytest.mark.asyncio()
async def test_manual_reset_reports_success_and_cooldown(tmp_path):
    """Кнопка получает понятный ответ и не может обойти паузу."""
    service = QuotaResetService(_config(tmp_path, cooldown_seconds=3600.0), tmp_path)
    first = await service.reset_manual()
    assert first["ok"] is True
    assert first["status"]["cooldown_remaining"] > 0
    second = await service.reset_manual()
    assert second["ok"] is True
    assert second["already"] is True
    assert service.status()["runs_last_hour"] == 1


@pytest.mark.asyncio()
async def test_manual_reset_reports_failure_reason(tmp_path):
    service = QuotaResetService(
        _config(tmp_path, args=("-c", "print('[ERROR] WARP is not installed')")),
        tmp_path,
    )
    result = await service.reset_manual()
    assert result["ok"] is False
    assert result["reason"] == "tool reported error"
    assert result["status"]["last_error"] == "tool reported error"


@pytest.mark.asyncio()
async def test_wrong_hash_is_refused(tmp_path):
    service = QuotaResetService(_config(tmp_path, sha256="0" * 64), tmp_path)
    assert await service.reset() is False


@pytest.mark.asyncio()
async def test_successful_reset_runs_the_fixed_command(tmp_path):
    service = QuotaResetService(_config(tmp_path), tmp_path)
    assert await service.reset() is True
    assert service.status()["runs_last_hour"] == 1


@pytest.mark.asyncio()
async def test_tool_error_is_not_reported_as_success(tmp_path):
    """oplire возвращает 0 при «WARP is not installed» — это не успех."""
    service = QuotaResetService(
        _config(
            tmp_path,
            args=("-c", "print('[ERROR] WARP is not installed')"),
        ),
        tmp_path,
    )
    assert await service.reset() is False
    assert service.status()["last_error"]


@pytest.mark.asyncio()
async def test_recent_success_is_reused_without_second_run(tmp_path):
    """Второй ход, ждавший сброс, не должен запускать инструмент ещё раз."""
    service = QuotaResetService(_config(tmp_path, cooldown_seconds=3600.0), tmp_path)
    assert await service.reset() is True
    assert await service.reset() is True
    assert service.status()["runs_last_hour"] == 1


@pytest.mark.asyncio()
async def test_cooldown_blocks_repeated_failed_run(tmp_path):
    service = QuotaResetService(
        _config(
            tmp_path,
            cooldown_seconds=3600.0,
            args=("-c", "print('[ERROR] WARP is not installed')"),
        ),
        tmp_path,
    )
    assert await service.reset() is False
    assert await service.reset() is False


@pytest.mark.asyncio()
async def test_hourly_limit_blocks_extra_failed_runs(tmp_path):
    service = QuotaResetService(
        _config(
            tmp_path,
            cooldown_seconds=0.0,
            max_runs_per_hour=1,
            args=("-c", "print('[ERROR] WARP is not installed')"),
        ),
        tmp_path,
    )
    assert await service.reset() is False
    assert await service.reset() is False


async def _one_shot_server(body: bytes):
    async def handle(reader, writer):
        with suppress(Exception):
            await reader.read(4096)
            writer.write(
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: application/json\r\n"
                + f"Content-Length: {len(body)}\r\n".encode()
                + b"Connection: close\r\n\r\n"
                + body
            )
            await writer.drain()
            writer.close()
            await writer.wait_closed()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    return server, port


@pytest.mark.asyncio()
async def test_reset_syncs_models_after_ip_change(tmp_path):
    server, port = await _one_shot_server(b'{"ok": true}')
    try:
        service = QuotaResetService(
            _config(tmp_path, sync_url=f"http://127.0.0.1:{port}/api/sync"),
            tmp_path,
        )
        assert await service.reset() is True
    finally:
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio()
async def test_reset_fails_when_zen_proxy_sync_fails(tmp_path):
    server, port = await _one_shot_server(b'{"ok": false}')
    try:
        service = QuotaResetService(
            _config(tmp_path, sync_url=f"http://127.0.0.1:{port}/api/sync"),
            tmp_path,
        )
        assert await service.reset() is False
        assert service.status()["last_error"] == "model sync not ok"
    finally:
        server.close()
        await server.wait_closed()


class _FakeReset:
    def __init__(self) -> None:
        self.calls = 0
        self.state = {"reset": False}

    async def reset(self, reason: str = "free-limit") -> bool:
        self.calls += 1
        self.state["reset"] = True
        return True


class _QuotaClient:
    def __init__(self, spec, state) -> None:
        self.spec = spec
        self.state = state

    async def complete(self, messages, params=None):  # noqa: ANN001, ARG002
        if not self.state["reset"]:
            raise LLMQuotaExceeded("provider.free-limit: Free usage limit reached")
        return f"ok:{self.spec.alias}"

    async def stream_chat(self, messages, params=None):  # noqa: ANN001, ARG002
        if not self.state["reset"]:
            raise LLMQuotaExceeded("provider.free-limit: Free usage limit reached")
        yield f"ok:{self.spec.alias}"


def _wire_quota_clients(monkeypatch, reset: _FakeReset) -> None:
    def build(spec, key, timeout):  # noqa: ANN001, ARG001
        return _QuotaClient(spec, reset.state)

    monkeypatch.setattr("companion.llm.router.build_client", build)


@pytest.mark.asyncio()
async def test_router_resets_and_retries_complete(monkeypatch):
    cfg = load_config()
    reset = _FakeReset()
    _wire_quota_clients(monkeypatch, reset)
    router = Router(cfg, quota_reset=reset)

    result = await router.complete("dialog", [{"role": "user", "content": "привет"}])

    assert result.startswith("ok:")
    assert reset.calls == 1


@pytest.mark.asyncio()
async def test_router_resets_and_retries_stream(monkeypatch):
    cfg = load_config()
    reset = _FakeReset()
    _wire_quota_clients(monkeypatch, reset)
    router = Router(cfg, quota_reset=reset)

    chunks = [
        chunk
        async for chunk in router.stream("dialog", [{"role": "user", "content": "привет"}])
    ]

    assert chunks and chunks[0].startswith("ok:")
    assert reset.calls == 1


@pytest.mark.asyncio()
async def test_complete_alias_resets_and_retries(monkeypatch):
    cfg = load_config()
    reset = _FakeReset()
    _wire_quota_clients(monkeypatch, reset)
    router = Router(cfg, quota_reset=reset)

    result = await router.complete_alias(
        "zen-deepseek", [{"role": "user", "content": "привет"}]
    )

    assert result.startswith("ok:")
    assert reset.calls == 1


class _DeadClient:
    async def complete(self, messages, params=None):  # noqa: ANN001, ARG002
        raise LLMUnavailable("timed out")

    async def stream_chat(self, messages, params=None):  # noqa: ANN001, ARG002
        raise LLMUnavailable("timed out")
        yield ""  # pragma: no cover


@pytest.mark.asyncio()
async def test_router_does_not_reset_on_ordinary_failure(monkeypatch):
    cfg = load_config()
    reset = _FakeReset()

    def build(spec, key, timeout):  # noqa: ANN001, ARG001
        return _DeadClient()

    monkeypatch.setattr("companion.llm.router.build_client", build)
    router = Router(cfg, quota_reset=reset)

    with pytest.raises(LLMUnavailable):
        await router.complete("dialog", [{"role": "user", "content": "привет"}])

    assert reset.calls == 0
