"""Остановка и перезапуск сервиса: одна честная процедура вместо `os._exit`.

Раньше выход делался прямо из обработчика запроса: живые части (браузер
Discord, HTTP-клиент, OCR, CLIP) оставались в системе, а перезапуск сначала
поднимал новый процесс — пока старый ещё держал порт. Теперь части гасятся по
очереди с пределом времени на каждую, а новый процесс поднимается после того,
как старый отпустил порт.
"""

from __future__ import annotations

import asyncio
import socket
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from companion.config import load_config
from companion.service import (
    EXIT_RESTART,
    EXIT_STOP,
    port_is_free,
    request_exit,
    reset_exit_mode,
    server_running,
    set_server,
    shutdown_all,
    spawn_service,
    wait_for_free_port,
)
from companion.web.server import create_app

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def clean_exit_state():
    """Просьба о выходе — общее состояние процесса: между тестами её сбрасываем."""
    reset_exit_mode()
    set_server(None)
    yield
    reset_exit_mode()
    set_server(None)


@pytest.fixture()
def cfg():
    return load_config(REPO_ROOT)


def test_banner_print_survives_a_service_without_console(monkeypatch):
    """Под `pythonw.exe` без перенаправления вывода `sys.stdout` — это `None`.

    Обычный `print` на баннере роняет сервис сразу после старта: процесс
    доходит до первой строки объявления и тихо умирает.
    """
    from companion.__main__ import _say

    monkeypatch.setattr("companion.__main__.sys.stdout", None)
    _say("Companion v0.1.0: http://127.0.0.1:8770")


def test_service_gets_streams_when_there_are_none(monkeypatch):
    """Без стандартных потоков uvicorn не настраивает логи и сервис не встаёт.

    `pythonw.exe` без перенаправления вывода — именно такой случай: потоков
    нет вовсе, а uvicorn зовёт `sys.stdout.isatty()`.
    """
    from companion.__main__ import _ensure_streams

    monkeypatch.setattr("companion.__main__.sys.stdout", None)
    monkeypatch.setattr("companion.__main__.sys.stderr", None)
    _ensure_streams()
    assert sys.stdout is not None
    assert sys.stderr is not None
    sys.stdout.write("")
    sys.stderr.write("")


class _Part:
    """Живая часть сервиса: remembers, что её остановили."""

    def __init__(self, order: list[str], name: str, *, fail: bool = False) -> None:
        self.order = order
        self.name = name
        self.fail = fail

    async def stop(self) -> None:
        if self.fail:
            raise RuntimeError("не останавливается")
        self.order.append(self.name)


def _state(order: list[str], **parts) -> dict:
    state: dict = {}
    for name, part in parts.items():
        state[name] = part
    state["conn"] = _Conn(order)
    return state


class _Conn:
    """Соединение с базой: закрытие — это тоже шаг остановки."""

    def __init__(self, order: list[str]) -> None:
        self.order = order

    def close(self) -> None:
        self.order.append("база")


async def test_shutdown_stops_every_part():
    """Останавливаются все части: Discord, автономия, OCR, CLIP и база."""
    order: list[str] = []
    state = _state(
        order,
        discord=_Part(order, "Discord"),
        autonomy=_Part(order, "автономия"),
    )

    stopped = await shutdown_all(state, total_timeout_s=5.0, step_timeout_s=1.0)

    assert "Discord" in stopped
    assert "автономия" in stopped
    assert "база" in stopped
    assert order[-1] == "база"


async def test_shutdown_survives_a_hanging_part():
    """Зависшая часть не мешает остановить остальные.

    Иначе одно зависшее окно браузера оставляло бы сервис живым навсегда.
    """
    order: list[str] = []

    class _Stuck:
        async def stop(self) -> None:
            await asyncio.sleep(30)

    state = _state(order, autonomy=_Stuck())

    stopped = await shutdown_all(state, total_timeout_s=5.0, step_timeout_s=0.2)

    assert "автономия" not in stopped
    assert "база" in stopped


async def test_shutdown_survives_a_broken_part():
    """Часть, которая падает при остановке, не роняет всю остановку."""
    order: list[str] = []
    state = _state(
        order,
        discord=_Part(order, "Discord", fail=True),
        autonomy=_Part(order, "автономия"),
    )

    stopped = await shutdown_all(state, total_timeout_s=5.0, step_timeout_s=1.0)

    assert "Discord" not in stopped
    assert "автономия" in stopped
    assert "база" in stopped


async def test_shutdown_closes_the_database_even_if_nothing_else_exists():
    """База закрывается всегда: несохранённое не должно теряться."""
    order: list[str] = []
    state = {"conn": _Conn(order)}

    stopped = await shutdown_all(state, total_timeout_s=5.0, step_timeout_s=1.0)

    assert "база" in stopped
    assert order == ["база"]
    assert state["conn"] is None


def test_request_exit_keeps_the_first_mode():
    """Первый запрос решает: «стоп» не превращается в «перезапуск»."""
    assert request_exit(EXIT_STOP) == EXIT_STOP
    assert request_exit(EXIT_RESTART) == EXIT_STOP
    reset_exit_mode()
    assert request_exit(EXIT_RESTART) == EXIT_RESTART


def test_request_exit_stops_the_running_server():
    """Сервер получает команду выйти, а не убивается на месте."""
    class _Server:
        should_exit = False

    server = _Server()
    set_server(server)
    assert server_running()

    request_exit(EXIT_STOP)

    assert server.should_exit is True


def test_no_watchdog_without_a_running_server():
    """Без сервера выход не просят: страховка не должна стрелять в тестах."""
    assert server_running() is False
    request_exit(EXIT_STOP, 60.0)
    # Просьба просто записана, никто не выходит.
    assert request_exit(EXIT_STOP) == EXIT_STOP


def test_spawn_service_uses_pythonw(monkeypatch, tmp_path):
    """Новый процесс поднимается скрыто: без окна консоли."""
    calls: list[dict] = []

    def fake_popen(cmd, **kwargs):  # noqa: ANN001, ANN202
        calls.append({"cmd": list(cmd), **kwargs})
        return object()

    monkeypatch.setattr("companion.service.subprocess.Popen", fake_popen)

    assert spawn_service(tmp_path) is True
    assert calls
    cmd = calls[0]["cmd"]
    assert cmd[0].lower().endswith("pythonw.exe")
    assert cmd[1:] == ["-m", "companion", "serve"]
    assert calls[0]["cwd"] == str(tmp_path)


def test_spawn_service_reports_a_failure(monkeypatch, tmp_path):
    """Не удалось поднять процесс — об этом честно говорят."""

    def fake_popen(cmd, **kwargs):  # noqa: ANN001, ANN202
        raise OSError("нет такого файла")

    monkeypatch.setattr("companion.service.subprocess.Popen", fake_popen)

    assert spawn_service(tmp_path) is False


def test_port_is_free_sees_a_busy_port():
    """Занятый порт виден: значит, второй сервис на нём не поднимется."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        port = sock.getsockname()[1]
        assert port_is_free("127.0.0.1", port) is False
    assert port_is_free("127.0.0.1", port) is True


def test_wait_for_free_port_gives_up_on_a_busy_port(monkeypatch):
    """Порт не освободился — ждать бессмысленно, об этом честно говорим."""
    monkeypatch.setattr("companion.service.port_is_free", lambda host, port: False)

    assert wait_for_free_port("127.0.0.1", 8770, 0.1) is False


def test_wait_for_free_port_returns_when_the_port_is_free(monkeypatch):
    """Порт освободился — можно поднимать новый процесс."""
    monkeypatch.setattr("companion.service.port_is_free", lambda host, port: True)

    assert wait_for_free_port("127.0.0.1", 8770, 0.1) is True


# --- эндпоинты -----------------------------------------------------------------


def _client(cfg) -> TestClient:
    """Клиент без lifespan: полный старт поднимает автономию и браузер Discord."""
    return TestClient(create_app(cfg))


def test_stop_endpoint_asks_the_service_to_exit(cfg):
    """Кнопка «остановить» просит сервис выйти, а не убивает его изнутри."""
    client = _client(cfg)

    payload = client.post("/api/service/stop").json()

    assert payload["ok"] is True
    assert payload["mode"] == EXIT_STOP


def test_restart_endpoint_asks_for_a_restart(cfg):
    """Перезапуск помечен как перезапуск: так его и поднимет новый процесс."""
    client = _client(cfg)

    payload = client.post("/api/service/restart").json()

    assert payload["ok"] is True
    assert payload["mode"] == EXIT_RESTART


def test_status_shows_that_the_exit_is_pending(cfg):
    """Панель видит, что сервис уже договаривает об остановке."""
    client = _client(cfg)

    assert client.get("/api/service/status").json()["exit_pending"] == ""
    client.post("/api/service/stop")
    assert client.get("/api/service/status").json()["exit_pending"] == EXIT_STOP
