"""Жизненный цикл сервиса: остановка, перезапуск, выход.

Сервис — это не один процесс, а много живых частей: окно браузера Discord,
HTTP-клиент Discord, работник OCR, модель CLIP, автономия, соединение с БД.
Раньше выход делался через `os._exit(0)` прямо из обработчика запроса: все эти
части оставались в системе живыми, а перезапуск сначала поднимал новый
процесс (старый ещё держал порт) и только потом пытался завершиться — из-за
этого в системе оставался второй процесс сервиса.

Теперь выход один и он честный:

* части гасятся по очереди, у каждой свой предел времени — зависший браузер
  не должен помешать закрыть базу;
* новый процесс поднимается только после того, как старый отпустил порт;
* если гашение всё-таки зависло, страховочный таймер выходит принудительно.

Модуль не знает про FastAPI и про веб: он только гасит части и хранит просьбу
«остановиться» / «перезапуститься».
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

# Режимы выхода: просто остановиться или остановиться и поднять заново.
EXIT_STOP = "stop"
EXIT_RESTART = "restart"

_lock = threading.Lock()
_exit_mode: str | None = None
_server: Any = None
_watchdog: threading.Timer | None = None


def request_exit(mode: str, watchdog_timeout_s: float = 0.0) -> str:
    """Попросить сервис завершиться. Возвращает принятый режим.

    Повторный запрос ничего не меняет: первый решил, что именно делать.
    Если сервер запущен и задан предел страховки, включается таймер — на
    случай, если гашение зависнет.
    """
    global _exit_mode
    with _lock:
        if _exit_mode is None:
            _exit_mode = mode
        chosen = _exit_mode
    server = _server
    if server is not None:
        try:
            # uvicorn посмотрит на флаг после того, как отдаст ответ.
            server.should_exit = True
        except Exception as exc:  # noqa: BLE001 - сервер мог уже уйти
            log.info("Сервер не принял просьбу о выходе: %s", exc)
        if watchdog_timeout_s > 0:
            arm_watchdog(watchdog_timeout_s)
    return chosen


def server_running() -> bool:
    """Запущен ли сервер: без него просьба о выходе ничего не делает."""
    with _lock:
        return _server is not None


def exit_mode() -> str | None:
    """Какой режим выхода запрошен (или None — выхода не просили)."""
    with _lock:
        return _exit_mode


def reset_exit_mode() -> None:
    """Сбросить просьбу о выходе. Для тестов и повторного запуска."""
    global _exit_mode
    with _lock:
        _exit_mode = None


def set_server(server: Any) -> None:
    """Запомнить запущенный сервер: к нему обращается request_exit."""
    global _server
    with _lock:
        _server = server


def arm_watchdog(timeout_s: float) -> None:
    """Страховка на случай, если гашение зависло.

    Таймер отдельным потоком: он сработает даже тогда, когда цикл событий
    занят и не может выполнить задачу.
    """
    global _watchdog
    cancel_watchdog()
    timer = threading.Timer(max(1.0, float(timeout_s)), _force_exit)
    timer.daemon = True
    with _lock:
        _watchdog = timer
    timer.start()


def cancel_watchdog() -> None:
    """Отменить страховку: гашение прошло штатно."""
    global _watchdog
    with _lock:
        timer = _watchdog
        _watchdog = None
    if timer is not None:
        timer.cancel()


def _force_exit() -> None:
    log.warning("Гашение не уложилось в время — выхожу принудительно")
    os._exit(0)


async def shutdown_all(
    state: dict[str, Any],
    *,
    total_timeout_s: float,
    step_timeout_s: float,
) -> list[str]:
    """Гасить живые части сервиса по очереди. Возвращает список остановленных.

    Порядок важен: сначала то, что может что-то писать (Discord, автономия),
    потом тяжёлое (браузер, CLIP), и только потом база — чтобы последние
    изменения успели записаться.
    """
    done: list[str] = []
    deadline = time.monotonic() + max(0.0, float(total_timeout_s))
    step_limit = max(0.1, float(step_timeout_s))

    async def step(name: str, action: Any) -> None:
        remaining = deadline - time.monotonic()
        limit = max(0.1, min(step_limit, remaining)) if remaining > 0 else 0.1
        try:
            result = action()
            if asyncio.iscoroutine(result):
                await asyncio.wait_for(result, timeout=limit)
            done.append(name)
        except TimeoutError:
            log.warning("%s: не остановился за %s с — иду дальше", name, limit)
        except Exception as exc:  # noqa: BLE001 - остановка не должна падать
            log.info("%s: не остановился: %s", name, exc)

    background = state.get("background")
    if background:
        async def _cancel_background() -> None:
            tasks = list(background)
            for task in tasks:
                task.cancel()
            for task in tasks:
                # Отменённая задача может кинуть что угодно: при остановке
                # это не повод падать, поэтому глушим и отмену, и ошибку.
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task

        await step("фоновые задачи", _cancel_background)

    discord = state.get("discord")
    if discord is not None:
        await step("Discord", discord.stop)

    autonomy = state.get("autonomy")
    if autonomy is not None:
        await step("автономия", autonomy.stop)

    async def _stop_ocr() -> None:
        from .machine.screen import stop_ocr_worker

        stop_ocr_worker()

    await step("OCR", _stop_ocr)

    async def _unload_clip() -> None:
        from .memory import clip

        await asyncio.to_thread(clip.unload)

    await step("CLIP", _unload_clip)

    conn = state.get("conn")
    if conn is not None:
        await step("база", conn.close)

    state["conn"] = None
    return done


def pythonw_executable(root: Path) -> Path:
    """Путь к pythonw.exe: без окна консоли."""
    candidate = Path(sys.executable).with_name("pythonw.exe")
    if candidate.exists():
        return candidate
    fallback = root / ".venv" / "Scripts" / "pythonw.exe"
    return fallback


def spawn_service(root: Path) -> bool:
    """Поднять новый процесс сервиса скрыто. True — процесс запущен."""
    exe = pythonw_executable(root)
    cmd = [str(exe), "-m", "companion", "serve"]
    flags = 0
    if os.name == "nt":
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(
            subprocess, "CREATE_NEW_PROCESS_GROUP", 0
        )
    try:
        subprocess.Popen(  # разовый запуск, не в цикле
            cmd,
            cwd=str(root),
            creationflags=flags,
            close_fds=True,
        )
    except Exception as exc:  # noqa: BLE001 - сервис должен сообщить об отказе
        log.warning("Новый процесс сервиса не запустился: %s", exc)
        return False
    log.info("Новый процесс сервиса запущен: %s", " ".join(cmd))
    return True


def port_is_free(host: str, port: int) -> bool:
    """Свободен ли порт: можно ли занять его прямо сейчас.

    Проверяем соединением, а не попыткой занять порт: на Windows сокет с
    SO_REUSEADDR успечно занимает порт, который уже слушает другой процесс,
    и такая проверка всегда отвечала «свободно».
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.2)
        try:
            sock.connect((host, port))
        except OSError:
            return True
    return False


def wait_for_free_port(host: str, port: int, timeout_s: float) -> bool:
    """Ждать, пока порт освободится. True — порт свободен."""
    deadline = time.monotonic() + max(0.0, float(timeout_s))
    while True:
        if port_is_free(host, port):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.5)
