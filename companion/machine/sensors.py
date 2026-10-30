"""Сенсоры машины: что она видит про компьютер.

Только чтение и только то, что разрешено политикой. Никаких выдумок: если сенсор
недоступен, он возвращает None, а панель покажет «нет данных».
"""

from __future__ import annotations

import logging
import shutil
import sys
from datetime import datetime
from typing import Any

log = logging.getLogger(__name__)

try:
    import psutil
except ImportError:  # без psutil сенсоры процессов/CPU недоступны
    psutil = None  # type: ignore[assignment]

IS_WINDOWS = sys.platform == "win32"

if psutil is not None:
    try:
        # Базовая линия для замера CPU без интервала: первый замер всегда 0.0,
        # а дальше psutil считает среднее с прошлого вызова. Заодно это
        # снимает блокировку на 0.2 с, из-за которой каждый ход диалога
        # ждал замер нагрузки.
        psutil.cpu_percent(interval=None)
    except Exception as exc:  # noqa: BLE001 - замер CPU не обязателен
        log.debug("Не удалось замерить CPU на старте: %s", exc)


def active_window_title() -> str | None:
    """Заголовок активного окна. Требует pywin32 на Windows."""
    if not IS_WINDOWS:
        return None
    try:
        import win32gui  # type: ignore[import-not-found]

        hwnd = win32gui.GetForegroundWindow()
        title = win32gui.GetWindowText(hwnd)
        return title.strip() or None
    except Exception as exc:  # noqa: BLE001 - заголовок окна не обязателен
        log.debug("Не удалось получить заголовок окна: %s", exc)
        return None


def idle_seconds() -> float | None:
    """Сколько секунд пользователь не трогал мышь и клавиатуру."""
    if IS_WINDOWS:
        try:
            import ctypes

            class LastInputInfo(ctypes.Structure):
                _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_ulong)]

            info = LastInputInfo()
            info.cbSize = ctypes.sizeof(info)
            ctypes.windll.user32.GetLastInputInfo(ctypes.byref(info))
            millis = ctypes.windll.kernel32.GetTickCount() - info.dwTime
            return millis / 1000.0
        except Exception as exc:  # noqa: BLE001 - время простоя не обязательно
            log.debug("Не удалось получить время простоя: %s", exc)
            return None
    if psutil is not None:
        try:
            import time

            return max(0.0, time.time() - psutil.boot_time())  # грубое приближение
        except Exception:  # noqa: BLE001 - приближение не получилось
            return None
    return None


def system_load() -> dict[str, Any]:
    """Нагрузка на систему. Без psutil возвращаем пустые значения, а не выдумки."""
    out: dict[str, Any] = {}
    if psutil is None:
        return out
    try:
        # Без интервала: замер не блокирует вызывающий поток. Значение —
        # средняя нагрузка с прошлого вызова, а не мгновенная.
        out["cpu_percent"] = psutil.cpu_percent(interval=None)
        mem = psutil.virtual_memory()
        out["ram_percent"] = mem.percent
        out["ram_total_gb"] = round(mem.total / (1024**3), 1)
        out["ram_used_gb"] = round(mem.used / (1024**3), 1)
    except Exception as exc:  # noqa: BLE001 - нагрузка неизвестна, но не критична
        log.debug("psutil.system failed: %s", exc)
    return out


def disk_free(path: str | None = None) -> dict[str, Any] | None:
    try:
        usage = shutil.disk_usage(path or "C:/" if IS_WINDOWS else ".")
    except Exception:  # noqa: BLE001 - места на диске не узнали
        return None
    return {
        "free_gb": round(usage.free / (1024**3), 1),
        "total_gb": round(usage.total / (1024**3), 1),
        "used_percent": round(100 * usage.used / usage.total, 1),
    }


def battery() -> dict[str, Any] | None:
    if psutil is None:
        return None
    try:
        bat = psutil.sensors_battery()
    except Exception:  # noqa: BLE001 - батарею не прочитали
        return None
    if bat is None:
        return None
    return {"percent": round(bat.percent, 1), "plugged": bat.power_plugged}


def watched_processes(names: list[str]) -> list[dict[str, Any]]:
    """Только те процессы, которые пользователь разрешил наблюдать."""
    if psutil is None or not names:
        return []
    wanted = {n.lower() for n in names}
    out: list[dict[str, Any]] = []
    try:
        for proc in psutil.process_iter(["name", "pid"]):
            info = proc.info
            if info.get("name", "").lower() in wanted:
                out.append({"name": info.get("name"), "pid": info.get("pid")})
    except Exception as exc:  # noqa: BLE001 - список процессов не получился
        log.debug("Не удалось получить список процессов: %s", exc)
    return out


def human_idle(seconds: float | None) -> str:
    if seconds is None:
        return "неизвестно"
    if seconds < 60:
        return "только что"
    if seconds < 3600:
        return f"{int(seconds // 60)} минут без активности"
    return f"{int(seconds // 3600)} часов без активности"


def snapshot(policy_observation: dict[str, Any] | None = None) -> dict[str, Any]:
    """Срез наблюдений для панели и для её разговора о том, что происходит."""
    allowed = set((policy_observation or {}).get("allowed") or [])
    if not allowed:
        allowed = {"active_window_title", "idle_seconds", "cpu", "ram", "disk_free", "battery"}

    title = active_window_title() if "active_window_title" in allowed else None
    idle = idle_seconds() if "idle_seconds" in allowed else None
    load = system_load()
    disk = disk_free()
    bat = battery() if "battery" in allowed else None
    watched = watched_processes((policy_observation or {}).get("watched_processes") or [])

    summary_bits: list[str] = []
    if idle is not None and idle < 300:
        summary_bits.append("он сейчас за компьютером")
    elif idle is not None:
        summary_bits.append(f"он отошёл {human_idle(idle)}")
    if title:
        summary_bits.append(f"активное окно: {title}")
    if load.get("ram_percent") is not None and load["ram_percent"] > 92:
        summary_bits.append("память почти кончилась")

    return {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "active_window": title,
        "idle_seconds": round(idle, 1) if idle is not None else None,
        "idle_human": human_idle(idle),
        "load": load,
        "disk": disk,
        "battery": bat,
        "watched_processes": watched,
        "summary": "; ".join(summary_bits) if summary_bits else "",
        "available": {
            "psutil": psutil is not None,
            "window": IS_WINDOWS,
        },
    }
