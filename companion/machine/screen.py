"""Глаза: снимок экрана, список окон, буфер обмена.

Только чтение. Ничего не закрывается, не сворачивается и не печатается:
снимок экрана — это взгляд, а не вмешательство. Поэтому здесь нет функций
вроде «закрыть окно» или «напечатать»: они опасны без участия человека.

Всё зависит от pywin32 и Windows. На другой системе функции честно
возвращают «ничего»: выдумывать содержимое экрана нельзя.
"""

from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

IS_WINDOWS = sys.platform == "win32"

CAPTURE_SCRIPT = Path(__file__).with_name("capture.ps1")

# Окна без заголовка и служебные — в списке не нужны: она и так знает, что
# открыто, по одному только заголовку активного окна.
_MIN_TITLE = 2


def capture_screen(dest: Path, *, max_width: int = 1280, primary: bool = False) -> Path | None:
    """Снимок экрана в PNG. None — если снимок не получился.

    Скрипт лежит рядом с модулем: одна и та же логика нужна и сервису, и
    ручной проверке из консоли.
    """
    if not IS_WINDOWS:
        return None
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    args = [
        "powershell",
        "-NoProfile",
        "-NonInteractive",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(CAPTURE_SCRIPT),
        "-Path",
        str(dest),
        "-MaxWidth",
        str(int(max_width)),
    ]
    if primary:
        args.append("-Primary")
    try:
        proc = subprocess.run(  # noqa: S603 - свой скрипт, аргументы под контролем
            args,
            capture_output=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        log.warning("Снимок экрана не сделан: %s", exc)
        return None
    if proc.returncode != 0 or not dest.exists():
        detail = proc.stderr.decode("utf-8", "replace").strip()[:200]
        log.warning("Снимок экрана не сделан: %s", detail or f"код {proc.returncode}")
        return None
    return dest


def list_windows(limit: int = 20) -> list[dict[str, Any]]:
    """Открытые окна: заголовок и класс. Только то, что видно на экране."""
    if not IS_WINDOWS:
        return []
    try:
        import win32gui  # type: ignore[import-not-found]
        import win32process  # type: ignore[import-not-found]
    except Exception as exc:  # noqa: BLE001 - нет pywin32, значит нет и окон
        log.debug("Список окон недоступен: %s", exc)
        return []

    own_pid = None
    try:
        import os

        own_pid = os.getpid()
    except Exception:  # noqa: BLE001,S110 - необязательно
        pass

    out: list[dict[str, Any]] = []
    try:
        handle = win32gui.EnumWindows
    except Exception:  # noqa: BLE001
        return []

    def _collect(hwnd: int, _param: Any) -> None:
        if not win32gui.IsWindowVisible(hwnd):
            return
        if own_pid is not None:
            # Свои окна (служебные, скрытые) в список не попадают.
            try:
                _, pid = win32process.GetWindowThreadProcessId(hwnd)
                if int(pid) == own_pid:
                    return
            except Exception:  # noqa: BLE001 - не критично
                pass
        title = win32gui.GetWindowText(hwnd).strip()
        if len(title) < _MIN_TITLE:
            return
        try:
            cls = win32gui.GetClassName(hwnd)
        except Exception:  # noqa: BLE001
            cls = ""
        out.append({"title": title, "class": cls, "hwnd": int(hwnd)})

    try:
        handle(_collect, None)
    except Exception as exc:  # noqa: BLE001
        log.debug("Не удалось перечислить окна: %s", exc)
        return []
    return out[:limit]


def clipboard_text(limit: int = 4000) -> str:
    """Текст из буфера обмена. Пустая строка — если там нет текста."""
    if not IS_WINDOWS:
        return ""
    try:
        import win32clipboard  # type: ignore[import-not-found]
    except Exception as exc:  # noqa: BLE001
        log.debug("Буфер обмена недоступен: %s", exc)
        return ""
    for _ in range(3):
        try:
            win32clipboard.OpenClipboard()
            try:
                import win32con  # type: ignore[import-not-found]

                if not win32clipboard.IsClipboardFormatAvailable(win32con.CF_UNICODETEXT):
                    return ""
                text = win32clipboard.GetClipboardData(win32con.CF_UNICODETEXT)
            finally:
                win32clipboard.CloseClipboard()
            return str(text or "")[:limit]
        except Exception as exc:  # noqa: BLE001 - буфер мог занять другой процесс
            log.debug("Буфер обмена занят: %s", exc)
    return ""


def screen_size() -> str:
    """Размер экрана для контекста: «1920x1080»."""
    if not IS_WINDOWS:
        return ""
    try:
        import win32api  # type: ignore[import-not-found]

        return f"{win32api.GetSystemMetrics(0)}x{win32api.GetSystemMetrics(1)}"
    except Exception:  # noqa: BLE001
        return ""


__all__ = ["capture_screen", "clipboard_text", "list_windows", "screen_size"]
