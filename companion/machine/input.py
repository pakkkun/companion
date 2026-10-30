"""Руки: переключение окон, запуск приложений, ввод с клавиатуры и мыши.

Это вмешательство, а не наблюдение. Поэтому здесь только то, что человек
делает сам: окно переключается, приложение запускается, текст печатается,
кнопка нажимается. Ничего не закрывается, не удаляется, процессы не
завершаются, настройки не меняются.

Политика живёт не здесь: `tools_policy.yaml` решает, что ей вообще можно.
Этот модуль только исполняет.

Всё через ctypes: лишних зависимостей не нужно, а SendInput работает с
любой раскладкой — кириллица печатается как есть, без переключения
раскладки на Ctrl+Shift.
"""

from __future__ import annotations

import ctypes
import logging
import os
import shutil
import subprocess
import sys
import time
from ctypes import wintypes
from typing import Any

log = logging.getLogger(__name__)

IS_WINDOWS = sys.platform == "win32"

# --- константы Windows --------------------------------------------------------

INPUT_MOUSE = 0
INPUT_KEYBOARD = 1

KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_UNICODE = 0x0004

MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_MIDDLEDOWN = 0x0020
MOUSEEVENTF_MIDDLEUP = 0x0040

SW_RESTORE = 9
VK_MENU = 0x12

# Клавиши, которые она знает по имени. Буквы и цифры не перечислены: их
# ввод идёт через раскладку, чтобы сработало и «Shift+2».
KEY_CODES: dict[str, int] = {
    "enter": 0x0D,
    "return": 0x0D,
    "tab": 0x09,
    "escape": 0x1B,
    "esc": 0x1B,
    "backspace": 0x08,
    "delete": 0x2E,
    "space": 0x20,
    "up": 0x26,
    "down": 0x28,
    "left": 0x25,
    "right": 0x27,
    "home": 0x24,
    "end": 0x23,
    "pageup": 0x21,
    "pagedown": 0x22,
    "insert": 0x2D,
    "f1": 0x70,
    "f2": 0x71,
    "f3": 0x72,
    "f4": 0x73,
    "f5": 0x74,
    "f6": 0x75,
    "f7": 0x76,
    "f8": 0x77,
    "f9": 0x78,
    "f10": 0x79,
    "f11": 0x7A,
    "f12": 0x7B,
}

MODIFIER_CODES: dict[str, int] = {
    "ctrl": 0x11,
    "control": 0x11,
    "alt": 0x12,
    "shift": 0x10,
    "win": 0x5B,
    "windows": 0x5B,
}

# Пауза между нажатиями клавиш: приложение должно успеть обработать ввод,
# иначе символы теряются.
KEY_DELAY = 0.008


if IS_WINDOWS:
    user32 = ctypes.windll.user32  # type: ignore[attr-defined]
    kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
    _ULONG_PTR = ctypes.c_ulonglong if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_ulong
else:  # pragma: no cover - на другой системе модуль честно молчит
    user32 = None
    kernel32 = None
    _ULONG_PTR = ctypes.c_ulong


class _MouseInput(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class _KeybdInput(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class _HardwareInput(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _InputUnion(ctypes.Union):
    _fields_ = [
        ("mi", _MouseInput),
        ("ki", _KeybdInput),
        ("hi", _HardwareInput),
    ]


class _Input(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [
        ("type", wintypes.DWORD),
        ("u", _InputUnion),
    ]


def _keyboard_input(vk: int = 0, scan: int = 0, flags: int = 0) -> _Input:
    item = _Input(type=INPUT_KEYBOARD)
    item.ki = _KeybdInput(vk, scan, flags, 0, 0)
    return item


def _mouse_input(flags: int) -> _Input:
    item = _Input(type=INPUT_MOUSE)
    item.mi = _MouseInput(0, 0, 0, flags, 0, 0)
    return item


def _send(*items: _Input) -> int:
    """Отправить последовательность ввода. Возвращает, сколько событий принято."""
    if not IS_WINDOWS or user32 is None:
        return 0
    array = (_Input * len(items))(*items)
    return int(user32.SendInput(len(items), array, ctypes.sizeof(_Input)))


# --- окна ----------------------------------------------------------------------


def _window_titles() -> list[tuple[int, str]]:
    """Открытые окна: (дескриптор, заголовок)."""
    if not IS_WINDOWS or user32 is None:
        return []
    found: list[tuple[int, str]] = []
    enum_proc = ctypes.WINFUNCTYPE(
        wintypes.BOOL, wintypes.HWND, wintypes.LPARAM  # type: ignore[misc]
    )

    def _collect(hwnd: int, _lparam: int) -> bool:
        if not user32.IsWindowVisible(hwnd):
            return True
        length = int(user32.GetWindowTextLengthW(hwnd))
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value.strip()
        if title:
            found.append((int(hwnd), title))
        return True

    callback = enum_proc(_collect)
    user32.EnumWindows(callback, 0)
    return found


def _find_window(title: str) -> tuple[int, str] | None:
    """Найти окно по названию: сначала точное совпадение, потом часть названия."""
    needle = (title or "").strip().lower()
    if not needle:
        return None
    exact: list[tuple[int, str]] = []
    partial: list[tuple[int, str]] = []
    for hwnd, window_title in _window_titles():
        lowered = window_title.lower()
        if lowered == needle:
            exact.append((hwnd, window_title))
        elif needle in lowered:
            partial.append((hwnd, window_title))
    if exact:
        return exact[0]
    if partial:
        return partial[0]
    return None


def _bring_to_front(hwnd: int) -> bool:
    """Перехватить фокус на окно.

    Windows не даёт этого просто так: процесс, который не был в фокусе,
    может украсить фокус только у окна, запущенного им самим. Поэтому
    привязываемся к потоку окна и нажимаем Alt — после этого Windows
    считает, что запрос «человеческий».
    """
    if not IS_WINDOWS or user32 is None or kernel32 is None:
        return False
    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, SW_RESTORE)
        time.sleep(0.2)
    current_thread = int(kernel32.GetCurrentThreadId())
    target_thread = int(user32.GetWindowThreadProcessId(hwnd, None))
    attached = False
    if target_thread and target_thread != current_thread:
        attached = bool(user32.AttachThreadInput(current_thread, target_thread, True))
    try:
        # Alt снимает блокировку «нельзя перехватить фокус».
        user32.keybd_event(VK_MENU, 0, 0, 0)
        user32.keybd_event(VK_MENU, 0, 0x0002, 0)
        user32.SetForegroundWindow(hwnd)
        # Фокус переезжает не мгновенно: пока окно не стало активным, первые
        # нажатия ушли бы в прежнее окно. Ждём, пока переедет.
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline:
            if int(user32.GetForegroundWindow() or 0) == hwnd:
                return True
            user32.SetForegroundWindow(hwnd)
            time.sleep(0.05)
        return int(user32.GetForegroundWindow() or 0) == hwnd
    finally:
        if attached:
            user32.AttachThreadInput(current_thread, target_thread, False)


def focus_window(title: str) -> dict[str, Any]:
    """Переключиться на окно по названию."""
    if not IS_WINDOWS:
        return {"ok": False, "reason": "это не Windows"}
    match = _find_window(title)
    if match is None:
        windows = [item[1] for item in _window_titles()[:15]]
        return {
            "ok": False,
            "reason": f"окно «{title}» не нашлось",
            "windows": windows,
        }
    hwnd, found_title = match
    ok = _bring_to_front(hwnd)
    return {
        "ok": ok,
        "window": found_title,
        "reason": "" if ok else "окно не отдало фокус",
    }


# --- запуск приложений --------------------------------------------------------


def _launch_command(app: str, commands: dict[str, Any]) -> list[str] | None:
    """Команда запуска из политики: строка или список аргументов."""
    raw = commands.get(app)
    if raw is None:
        return None
    if isinstance(raw, list):
        return [str(part) for part in raw]
    text = str(raw).strip()
    if not text:
        return None
    return [text]


def _launch_by_command(name: str, commands: dict[str, Any]) -> dict[str, Any] | None:
    """Запуск командой из политики; None — такой команды нет."""
    command = _launch_command(name, commands)
    if not command:
        return None
    try:
        subprocess.Popen(command, shell=False)
    except OSError as exc:
        return {"ok": False, "reason": f"не запустилось: {exc}"}
    return {"ok": True, "app": name}


def _launch_by_path(name: str) -> dict[str, Any] | None:
    """Запуск ярлыка или файла через оболочку; None — такого файла нет."""
    if not os.path.exists(name):
        return None
    try:
        os.startfile(name)  # type: ignore[attr-defined]
    except OSError as exc:
        return {"ok": False, "reason": f"не запустилось: {exc}"}
    return {"ok": True, "app": name}


def _launch_from_path_lookup(name: str) -> dict[str, Any] | None:
    """Запуск приложения из PATH; None — в PATH его нет."""
    for ext in (".exe", ".lnk", ".bat"):
        found = shutil.which(name if name.lower().endswith(ext) else name + ext)
        if found:
            try:
                subprocess.Popen([found], shell=False)  # путь из PATH
            except OSError as exc:
                return {"ok": False, "reason": f"не запустилось: {exc}"}
            return {"ok": True, "app": name}
    return None


def _launch_store_app(name: str) -> dict[str, Any] | None:
    """Запуск приложения из «Магазина» (Package!App); None — это не оно."""
    if "!" not in name:
        return None
    try:
        os.startfile(f"shell:AppsFolder\\{name}")  # type: ignore[attr-defined]
    except OSError as exc:
        return {"ok": False, "reason": f"не запустилось: {exc}"}
    return {"ok": True, "app": name}


def launch_app(app: str, commands: dict[str, Any] | None = None) -> dict[str, Any]:
    """Запустить приложение.

    Команда берётся из политики (commands), иначе ищется в PATH. Приложения
    из «Магазина» запускаются через shell:AppsFolder.
    """
    if not IS_WINDOWS:
        return {"ok": False, "reason": "это не Windows"}
    name = (app or "").strip()
    if not name:
        return {"ok": False, "reason": "не указано приложение"}
    commands = commands or {}

    result = _launch_by_command(name, commands)
    if result is None:
        result = _launch_by_path(name)
    if result is None:
        result = _launch_from_path_lookup(name)
    if result is None:
        result = _launch_store_app(name)
    if result is not None:
        return result

    return {"ok": False, "reason": f"не знаю, как запустить «{name}»"}


# --- клавиатура ----------------------------------------------------------------


def type_text(text: str, limit: int = 2000) -> dict[str, Any]:
    """Напечатать текст в активном окне."""
    if not IS_WINDOWS:
        return {"ok": False, "reason": "это не Windows"}
    if not text:
        return {"ok": False, "reason": "нечего печатать"}
    clean = text[:limit]
    # Символы идут кодовыми единицами UTF-16: так печатается любая раскладка.
    units = clean.encode("utf-16-le")
    typed = 0
    for index in range(0, len(units) - 1, 2):
        unit = int.from_bytes(units[index : index + 2], "little")
        sent = _send(
            _keyboard_input(scan=unit, flags=KEYEVENTF_UNICODE),
            _keyboard_input(scan=unit, flags=KEYEVENTF_UNICODE | KEYEVENTF_KEYUP),
        )
        if sent != 2:
            return {
                "ok": False,
                "reason": "клавиатура не приняла ввод",
                "typed": typed,
            }
        typed += 1
        time.sleep(KEY_DELAY)
    return {"ok": True, "typed": typed}


def _vk_for_char(char: str) -> tuple[int, bool]:
    """Виртуальная клавиша символа и нужен ли Shift."""
    if not IS_WINDOWS or user32 is None:
        return ord(char.upper()), False
    result = int(user32.VkKeyScanW(ord(char)))
    if result == -1:
        return ord(char.upper()), False
    return result & 0xFF, bool(result & 0x0100)


def press_key(spec: str) -> dict[str, Any]:
    """Нажать клавишу или сочетание: «enter», «ctrl+s», «alt+tab»."""
    if not IS_WINDOWS:
        return {"ok": False, "reason": "это не Windows"}
    parts = [part.strip().lower() for part in (spec or "").replace(" ", "").split("+")]
    parts = [part for part in parts if part]
    if not parts:
        return {"ok": False, "reason": "не указана клавиша"}
    modifiers: list[int] = []
    for part in parts[:-1]:
        code = MODIFIER_CODES.get(part)
        if code is None:
            return {"ok": False, "reason": f"не знаю модификатор «{part}»"}
        modifiers.append(code)
    key = parts[-1]

    shift_needed = False
    code = KEY_CODES.get(key)
    if code is None:
        if len(key) != 1:
            return {"ok": False, "reason": f"не знаю клавишу «{key}»"}
        code, shift_needed = _vk_for_char(key)
    if shift_needed and 0x10 not in modifiers:
        modifiers.append(0x10)

    sequence: list[_Input] = [_keyboard_input(vk=code) for code in modifiers]
    sequence.append(_keyboard_input(vk=code))
    sequence.append(_keyboard_input(vk=code, flags=KEYEVENTF_KEYUP))
    sequence.extend(
        _keyboard_input(vk=code, flags=KEYEVENTF_KEYUP) for code in reversed(modifiers)
    )
    sent = _send(*sequence)
    if sent != len(sequence):
        return {"ok": False, "reason": "клавиатура не приняла нажатие"}
    return {"ok": True, "key": spec}


# --- мышь ----------------------------------------------------------------------


def _window_rect(title: str) -> tuple[int, int, int, int] | None:
    """Прямоугольник окна: (лево, верх, ширина, высота)."""
    if not IS_WINDOWS or user32 is None:
        return None
    match = _find_window(title)
    if match is None:
        return None
    hwnd = match[0]
    rect = wintypes.RECT()
    if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        return None
    return rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top


def click(
    x: int,
    y: int,
    button: str = "left",
    clicks: int = 1,
    window: str = "",
    space: str = "image",
) -> dict[str, Any]:
    """Нажать кнопкой мыши в точке экрана.

    Координаты — как на последнем снимке экрана: картинку уменьшают, а клик
    должен попасть туда же. С окном (`window`) координаты считаются от его
    левого верхнего угла — так надёжнее: экран мог сдвинуться, а окно стоит
    на месте. Без окна берётся тот снимок, который она смотрела последним:
    если это было одно окно, клик попадёт в него, а не в угол экрана.
    """
    if not IS_WINDOWS or user32 is None:
        return {"ok": False, "reason": "это не Windows"}
    point_x, point_y = int(x), int(y)
    if window:
        rect = _window_rect(window)
        if rect is None:
            return {"ok": False, "reason": f"окно «{window}» не нашлось"}
        left, top, _, _ = rect
        point_x += left
        point_y += top
    elif space != "screen":
        from .screen import capture_origin, capture_scale, virtual_screen

        origin = capture_origin()
        if origin is not None:
            # Последний снимок — одно окно: клик идёт от его угла.
            point_x += origin[0]
            point_y += origin[1]
        else:
            origin_x, origin_y, virtual_width, _ = virtual_screen()
            scale = capture_scale()
            if virtual_width <= 0 or scale <= 0:
                return {"ok": False, "reason": "нет снимка экрана: координаты не с чем сверить"}
            point_x = origin_x + int(round(point_x * scale))
            point_y = origin_y + int(round(point_y * scale))
    if not user32.SetCursorPos(point_x, point_y):
        return {"ok": False, "reason": "курсор не двигается"}
    time.sleep(0.05)
    buttons = {
        "left": (MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP),
        "right": (MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP),
        "middle": (MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP),
    }
    pair = buttons.get(button.lower())
    if pair is None:
        return {"ok": False, "reason": f"не знаю кнопку «{button}»"}
    down, up = pair
    for _ in range(max(1, min(int(clicks), 3))):
        if _send(_mouse_input(down), _mouse_input(up)) != 2:
            return {"ok": False, "reason": "мышь не приняла нажатие"}
        time.sleep(0.08)
    return {"ok": True, "x": point_x, "y": point_y, "button": button.lower()}


def active_window_title() -> str:
    """Заголовок активного окна: чтобы понимать, куда уходит ввод."""
    if not IS_WINDOWS or user32 is None:
        return ""
    hwnd = int(user32.GetForegroundWindow() or 0)
    if not hwnd:
        return ""
    length = int(user32.GetWindowTextLengthW(hwnd))
    if length <= 0:
        return ""
    buf = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, buf, length + 1)
    return buf.value.strip()


__all__ = [
    "active_window_title",
    "click",
    "focus_window",
    "launch_app",
    "press_key",
    "type_text",
]
