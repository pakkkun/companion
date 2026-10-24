"""Снимок экрана: окно, натуральная величина, честный масштаб.

Снимок уменьшенного рабочего стола превращал мелкий текст в кашу, и модель
зрения потом уверенно додумывала подписи. Поэтому снимок идёт в натуральную
величину, а окно можно снять отдельно.
"""

from __future__ import annotations

import re
from pathlib import Path

import companion.machine.input as input_module
import companion.machine.screen as screen_module


class _FakeUser32:
    """Заглушка виндовых вызовов: запоминает, куда поставили курсор."""

    def __init__(self) -> None:
        self.point: tuple[int, int] | None = None

    def SetCursorPos(self, x, y) -> bool:  # noqa: N802 - имя как в Windows
        self.point = (int(x), int(y))
        return True


def _prepare_click(monkeypatch) -> _FakeUser32:
    fake = _FakeUser32()
    monkeypatch.setattr(input_module, "user32", fake)
    monkeypatch.setattr(input_module, "IS_WINDOWS", True)
    monkeypatch.setattr(input_module, "_send", lambda *data: 2)
    monkeypatch.setattr(input_module.time, "sleep", lambda seconds: None)
    return fake


def test_click_after_a_window_capture_lands_in_that_window(monkeypatch):
    """Клик по снимку окна попадает в окно, даже если окно не назвали."""
    fake = _prepare_click(monkeypatch)
    monkeypatch.setattr(screen_module, "capture_origin", lambda: (150, 0))
    result = input_module.click(10, 20)
    assert result["ok"] is True
    assert fake.point == (160, 20)


def test_click_after_a_full_capture_uses_the_screen(monkeypatch):
    """После снимка всего экрана координаты — от угла экрана."""
    fake = _prepare_click(monkeypatch)
    monkeypatch.setattr(screen_module, "capture_origin", lambda: None)
    monkeypatch.setattr(screen_module, "virtual_screen", lambda: (0, 0, 3456, 1080))
    monkeypatch.setattr(screen_module, "capture_scale", lambda: 1.0)
    result = input_module.click(10, 20)
    assert result["ok"] is True
    assert fake.point == (10, 20)


def test_find_window_picks_the_shortest_match(monkeypatch):
    """Из нескольких подходящих окон берётся самое короткое — обычно точное."""
    monkeypatch.setattr(screen_module, "_foreground_window", lambda: None)
    monkeypatch.setattr(
        screen_module,
        "list_windows",
        lambda limit=20: [
            {"title": "Discord | @notzer0puck - Google Chrome", "class": "x", "hwnd": 1},
            {"title": "Гоев ковчег - Discord", "class": "x", "hwnd": 2},
        ],
    )
    found = screen_module.find_window("Discord")
    assert found == (2, "Гоев ковчег - Discord")


def test_find_window_prefers_the_active_window(monkeypatch):
    """«Discord» — это тот Discord, что открыт перед человеком, а не первый в списке."""
    monkeypatch.setattr(
        screen_module,
        "_foreground_window",
        lambda: (9, "Гоев ковчег - Discord"),
    )
    monkeypatch.setattr(
        screen_module,
        "list_windows",
        lambda limit=20: [{"title": "@Zera - Discord", "class": "x", "hwnd": 1}],
    )
    assert screen_module.find_window("Discord") == (9, "Гоев ковчег - Discord")


def test_find_window_ignores_the_case(monkeypatch):
    """Название окна присылает модель — регистр может быть любой."""
    monkeypatch.setattr(screen_module, "_foreground_window", lambda: None)
    monkeypatch.setattr(
        screen_module,
        "list_windows",
        lambda limit=20: [{"title": "CLIP STUDIO PAINT", "class": "x", "hwnd": 7}],
    )
    assert screen_module.find_window("studio") == (7, "CLIP STUDIO PAINT")


def test_find_window_without_a_needle(monkeypatch):
    """Пустое имя окна — искать нечего."""
    monkeypatch.setattr(screen_module, "_foreground_window", lambda: None)
    monkeypatch.setattr(screen_module, "list_windows", lambda limit=20: [])
    assert screen_module.find_window("  ") is None


def test_capture_script_switches_dpi_awareness():
    """PowerShell — отдельный процесс: без DPI-осознанности правый край обрезан."""
    text = screen_module.CAPTURE_SCRIPT.read_text(encoding="utf-8")
    assert "SetProcessDpiAwarenessContext" in text
    assert "SetProcessDPIAware" in text


def test_capture_screen_keeps_the_native_size(monkeypatch, tmp_path):
    """Снимок окна идёт без уменьшения, и масштаб остаётся единицным."""
    calls: list[dict[str, object]] = []

    class _Proc:
        returncode = 0
        stderr = b""

    def _run(args, **kwargs):  # noqa: ANN001, ANN202 - подмена запуска скрипта
        calls.append({"args": args})
        dest = tmp_path / "shot.png"
        dest.write_bytes(b"\x89PNG\r\n\x1a\n")
        return _Proc()

    monkeypatch.setattr(screen_module.subprocess, "run", _run)
    monkeypatch.setattr(screen_module, "_remember_scale", lambda dest: None)
    monkeypatch.setattr(screen_module, "IS_WINDOWS", True)

    path = screen_module.capture_screen(tmp_path / "shot.png", region=(10, 20, 800, 600))
    assert path is not None
    args = calls[0]["args"]
    assert "-MaxWidth" in args
    assert args[args.index("-MaxWidth") + 1] == "0"
    assert args[args.index("-Width") + 1] == "800"
    assert screen_module.capture_scale() == 1.0


def test_shot_names_carry_milliseconds(tmp_path):
    """Имя снимка различает кадры внутри одной секунды."""
    name = screen_module.shot_path(tmp_path, "watch").name
    assert re.fullmatch(r"watch-\d{8}-\d{6}-\d{3}\.png", name), name


def test_a_busy_name_does_not_overwrite_a_shot(tmp_path):
    """Два снимка в одну миллисекунду — два файла, а не один поверх другого."""
    taken = tmp_path / "shot-1.png"
    taken.write_bytes(b"old")
    free = screen_module._free_name(taken)
    assert free != taken
    assert not free.exists()
    assert free.name.startswith("shot-1")


def test_capture_returns_the_real_path_and_keeps_the_old_file(monkeypatch, tmp_path):
    """Снимок с занятым именем уходит рядом, а прежний файл остаётся целым.

    «Generic error in GDI+» в логе — это как раз запись поверх файла,
    который в этот момент читали.
    """
    dest = tmp_path / "shot.png"
    dest.write_bytes(b"old")

    class _Proc:
        returncode = 0
        stderr = b""

    def _run(args, **kwargs):  # noqa: ANN001, ANN202 - подмена запуска скрипта
        target = args[args.index("-Path") + 1]
        Path(target).write_bytes(b"\x89PNG\r\n\x1a\n")
        return _Proc()

    monkeypatch.setattr(screen_module.subprocess, "run", _run)
    monkeypatch.setattr(screen_module, "_remember_scale", lambda path: None)
    monkeypatch.setattr(screen_module, "IS_WINDOWS", True)

    path = screen_module.capture_screen(dest, region=(0, 0, 100, 100))

    assert path is not None
    assert path != dest
    assert dest.read_bytes() == b"old"
    assert path.exists()
