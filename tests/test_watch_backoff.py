"""Отказ апстрима: после него взгляд замедляется."""

from __future__ import annotations

from pathlib import Path

import pytest

from companion.machine import watch as watch_mod
from companion.machine.watch import ScreenWatcher

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 32


class FailingRouter:
    """Модель зрения, которая отказывает."""

    def __init__(self, error: Exception) -> None:
        self.error = error

    async def describe_image(self, role: str, image: bytes, prompt: str) -> str:
        raise self.error


class WorkingRouter:
    async def describe_image(self, role: str, image: bytes, prompt: str) -> str:
        return "он рисует"


class FakeConfig:
    def __init__(self, tmp_path: Path) -> None:
        self.paths = type("Paths", (), {"screenshots_dir": str(tmp_path)})()
        self.tool_policy = {"machine_observation": {"allowed": ["screenshot"]}}
        self.vision = type(
            "Vision",
            (),
            {
                "watch_enabled": True,
                "min_seconds_between_looks": 0,
                "max_words": 40,
                "watch_max_width": 1280,
                "look_timeout_seconds": 5,
                "escalate": True,
                "live_enabled": True,
                "live_describe_seconds": 0,
                "live_ttl_minutes": 30,
            },
        )()


@pytest.fixture()
def screen(tmp_path: Path, monkeypatch):
    folder = tmp_path / "shots"
    folder.mkdir(parents=True, exist_ok=True)

    def fake_capture(dest, *, max_width=0, primary=False, region=None):
        dest = Path(dest)
        dest.write_bytes(PNG)
        return dest

    monkeypatch.setattr(watch_mod, "capture_screen", fake_capture)
    monkeypatch.setattr(
        watch_mod, "active_window_region", lambda: ((0, 0, 800, 600), "Окно теста")
    )
    return folder


async def test_a_rate_limit_slows_the_watch_down(screen: Path, tmp_path: Path):
    """Отказ апстрима — темп падает, а не долбит его снова и снова."""
    router = FailingRouter(RuntimeError("Модель недоступна (429)"))
    watcher = ScreenWatcher(FakeConfig(tmp_path), router)
    assert watcher.backoff_seconds == 0
    result = await watcher.look_live()
    assert result["ok"] is False
    assert watcher.backoff_seconds >= watch_mod.BACKOFF_MIN


async def test_a_normal_failure_does_not_slow_it_down(screen: Path, tmp_path: Path):
    """Отказ не из-за лимита — темп прежний."""
    router = FailingRouter(RuntimeError("соединение разорвано"))
    watcher = ScreenWatcher(FakeConfig(tmp_path), router)
    await watcher.look_live()
    assert watcher.backoff_seconds == 0


async def test_a_good_frame_resets_the_backoff(screen: Path, tmp_path: Path):
    """Удачный кадр — темп возвращается."""
    router = FailingRouter(RuntimeError("Модель недоступна (429)"))
    watcher = ScreenWatcher(FakeConfig(tmp_path), router)
    await watcher.look_live()
    assert watcher.backoff_seconds > 0
    watcher.router = WorkingRouter()
    await watcher.look_live()
    assert watcher.backoff_seconds == 0
