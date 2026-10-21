"""Взгляд на экран без запроса: когда смотрит, когда не смотрит и что помнит.

Модель в тестах — фейковая: проверяем правила, а не зрение.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from companion.machine import watch as watch_mod
from companion.machine.watch import ScreenWatcher

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 32


class FakeRouter:
    """Модель зрения: отвечает заранее заданным текстом."""

    def __init__(self, answers: list[str] | None = None, hang: bool = False) -> None:
        self.answers = list(answers or ["окно открыто"])
        self.hang = hang
        self.calls: list[bytes] = []

    async def describe_image(self, role: str, image: bytes, prompt: str) -> str:
        self.calls.append(image)
        if self.hang:
            await asyncio.sleep(10)
        if len(self.answers) > 1:
            return self.answers.pop(0)
        return self.answers[0]


class FakeConfig:
    def __init__(self, tmp_path: Path, policy: dict | None = None) -> None:
        self.paths = type("Paths", (), {"screenshots_dir": str(tmp_path)})()
        self.tool_policy = policy or {"machine_observation": {"allowed": ["screenshot"]}}
        self.vision = type(
            "Vision",
            (),
            {
                "watch_enabled": True,
                "min_seconds_between_looks": 0,
                "max_words": 40,
                "watch_max_width": 1280,
                "look_timeout_seconds": 0.2,
                "escalate": True,
            },
        )()


class FakeScreen:
    """Экран: содержимое меняется только если его поменяли."""

    def __init__(self, folder: Path) -> None:
        self.dir = folder
        self.content = "то же самое"


@pytest.fixture()
def shots(tmp_path: Path, monkeypatch) -> FakeScreen:
    """Каталог кадров и подменённый снимок экрана."""
    folder = tmp_path / "shots"
    folder.mkdir(parents=True, exist_ok=True)
    screen = FakeScreen(folder)

    def fake_capture(dest, *, max_width=0, primary=False, region=None):
        dest = Path(dest)
        dest.write_bytes(PNG + screen.content.encode())
        return dest

    monkeypatch.setattr(watch_mod, "capture_screen", fake_capture)
    monkeypatch.setattr(
        watch_mod, "active_window_region", lambda: ((0, 0, 800, 600), "Окно теста")
    )
    return screen


async def test_a_look_describes_the_active_window(shots: Path, tmp_path: Path):
    """Обычный взгляд: снимок активного окна и короткое описание."""
    router = FakeRouter(["он рисует в редакторе"])
    watcher = ScreenWatcher(FakeConfig(tmp_path), router)
    result = await watcher.look()
    assert result["ok"] is True
    assert result["text"] == "он рисует в редакторе"
    assert result["window"] == "Окно теста"
    assert len(router.calls) == 1


async def test_unchanged_screen_is_not_described_twice(shots: Path, tmp_path: Path):
    """Экран не изменился — модель не зовём: бюджет зрения не безграничен."""
    router = FakeRouter(["одно и то же"])
    watcher = ScreenWatcher(FakeConfig(tmp_path), router)
    first = await watcher.look()
    assert first["ok"] is True
    second = await watcher.look()
    assert second["ok"] is False
    assert second["reason"] == "экран не изменился"
    assert len(router.calls) == 1


async def test_unclear_text_is_re_read_in_full_size(shots: Path, tmp_path: Path):
    """«Неразборчиво» — она перечитывает кадр в натуральную величину."""
    router = FakeRouter(["текст неразборчив", "в окне написано: Привет"])
    watcher = ScreenWatcher(FakeConfig(tmp_path), router)
    result = await watcher.look()
    assert result["ok"] is True
    assert result["text"] == "в окне написано: Привет"
    assert len(router.calls) == 2


async def test_a_hanging_model_does_not_hang_the_tick(shots: Path, tmp_path: Path):
    """Зависшая модель зрения не должна держать тик автономии."""
    router = FakeRouter(hang=True)
    watcher = ScreenWatcher(FakeConfig(tmp_path), router)
    result = await watcher.look()
    assert result["ok"] is False
    assert result["reason"]


async def test_screenshots_forbidden_by_policy(shots: Path, tmp_path: Path):
    """Политика запрещает снимки — она и не смотрит."""
    config = FakeConfig(tmp_path, policy={"machine_observation": {"allowed": ["cpu"]}})
    router = FakeRouter()
    watcher = ScreenWatcher(config, router)
    result = await watcher.look()
    assert result["ok"] is False
    assert "политикой" in result["reason"]
    assert router.calls == []


async def test_too_soon_after_the_last_look(shots: Path, tmp_path: Path):
    """Слишком часто смотреть нельзя: взгляд стоит модельного времени."""
    config = FakeConfig(tmp_path)
    config.vision.min_seconds_between_looks = 3600
    router = FakeRouter()
    watcher = ScreenWatcher(config, router)
    assert (await watcher.look())["ok"] is True
    second = await watcher.look()
    assert second["ok"] is False
    assert second["reason"] == "недавно смотрела"
    assert len(router.calls) == 1


async def test_no_active_window_means_no_look(shots: Path, tmp_path: Path, monkeypatch):
    """Активного окна нет — весь рабочий стол она не смотрит."""
    monkeypatch.setattr(watch_mod, "active_window_region", lambda: None)
    router = FakeRouter()
    watcher = ScreenWatcher(FakeConfig(tmp_path), router)
    result = await watcher.look()
    assert result["ok"] is False
    assert router.calls == []
