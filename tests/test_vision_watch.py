"""Взгляд на экран без запроса: когда смотрит, когда не смотрит и что помнит.

Модель в тестах — фейковая: проверяем правила, а не зрение.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path

import pytest

from companion.db.db import connect, init_db, set_kv
from companion.machine import watch as watch_mod
from companion.machine.watch import ScreenWatcher

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 32


class FakeRouter:
    """Модель зрения: отвечает заранее заданным текстом."""

    def __init__(self, answers: list[str] | None = None, hang: bool = False) -> None:
        self.answers = list(answers or ["окно открыто"])
        self.hang = hang
        self.calls: list[bytes] = []
        self.roles: list[str] = []

    async def describe_image(self, role: str, image: bytes, prompt: str) -> str:
        self.calls.append(image)
        self.roles.append(role)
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


async def test_the_look_asks_about_clothes(shots: Path, tmp_path: Path):
    """Одежда на кадре — заметная деталь.

    Без вопроса про одежду описание игрового кадра сводится к «две девушки
    с оружием», и нагота пропадает из описания целиком.
    """
    prompts: list[str] = []

    class PromptRouter(FakeRouter):
        async def describe_image(self, role: str, image: bytes, prompt: str) -> str:
            prompts.append(prompt)
            return await super().describe_image(role, image, prompt)

    router = PromptRouter(["окно открыто"])
    watcher = ScreenWatcher(FakeConfig(tmp_path), router)
    result = await watcher.look()
    assert result["ok"] is True
    assert any("одет" in prompt for prompt in prompts)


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


async def test_the_ocr_reads_the_frame_in_full_size(shots: Path, tmp_path: Path, monkeypatch):
    """Буквы читаются с кадра в натуральную величину.

    Уменьшенный кадр годится модели (она отвечает быстрее), но OCR на нём
    не находит ничего: подписи в интерфейсах после уменьшения падают ниже
    порога распознавания, и список слов выходил пустым.
    """
    captured: list[tuple[int, Path]] = []
    current_capture = watch_mod.capture_screen

    def fake_capture(dest, *, max_width=0, primary=False, region=None):
        captured.append((max_width, Path(dest)))
        return current_capture(
            dest, max_width=max_width, primary=primary, region=region
        )

    monkeypatch.setattr(watch_mod, "capture_screen", fake_capture)

    read: list[Path] = []
    prompts: list[str] = []

    def fake_read(path):
        read.append(Path(path))
        return "СЛОВА С ЭКРАНА"

    monkeypatch.setattr(watch_mod, "read_text_in_image", fake_read)

    class PromptRouter(FakeRouter):
        async def describe_image(self, role: str, image: bytes, prompt: str) -> str:
            prompts.append(prompt)
            return await super().describe_image(role, image, prompt)

    router = PromptRouter(["окно открыто"])
    watcher = ScreenWatcher(FakeConfig(tmp_path), router)
    result = await watcher.look()
    assert result["ok"] is True
    assert read, "OCR должен был прочитать кадр"
    ocr_width = next(width for width, path in captured if path in read)
    assert ocr_width == 0, "OCR читает уменьшенный кадр, а буквы там не читаются"
    assert any("СЛОВА С ЭКРАНА" in prompt for prompt in prompts)


async def test_a_hanging_model_does_not_hang_the_tick(shots: Path, tmp_path: Path):
    """Зависшая модель зрения не должна держать тик автономии."""
    router = FakeRouter(hang=True)
    watcher = ScreenWatcher(FakeConfig(tmp_path), router)
    result = await watcher.look()
    assert result["ok"] is False
    assert result["reason"]


async def test_a_failure_without_a_message_still_names_itself(shots: Path, tmp_path: Path):
    """Пустое сообщение ошибки не должно оставлять «не удался: » без причины.

    В логе такие строки были: «Взгляд на экран не удался: » — и по ним нельзя
    понять, что случилось и чинить ли это.
    """

    class SilentRouter(FakeRouter):
        async def describe_image(self, role: str, image: bytes, prompt: str) -> str:
            raise RuntimeError()

    watcher = ScreenWatcher(FakeConfig(tmp_path), SilentRouter())
    result = await watcher.look()
    assert result["ok"] is False
    assert watcher.last_error == "RuntimeError"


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


# --- режим слежения ---------------------------------------------------------------


def test_the_watch_mode_is_off_by_default(tmp_path: Path):
    """Никто не включал — значит и не смотрит."""
    conn = connect(tmp_path / "n.db")
    init_db(conn)
    assert watch_mod.watch_mode(conn)["on"] is False
    conn.close()


def test_the_watch_mode_can_be_switched_on_and_off(tmp_path: Path):
    """Включил — включено; выключил — выключено."""
    conn = connect(tmp_path / "n.db")
    init_db(conn)
    result = watch_mod.set_watch_mode(conn, True, 10)
    assert result["ok"] is True
    assert watch_mod.watch_mode(conn)["on"] is True
    watch_mod.set_watch_mode(conn, False)
    assert watch_mod.watch_mode(conn)["on"] is False
    conn.close()


def test_the_watch_mode_expires(tmp_path: Path):
    """Забытый режим должен кончиться сам."""
    conn = connect(tmp_path / "n.db")
    init_db(conn)
    watch_mod.set_watch_mode(conn, True, 10)
    # Отмотаем срок: режим, который живёт вечно, — это шпион.
    set_kv(conn, watch_mod.MODE_KEY, json.dumps({"on": True, "until": time.time() - 1}))
    assert watch_mod.watch_mode(conn)["on"] is False
    conn.close()


async def test_the_live_look_uses_its_own_budget(shots: Path, tmp_path: Path):
    """Режим слежения не трогает квоту разовых взглядов: у него своя роль."""
    router = FakeRouter(["он играет в Heroes"])
    watcher = ScreenWatcher(FakeConfig(tmp_path), router)
    result = await watcher.look_live()
    assert result["ok"] is True
    assert router.roles == ["vision_watch"]


async def test_the_live_look_waits_between_descriptions(shots: Path, tmp_path: Path):
    """Описание — не на каждый кадр: картинка меняется, а слова не нужны."""
    config = FakeConfig(tmp_path)
    config.vision.live_describe_seconds = 60
    router = FakeRouter(["он играет в Heroes"])
    watcher = ScreenWatcher(config, router)
    assert (await watcher.look_live())["ok"] is True
    shots.content = "другая картинка"
    second = await watcher.look_live()
    assert second["ok"] is False
    assert second["reason"] == "недавно описывала"
    assert len(router.calls) == 1


# --- инструмент ------------------------------------------------------------------


async def test_the_tool_switches_the_mode(tmp_path: Path):
    """Инструмент: включить, выключить, спросить."""
    from companion.tools.builtin import register_all
    from companion.tools.registry import Registry

    conn = connect(tmp_path / "n.db")
    init_db(conn)
    tool = register_all(Registry()).get("screen.watch")
    assert tool is not None
    policy = {"machine_observation": {"allowed": ["screenshot"]}}
    ctx = {"policy": policy}

    turned_on = await tool.handler(state="включить", minutes=5, conn=conn, ctx=ctx)
    assert turned_on["on"] is True
    assert watch_mod.watch_mode(conn)["on"] is True

    status = await tool.handler(state="статус", conn=conn, ctx=ctx)
    assert status["on"] is True

    turned_off = await tool.handler(state="выключить", conn=conn, ctx=ctx)
    assert turned_off["on"] is False
    conn.close()


async def test_the_tool_refuses_when_screenshots_are_forbidden(tmp_path: Path):
    """Политика запрещает снимки — режим слежения не включается."""
    from companion.tools.builtin import register_all
    from companion.tools.registry import Registry

    conn = connect(tmp_path / "n.db")
    init_db(conn)
    tool = register_all(Registry()).get("screen.watch")
    result = await tool.handler(
        state="включить", conn=conn, ctx={"policy": {"machine_observation": {"allowed": []}}}
    )
    assert result["ok"] is False
    assert watch_mod.watch_mode(conn)["on"] is False
    conn.close()


def test_a_fresh_frame_of_another_look_is_not_deleted(tmp_path: Path):
    """Два взгляда одновременно: чужой свежий кадр не исчезает под чтением.

    Раньше чистка удаляла всё, кроме своего кадра, — и второй взгляд падал
    с «No such file or directory» на своём же снимке.
    """
    folder = tmp_path / "shots"
    folder.mkdir(parents=True, exist_ok=True)
    watcher = ScreenWatcher(FakeConfig(tmp_path), FakeRouter())
    mine = folder / "watch-20261023-000000-000.png"
    other = folder / "watch-20261023-000000-001.png"
    old = folder / "watch-20261001-000000-000.png"
    for path in (mine, other, old):
        path.write_bytes(PNG)
    past = time.time() - 3600
    os.utime(old, (past, past))

    watcher._forget_old(folder, keep=mine)

    assert mine.exists()
    assert other.exists()
    assert not old.exists()
