"""Как файл попадает в Discord: вложение, подпись, отправка.

Настоящий Discord проверяется вживую, а здесь — сама логика: куда кладётся
файл, что считается подписью и когда сообщение считается отправленным.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from companion.channels.discord_browser import (
    ATTACH_CLICK_JS,
    ATTACH_READY_JS,
    ATTACH_SENT_JS,
    DiscordBrowser,
)

# --- фейки страницы -------------------------------------------------------------


class _Awaitable:
    """Значение, которое надо подождать: как у Playwright."""

    def __init__(self, value: object) -> None:
        self._value = value

    def __await__(self):
        async def _inner() -> object:
            return self._value

        return _inner().__await__()


class FakeInput:
    """Поле выбора файла."""

    def __init__(self, works: bool = True) -> None:
        self.works = works
        self.files: list[str] = []

    async def set_input_files(self, path: str, **_: object) -> None:
        if not self.works:
            raise RuntimeError("не то поле")
        self.files.append(path)


class FakeChooser:
    """Диалог выбора файла."""

    def __init__(self) -> None:
        self.files: list[str] = []

    async def set_files(self, path: str) -> None:
        self.files.append(path)


class FakeLocator:
    def __init__(self, items: list | None = None) -> None:
        self._items = items or []
        self.last = self

    async def count(self) -> int:
        # В async-API Playwright count() — ожидание. Если фейк сделать
        # синхронным, он перестанет ловить ошибку «посчитали не то».
        return len(self._items)

    def nth(self, index: int):
        return self._items[index]

    async def click(self, **_: object) -> None:
        return None

    async def get_attribute(self, name: str) -> str:
        return "chat-messages___chat-messages-1-77"


class FakeKeyboard:
    def __init__(self, pressed: list[str]) -> None:
        self.pressed = pressed

    async def press(self, key: str) -> None:
        self.pressed.append(key)


class FakePage:
    """Страница Discord: поля ввода, кнопка вложения и отправка."""

    def __init__(self, *, with_input: bool = False, input_works: bool = True) -> None:
        self.inputs = [FakeInput(works=input_works)] if with_input else []
        self.chooser = FakeChooser()
        self.pressed: list[str] = []
        self.keyboard = FakeKeyboard(self.pressed)
        self.waited: list[tuple[str, object]] = []
        self.clicked: list[tuple[str, object]] = []

    def locator(self, selector: str) -> FakeLocator:
        if selector == "input[type=file]":
            return FakeLocator(self.inputs)
        return FakeLocator([])

    def expect_file_chooser(self, timeout: int = 0):
        class _Context:
            def __init__(self, chooser: FakeChooser) -> None:
                self.value = _Awaitable(chooser)

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc: object) -> bool:
                return False

        return _Context(self.chooser)

    async def wait_for_function(
        self, script: str, arg: object = None, **_: object
    ) -> None:
        self.waited.append((script, arg))
        return None

    async def evaluate(self, script: str, arg: object = None) -> object:
        self.clicked.append((script, arg))
        return ""

    async def wait_for_selector(self, selector: str, **_: object) -> None:
        return None

    async def wait_for_timeout(self, ms: int) -> None:
        return None


@pytest.fixture()
def browser() -> DiscordBrowser:
    return DiscordBrowser(Path("data/discord_profile"), executable_path="chrome.exe")


@pytest.fixture()
def picture(tmp_path: Path) -> Path:
    target = tmp_path / "shot.png"
    target.write_bytes(b"\x89PNG\r\n\x1a\n")
    return target


# --- вложение --------------------------------------------------------------------


async def test_a_file_goes_into_the_file_field(browser, picture):
    """Если поле выбора файла есть на странице, файл кладём прямо в него."""
    page = FakePage(with_input=True)
    await browser._attach_file(page, picture)
    assert page.inputs[0].files == [str(picture)]
    assert page.chooser.files == []


async def test_without_a_field_the_file_dialog_is_opened(browser, picture):
    """Поля нет — жмём кнопку вложения и выбираем файл в диалоге."""
    page = FakePage()
    await browser._attach_file(page, picture)
    assert page.chooser.files == [str(picture)]
    # Кнопку вложения мы искали по подписи.
    assert any(script == ATTACH_CLICK_JS for script, _ in page.clicked)


async def test_a_broken_file_field_does_not_stop_the_send(browser, picture):
    """Поле есть, но не то: пробуем следующее, а не сдаёмся сразу."""
    page = FakePage(with_input=True, input_works=False)
    await browser._attach_file(page, picture)
    assert page.chooser.files == [str(picture)]


# --- отправка ---------------------------------------------------------------------


async def test_the_file_goes_with_the_caption(browser, picture, monkeypatch):
    """Подпись набирается в то же поле и уходит одним сообщением с файлом."""

    async def _prepare(page, guild_id, channel_id) -> None:
        return None

    typed: list[str] = []

    async def _type(page, chunk: str, attempts: int = 2) -> None:
        typed.append(chunk)

    monkeypatch.setattr(browser, "_prepare_chat", _prepare)
    monkeypatch.setattr(browser, "_type_and_verify", _type)

    page = FakePage(with_input=True)
    result = await browser._send_file(page, "", "1", picture, "вот, смотри")

    assert result["file"] == "shot.png"
    assert result["caption"] == "вот, смотри"
    assert typed == ["вот, смотри"]
    assert "Enter" in page.pressed
    # Вложение дождались в поле, и сообщение — в беседе.
    assert any(script == ATTACH_READY_JS for script, _ in page.waited)
    assert any(script == ATTACH_SENT_JS for script, _ in page.waited)


async def test_without_a_caption_the_file_goes_alone(browser, picture, monkeypatch):
    async def _prepare(page, guild_id, channel_id) -> None:
        return None

    monkeypatch.setattr(browser, "_prepare_chat", _prepare)
    page = FakePage(with_input=True)
    result = await browser._send_file(page, "", "1", picture, "")
    assert result["caption"] == ""
    assert "Enter" in page.pressed


async def test_a_missing_file_is_not_sent(browser, tmp_path):
    """Нет файла — отправки не происходит, и это сказано прямо."""
    from companion.channels.discord_browser import DiscordBrowserError

    with pytest.raises(DiscordBrowserError) as error:
        await browser.send_file("1", str(tmp_path / "нет.png"), "")
    assert "файла нет" in str(error.value)


async def test_the_lock_protects_the_composer(browser, picture):
    """Пока файл отправляется, второе письмо ждёт: поле ввода одно."""
    order: list[str] = []

    async def _send(name: str) -> None:
        async with browser._send_lock:
            order.append(f"{name}-взял")
            await asyncio.sleep(0)
            order.append(f"{name}-отпустил")

    await asyncio.gather(_send("первый"), _send("второй"))
    assert order in (
        ["первый-взял", "первый-отпустил", "второй-взял", "второй-отпустил"],
        ["второй-взял", "второй-отпустил", "первый-взял", "первый-отпустил"],
    )
