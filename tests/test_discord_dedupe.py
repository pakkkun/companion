"""Защита от дублей в Discord.

Она повторяла одно и то же сообщение по пять раз: подтверждение доставки не
дождались, реплику клали в очередь на повтор — и она уходила снова и снова.
Здесь три проверки того, что повтор теперь невозможен:

- отправленное ищется во всей переписке, а не только в последнем сообщении;
- если Discord не нарисовал сообщение, но поле ввода опустело — считаем, что
  оно ушло, и не отправляем заново;
- повторная отправка (dedupe) не печатает текст заново, если он уже в беседе.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from companion.channels.discord_browser import DiscordBrowser, DiscordBrowserError


class FakeChatLocator:
    """Локатор-заглушка: последнее сообщение переписки."""

    def __init__(self, page: FakeChatPage) -> None:
        self.page = page

    @property
    def last(self) -> FakeChatLocator:
        return self

    async def click(self, **kwargs: object) -> None:
        return None

    async def count(self) -> int:
        return 0

    async def get_attribute(self, name: str) -> str | None:
        if not self.page.messages:
            return None
        return str(self.page.messages[-1]["id"])


class FakeChatKeyboard:
    """Клавиатура-заглушка: Enter отправляет, а список пополняется."""

    def __init__(self, page: FakeChatPage) -> None:
        self.page = page

    async def type(self, text: str, delay: int = 0) -> None:
        self.page.field += text
        self.page.typed.append(text)

    async def press(self, key: str) -> None:
        self.page.pressed.append(key)
        if key == "Control+A":
            self.page.selected = True
        elif key == "Delete":
            if self.page.selected:
                self.page.field = ""
                self.page.selected = False
        elif key == "Space":
            self.page.field += " "
        elif key == "Enter":
            text = self.page.field.strip()
            # Поле очищается всегда: Enter сработал. А вот рисует ли Discord
            # сообщение в списке — это уже отдельная удача.
            if not self.page.enter_works:
                return
            self.page.field = ""
            if text and self.page.draws_messages:
                self.page.messages.append(
                    {
                        "id": f"chat-messages___chat-messages-42-{len(self.page.messages) + 1}",
                        "text": text,
                    }
                )


class FakeChatPage:
    """Страница с перепиской: видно, что отправлено и что лежит в поле ввода."""

    def __init__(
        self,
        messages: list[dict[str, str]] | None = None,
        *,
        draws_messages: bool = True,
        enter_works: bool = True,
    ) -> None:
        self.url = "https://discord.com/channels/@me/42"
        self.messages = list(messages or [])
        self.draws_messages = draws_messages
        self.enter_works = enter_works
        self.field = ""
        self.selected = False
        self.typed: list[str] = []
        self.pressed: list[str] = []
        self.keyboard = FakeChatKeyboard(self)

    def locator(self, selector: str) -> FakeChatLocator:
        return FakeChatLocator(self)

    async def wait_for_selector(self, *args: object, **kwargs: object) -> None:
        return None

    async def wait_for_timeout(self, ms: int) -> None:
        return None

    async def goto(self, *args: object, **kwargs: object) -> None:
        return None

    async def wait_for_function(
        self, script: str, arg: str | None = None, **kwargs: object
    ) -> bool:
        if any(arg and arg in message["text"] for message in self.messages):
            return True
        raise TimeoutError("не дождались сообщения в переписке")

    async def evaluate(self, script: str, arg: object = None) -> str:
        if "needles" in script:
            # _existing_message_id: есть ли такое сообщение уже в беседе.
            needles = arg if isinstance(arg, list) else [arg]
            for message in reversed(self.messages):
                if any(needle and needle in message["text"] for needle in needles):
                    return str(message["id"])
            return ""
        if "chat-messages___chat-messages-" in script:
            # _wait_for_message: ищем по всей переписке, а не только последнее.
            for message in self.messages:
                if arg and arg in message["text"]:
                    return str(message["id"])
            return ""
        if "isFailed" in script:
            # _message_failed: сообщение доставлено.
            return ""
        if 'data-list-item-id="' in script:
            # _sent_text: что Discord показал в переписке.
            for message in self.messages:
                if message["id"] == arg:
                    return str(message["text"])
            return ""
        if "textContent" in script:
            return self.field
        if "innerText" in script:
            return self.field
        return ""


def make_browser(tmp_path: Path) -> DiscordBrowser:
    browser = DiscordBrowser(profile_dir=tmp_path, typing_delay_ms=1, word_pause_ms=0)
    browser.message_pause_seconds = 0.0
    browser.logged_in = True
    return browser


@pytest.mark.asyncio()
async def test_wait_finds_message_that_is_not_the_last(tmp_path):
    """Он успел ответить, пока наше сообщение ещё не последнее.

    Проверка «только последнего сообщения» выглядела бы как «не дошло» —
    и реплику брали бы в очередь на повтор, хотя она ушла.
    """
    browser = make_browser(tmp_path)
    page = FakeChatPage(
        [
            {"id": "chat-messages___chat-messages-42-1", "text": "Я здесь"},
            {"id": "chat-messages___chat-messages-42-2", "text": "и я тут"},
        ]
    )

    found = await browser._wait_for_message(page, "Я здесь")

    assert found == "chat-messages___chat-messages-42-1"


@pytest.mark.asyncio()
async def test_cleared_field_means_the_message_went_out(tmp_path):
    """Discord не нарисовал сообщение, но поле очистилось — значит, ушло."""
    browser = make_browser(tmp_path)
    page = FakeChatPage(draws_messages=False)

    result = await browser._send(page, "", "42", ["Я здесь"])

    assert result["chunks"] == ["Я здесь"]
    assert page.field == ""


@pytest.mark.asyncio()
async def test_undrawn_and_untouched_field_is_an_error(tmp_path):
    """Если поле не опустело — Enter не сработал, отправки не было."""
    browser = make_browser(tmp_path)
    page = FakeChatPage(draws_messages=False, enter_works=False)

    with pytest.raises(DiscordBrowserError):
        await browser._send(page, "", "42", ["Я здесь"])


@pytest.mark.asyncio()
async def test_dedupe_does_not_send_the_same_text_again(tmp_path):
    """Повтор не должен печатать заново: сообщение уже в беседе."""
    browser = make_browser(tmp_path)
    page = FakeChatPage(
        [{"id": "chat-messages___chat-messages-42-7", "text": "Я здесь"}]
    )

    result = await browser._send(page, "", "42", ["Я здесь"], dedupe=True)

    assert result.get("duplicate") is True
    assert result["id"] == "7"
    assert page.typed == [], "текст не должен набираться заново"
    assert len(page.messages) == 1, "в переписке не должно появиться второго сообщения"


@pytest.mark.asyncio()
async def test_without_dedupe_the_text_is_sent_again(tmp_path):
    """Без флага повтор — обычное поведение: сообщение уходит ещё раз."""
    browser = make_browser(tmp_path)
    page = FakeChatPage(
        [{"id": "chat-messages___chat-messages-42-7", "text": "Я здесь"}]
    )

    result = await browser._send(page, "", "42", ["Я здесь"])

    assert not result.get("duplicate")
    assert len(page.messages) == 2
