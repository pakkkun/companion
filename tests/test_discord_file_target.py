"""Куда уходит файл из Discord и что бывает, когда окно не готово.

Снимок экрана уходит в ту беседу, откуда пришла просьба. Поэтому Discord
должен уметь разобрать её идентификатор и не отправить файл, если окно
браузера не готово: человек решит, что снимок ушёл, а он не ушёл.
"""

from __future__ import annotations

import pytest

from companion.channels.discord import DiscordCompanion


class _FakeBrowser:
    """Окно Discord без настоящего браузера."""

    def __init__(self, ready: bool = True) -> None:
        self.ready = ready
        self.main_chat = "999"
        self.sent: list[dict] = []

    async def ensure_ready(self) -> bool:
        return self.ready

    async def send_file(
        self, channel_id: str, path: str, caption: str = "", guild_id: str = ""
    ) -> dict:
        self.sent.append(
            {"channel_id": channel_id, "path": path, "caption": caption, "guild_id": guild_id}
        )
        return {"id": "1", "file": "shot.png"}


def _companion(browser: _FakeBrowser) -> DiscordCompanion:
    """Discord без конфига и диалога: тут нужен только браузер."""
    bot = DiscordCompanion.__new__(DiscordCompanion)
    bot.browser = browser
    bot._restricted_until = 0.0
    bot._last_sent_at = 0.0
    bot.min_send_interval_seconds = 0.0
    return bot


@pytest.mark.asyncio
async def test_the_file_goes_to_the_named_conversation():
    """chat_id вида «discord:<id>» — это конкретная беседа, а не «его личка»."""
    browser = _FakeBrowser()
    bot = _companion(browser)

    result = await bot.send_file(path="shot.png", caption="вот", chat_id="discord:12345")

    assert result["ok"] is True
    assert browser.sent[0]["channel_id"] == "12345"
    assert browser.sent[0]["caption"] == "вот"


@pytest.mark.asyncio
async def test_without_a_chat_id_the_file_goes_to_his_dm():
    """Без беседы — обычное правило: в его личку."""
    browser = _FakeBrowser()
    bot = _companion(browser)

    result = await bot.send_file(path="shot.png")

    assert result["ok"] is True
    assert browser.sent[0]["channel_id"] == "999"
    assert result["source"] == "его личка"


@pytest.mark.asyncio
async def test_a_conversation_of_another_channel_is_ignored():
    """chat_id не из Discord — это другая беседа, файл туда не отправить."""
    browser = _FakeBrowser()
    bot = _companion(browser)

    result = await bot.send_file(path="shot.png", chat_id="telegram:777")

    assert result["ok"] is True
    assert browser.sent[0]["channel_id"] == "999"


@pytest.mark.asyncio
async def test_a_closed_window_stops_the_send():
    """Окно не готово — файла не отправится: честный отказ лучше дубля."""
    browser = _FakeBrowser(ready=False)
    bot = _companion(browser)

    result = await bot.send_file(path="shot.png", chat_id="discord:12345")

    assert result["ok"] is False
    assert "не готово" in result["reason"]
    assert browser.sent == []
