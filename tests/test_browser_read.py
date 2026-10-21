"""Чтение вкладки браузера: карточки и текст страницы.

Раньше инструмент смотрел в ключ items, а TabManager отдаёт cards: чтение
страниц всегда «не выходило», хотя страница была прочитана.
"""

from __future__ import annotations

import pytest

from companion.tools.builtin import _register_browser
from companion.tools.registry import Registry


class FakeTabs:
    """Вкладки-заглушка: отдают то, что отдаёт настоящий TabManager."""

    available = True

    def __init__(self, payload: dict) -> None:
        self.payload = payload

    async def read(self, tab: int = 0, selector: str = "", limit: int = 10) -> dict:
        return {**self.payload, "ok": True, "tab": tab}


@pytest.fixture()
def tool():
    registry = Registry()
    _register_browser(registry)
    return registry.get("browser.read")


async def test_cards_are_returned(tool):
    """Карточки страницы доезжают до неё."""
    tabs = FakeTabs({"title": "Статья", "url": "https://example.org", "cards": ["Заголовок: текст"]})
    result = await tool.handler(tab=1, ctx={"tabs": tabs})
    assert result["ok"] is True
    assert result["items"] == ["Заголовок: текст"]


async def test_plain_text_is_a_read_too(tool):
    """Карточек нет, но текст страницы есть — это чтение, а не пустота."""
    tabs = FakeTabs({"title": "Страница", "url": "https://example.org", "cards": [], "text": "просто текст"})
    result = await tool.handler(tab=1, ctx={"tabs": tabs})
    assert result["ok"] is True
    assert "просто текст" in result["text"]


async def test_an_empty_page_says_so(tool):
    """Страница без текста — честный отказ, а не молчание."""
    tabs = FakeTabs({"title": "Пусто", "url": "https://example.org", "cards": [], "text": ""})
    result = await tool.handler(tab=1, ctx={"tabs": tabs})
    assert result["ok"] is False
    assert "не вышло" in result["reason"]
