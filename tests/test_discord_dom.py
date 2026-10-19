"""Разбор страницы Discord: серверы и каналы должны отличаться от кнопок меню.

Разметка Discord меняется, поэтому парсеры проверяются на настоящем кусочке
страницы: если завтра у значка поменяется класс, тест это покажет, а не
молчаливый пустой список в её ответе.
"""

from __future__ import annotations

import pytest

from companion.channels.discord_browser import CHANNELS_JS, GUILDS_JS, find_chrome

# Куски настоящей разметки: левая полоса серверов и полоса каналов.
GUILD_NAV = """
<div role="treeitem" data-list-item-id="guildsnav___home">
  <span class="hiddenVisually">Личные сообщения</span>
</div>
<div role="treeitem" data-list-item-id="guildsnav___1561863508713283626">
  <span class="hiddenVisually">Сервер Zera</span>
  <div class="childWrapper" aria-hidden="true">СерверZ</div>
</div>
<div class="circleIconButton" role="treeitem" aria-label="Добавить сервер"
     data-list-item-id="guildsnav___create-join-button"></div>
<div class="circleIconButton" role="treeitem" aria-label="Путешествие"
     data-list-item-id="guildsnav___guild-discover-button"></div>
"""

CHANNEL_LIST = """
<div class="mainContent" role="button" data-list-item-id="channels___1561863509950730351"
     aria-label="Текстовые каналы (категория)">
  <h3 class="name">Текстовые каналы</h3>
</div>
<a href="/channels/1561863508713283626/1561863509950730353" role="link"
   data-list-item-id="channels___1561863509950730353" aria-label="основной (текстовый канал)">
  <div class="linkTop">
    <div role="img" aria-label="Текст icon" class="iconContainer"></div>
    <span class="hiddenVisually">Текст</span>
    <div class="name__2ea32 overflow" aria-hidden="true">
      <span class="text-md">основной</span>
    </div>
  </div>
</a>
<a role="button" data-list-item-id="channels___1561863509950730354"
   aria-label="Основной (голосовой канал)">
  <div class="name__2ea32 overflow" aria-hidden="true"><span>Основной</span></div>
</a>
"""


@pytest.fixture()
async def page():
    """Настоящий Chrome: разметку Discord по-другому не проверишь."""
    chrome = find_chrome()
    if not chrome:
        pytest.skip("Chrome не установлен")
    from playwright.async_api import async_playwright

    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=True, executable_path=chrome)
        context = await browser.new_context()
        tab = await context.new_page()
        yield tab
        await browser.close()


async def test_guilds_are_taken_from_the_navigation(page):
    """Настоящий сервер — тот, у чьего id число; кнопки меню — не серверы."""
    await page.set_content(f"<body>{GUILD_NAV}</body>")
    guilds = await page.evaluate(GUILDS_JS)
    assert guilds == [{"id": "1561863508713283626", "name": "Сервер Zera"}]


async def test_channels_are_only_text_ones(page):
    """Категории и голосовые — не каналы для текста: у них нет адреса."""
    await page.set_content(f"<body>{CHANNEL_LIST}</body>")
    channels = await page.evaluate(CHANNELS_JS)
    assert [channel["id"] for channel in channels] == ["1561863509950730353"]
    assert channels[0]["name"] == "основной"
