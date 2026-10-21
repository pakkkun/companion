"""Разбор выдачи DuckDuckGo: заголовок, ссылка и сниппет.

Разметку поисковика перерисовывают, поэтому парсер проверяется на настоящих
кусках страницы: если завтра у результата поменяется класс, тест это
покажет, а не молчаливый пустой список в её ответе.
"""

from __future__ import annotations

import pytest

from companion.browser import SEARCH_RESULTS_JS
from companion.channels.discord_browser import find_chrome

# Новая разметка: результат — article с data-testid, заголовок — result-title-a,
# сниппет — data-result="snippet".
NEW_RESULT = """
<article id="r1-0" data-testid="result">
  <div class="extras">
    <a href="https://en.bandainamcoent.eu/elden-ring/news" data-testid="result-extras-url-link"
       rel="noopener">https://en.bandainamcoent.eu</a>
  </div>
  <div><h2><a href="https://en.bandainamcoent.eu/elden-ring/news" data-testid="result-title-a"
      rel="noopener" target="_self"><span>ELDEN RING news | Bandai Namco Europe</span></a></h2></div>
  <div><div data-result="snippet"><div><span>Latest news about ELDEN RING:
      updates, patch notes, exclusive content.</span></div></div></div>
</article>
"""

# Похожие запросы лежат рядом с выдачей, но это не результаты.
RELATED = """
<div class="related-searches">
  <ol class="related-searches__list">
    <li class="related-searches__item"><a class="result__a related-searches__link"
      href="https://duckduckgo.com/?q=elden+ring+new+dlc&origin=related">elden ring new dlc?</a></li>
  </ol>
</div>
"""

# Старая разметка (без React): div.result с a.result__a и .result__snippet.
OLD_RESULT = """
<div class="result results_links results_links_deep web-result">
  <h2 class="result__title"><a class="result__a"
     href="https://en.wikipedia.org/wiki/Elden_Ring">Elden Ring - Wikipedia</a></h2>
  <a class="result__snippet" href="https://en.wikipedia.org/wiki/Elden_Ring">Elden Ring is an
     action role-playing game developed by FromSoftware.</a>
</div>
"""


@pytest.fixture()
async def page():
    """Настоящий Chrome: разметку выдачи по-другому не проверишь."""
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


async def test_new_markup_is_parsed(page):
    """Новая разметка: заголовок, адрес и сниппет — на месте."""
    await page.set_content(f"<body>{NEW_RESULT}{RELATED}</body>")
    items = await page.evaluate(SEARCH_RESULTS_JS)
    assert len(items) == 1
    assert items[0]["title"] == "ELDEN RING news | Bandai Namco Europe"
    assert items[0]["url"] == "https://en.bandainamcoent.eu/elden-ring/news"
    assert "updates" in items[0]["text"]


async def test_old_markup_is_parsed(page):
    """Старая разметка тоже читается: разметка меняется, а не только ломается."""
    await page.set_content(f"<body>{OLD_RESULT}</body>")
    items = await page.evaluate(SEARCH_RESULTS_JS)
    assert len(items) == 1
    assert items[0]["title"] == "Elden Ring - Wikipedia"
    assert items[0]["url"] == "https://en.wikipedia.org/wiki/Elden_Ring"
    assert "action role-playing" in items[0]["text"]


async def test_related_searches_are_not_results(page):
    """«Похожие запросы» — это подсказки, а не найденные страницы."""
    await page.set_content(f"<body>{RELATED}</body>")
    items = await page.evaluate(SEARCH_RESULTS_JS)
    assert items == []
