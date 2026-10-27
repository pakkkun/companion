"""Инструменты чтения извне: важно, чтобы они работали с кириллицей.

Реальный инцидент: User-Agent содержал «локальный ИИ-компаньон», HTTP-заголовки
обязаны быть ASCII, и любая лента падала целиком. Тест проверяет заголовок и разбор
русского XML — иначе инструмент выглядит сломанным только для русских лент.
"""

from __future__ import annotations

import httpx
import pytest

from companion.tools.builtin import BOOKS_API, NEWS_FEEDS, USER_AGENT


class _Resp:
    """Ответ HTTP без сети: те же методы, что читают инструменты."""

    def __init__(self, payload: str, status_code: int = 200) -> None:
        self.text = payload
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise httpx.HTTPStatusError(
                f"HTTP {self.status_code}", request=httpx.Request("GET", "http://x"), response=None
            )

    def json(self):  # noqa: ANN201
        import json

        return json.loads(self.text)


RSS = """
<?xml version="1.0" encoding="UTF-8"?>
<rss><channel><title>Лента</title>
<item><title>На венгерской авиабазе раскопали аварские захоронения</title><link>https://nplus1.ru/news/a</link></item>
<item><title><![CDATA[Психотерапия беременных повлияла на мозг младенцев]]></title><link>https://nplus1.ru/news/b</link></item>
<item><title><![CDATA[<b>Заголовок</b> с разметкой]]></title><link>https://nplus1.ru/news/c</link></item>
</channel></rss>
"""

BOOKS_JSON = (
    '{"docs":[{"title":"Сон смешного человека","author_name":["Фёдор Достоевский"],'
    '"first_publish_year":1877},{"title":"Bruno\'s Dream","author_name":["Iris Murdoch"],'
    '"first_publish_year":1968}]}'
)


@pytest.fixture()
def fake_http(monkeypatch):
    """Перехватывает оба GET-запроса инструментов и запоминает заголовки."""
    calls: list[dict] = []

    async def fake_get(self, url, **kwargs):  # noqa: ANN001
        """Асинхронный геттер: инструменты делают await client.get(...).

        Возвращаем себя, а не корутину: вызывающий код всё равно делает await.
        """
        calls.append({"url": url, "headers": kwargs.get("headers") or {}})
        return _Resp(BOOKS_JSON) if url == BOOKS_API else _Resp(RSS)

    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)
    return calls


def test_user_agent_is_ascii():
    """Заголовки HTTP не содержат кириллицу: иначе любой запрос падает целиком."""
    assert USER_AGENT.isascii()


async def test_read_news_parses_russian_titles(fake_http):
    from companion.tools.builtin import _register_web
    from companion.tools.registry import Registry

    registry = Registry()
    _register_web(registry)
    result = await registry.get("web.read_news").handler(source="nplus1", limit=5)
    assert result["source"] == "nplus1"
    titles = " ".join(result["items"])
    assert "венгерской авиабазе" in titles
    assert "мозг младенцев" in titles
    # Разметка внутри CDATA и тегов не должна попадать в заголовок
    assert "<b>" not in titles
    # Заголовок ушёл на сайт, а не локально собранный
    assert fake_http[0]["headers"]["User-Agent"] == USER_AGENT


async def test_find_books_parses_russian_authors(fake_http):
    from companion.tools.builtin import _register_web
    from companion.tools.registry import Registry

    registry = Registry()
    _register_web(registry)
    result = await registry.get("web.find_books").handler(query="сон", limit=2)
    assert result["books"][0]["title"] == "Сон смешного человека"
    assert result["books"][0]["authors"] == ["Фёдор Достоевский"]
    assert result["books"][0]["year"] == 1877


def test_feeds_are_real_urls():
    assert all(url.startswith("https://") for url in NEWS_FEEDS.values())
    assert "openlibrary.org" in BOOKS_API


# --- чтение X (Twitter) --------------------------------------------------------
# Ленты X мертвы: зеркала закрыты, отдают 404 или 451. Живая страница аккаунта
# видна без входа, поэтому читать её приходится тем же браузером, в котором она
# уже сидит в Discord.


class FakeReader:
    """Читалка страниц-заглушка: видно, какую страницу открыли и с каким скриптом."""

    def __init__(self, items: list[str] | None = None, ok: bool = True) -> None:
        self.available = True
        self.items = list(items or [])
        self.ok = ok
        self.calls: list[dict] = []

    async def read(self, url: str, **kwargs: object) -> dict:
        self.calls.append({"url": url, **kwargs})
        return {"ok": self.ok, "url": url, "title": "X", "items": list(self.items), "text": ""}


async def test_read_twitter_opens_the_account_page():
    """Аккаунт читается браузером: страница аккаунта и разбор постов."""
    from companion.tools.builtin import _register_web
    from companion.tools.registry import Registry

    registry = Registry()
    _register_web(registry)
    reader = FakeReader([{"title": "IGN", "text": "запуск состоялся", "images": []}])
    result = await registry.get("web.read_twitter").handler(
        account="IGN", limit=5, ctx={"reader": reader}
    )
    assert result["source"] == "x.com/IGN"
    assert "запуск состоялся" in result["items"][0]["text"]
    call = reader.calls[0]
    assert call["url"] == "https://x.com/IGN"
    # Посты рисуются скриптом: без ожидания и разбора страница пустая.
    assert call["wait_selector"] == "article"
    assert "article" in str(call["extract_js"])


async def test_read_twitter_without_browser_says_so():
    """Без окна браузера она не выдумывает посты: говорит, что читать нечем."""
    from companion.tools.builtin import _register_web
    from companion.tools.registry import Registry

    registry = Registry()
    _register_web(registry)
    result = await registry.get("web.read_twitter").handler(account="IGN", ctx={})
    assert result["ok"] is False
    assert result["reason"]


async def test_read_twitter_picks_a_known_account():
    """Ник не из списка: мусор — берём из списка, латиницу — как просили."""
    from companion.tools.builtin import _register_web, twitter_accounts
    from companion.tools.registry import Registry

    registry = Registry()
    _register_web(registry)
    reader = FakeReader([{"title": "", "text": "пост", "images": []}])
    await registry.get("web.read_twitter").handler(account="нет-такого", ctx={"reader": reader})
    assert reader.calls[0]["url"].removeprefix("https://x.com/") in twitter_accounts()


async def test_read_twitter_uses_its_own_parser():
    """У X свой разбор: к постам нужны ещё и картинки."""
    from companion.browser import POSTS_WITH_IMAGES_JS
    from companion.tools.builtin import _register_web
    from companion.tools.registry import Registry

    registry = Registry()
    _register_web(registry)
    reader = FakeReader([{"title": "IGN", "text": "пост", "images": []}])
    await registry.get("web.read_twitter").handler(account="IGN", ctx={"reader": reader})
    assert reader.calls[0]["extract_js"] == POSTS_WITH_IMAGES_JS


async def test_read_twitter_says_so_when_nothing_came():
    """Пустая лента — это поломка чтения, а не «постов нет»: она говорит об этом."""
    from companion.tools.builtin import _register_web
    from companion.tools.registry import Registry

    registry = Registry()
    _register_web(registry)
    reader = FakeReader([])
    result = await registry.get("web.read_twitter").handler(account="NASA", ctx={"reader": reader})
    assert result["ok"] is False
    assert "пуст" in result["reason"]
    # Что было на странице — видно: с этим можно разобраться.
    assert "note" in result


def test_twitter_accounts_come_from_config():
    """Аккаунты живут в конфиге: их можно менять без правки кода."""
    from companion.config import load_config
    from companion.tools.builtin import twitter_accounts

    assert twitter_accounts() == tuple(load_config().news.twitter_accounts)
    assert twitter_accounts()


def test_news_feeds_come_from_config():
    """Ленты новостей — из конфига; запасной список в коде — только на случай пустоты."""
    from companion.config import load_config
    from companion.tools.builtin import news_feeds

    assert news_feeds() == dict(load_config().news.feeds)
    assert news_feeds()


# --- поиск книг: длинная фраза и честная пустота ---------------------------------


def _books_client(monkeypatch, payload: str) -> list[dict]:
    """Каталог книг без сети: видно, каким запросом искали."""
    calls: list[dict] = []

    async def fake_get(self, url, **kwargs):  # noqa: ANN001
        calls.append({"url": url, "params": kwargs.get("params") or {}})
        return _Resp(payload)

    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)
    return calls


def test_query_terms_drops_service_words():
    """Из фразы остаются значащие слова: служебные только мешают каталогу."""
    from companion.tools.bookquery import query_terms

    terms = query_terms("книга про то, как читать людей в играх", ("книга", "про", "как", "в"), 4)
    assert terms == ["читать", "людей", "играх"]


async def test_find_books_shortens_a_long_phrase(monkeypatch):
    """Длинная фраза ищется по значащим словам: целиком она не находилась."""
    from companion.tools.builtin import _register_web
    from companion.tools.registry import Registry

    calls = _books_client(monkeypatch, BOOKS_JSON)
    registry = Registry()
    _register_web(registry)
    result = await registry.get("web.find_books").handler(
        query="книга про то, как читать людей в играх", limit=2
    )
    assert result["ok"] is True
    assert result["books"]
    asked = calls[0]["params"]["q"]
    assert len(asked.split()) <= 4
    assert "книги" not in asked


async def test_find_books_says_when_nothing_found(monkeypatch):
    """Пусто — значит пусто: она не выдумывает книги по теме."""
    from companion.tools.builtin import _register_web
    from companion.tools.registry import Registry

    _books_client(monkeypatch, '{"docs":[]}')
    registry = Registry()
    _register_web(registry)
    result = await registry.get("web.find_books").handler(query="выдуманная тема", limit=2)
    assert result["ok"] is False
    assert result["books"] == []
    assert "ничего не нашлось" in result["reason"]