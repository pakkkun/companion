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