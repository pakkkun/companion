"""Инструменты интернета: новости, книги, поиск, посты X.

Только чтение и без ключей: источники — RSS-ленты, каталог книг и публичные
страницы.
"""

from __future__ import annotations

import logging
import random
import re
from typing import Any
from urllib.parse import quote_plus

from ...browser import POSTS_WITH_IMAGES_JS
from ..registry import READ, Registry
from .common import _tabs

log = logging.getLogger(__name__)


# Ссылка на пост X: из неё достаются ник и номер поста.
_TWEET_URL = re.compile(
    r"(?:https?://)?(?:www\.|mobile\.)?(?:twitter|x)\.com/([A-Za-z0-9_]{1,20})/status(?:es)?/(\d+)",
    re.IGNORECASE,
)


def _tweet_from_url(url: str) -> tuple[str, str] | None:
    """Ник и номер поста из ссылки. None — ссылка не на пост."""
    match = _TWEET_URL.search(str(url or "").strip())
    if not match:
        return None
    return match.group(1), match.group(2)


async def _tweet_from_embedder(source: str, handle: str, tweet_id: str) -> dict[str, Any]:
    """Спросить эмбеддер: fxtwitter отдаёт пост целиком, vxtwitter — в своём формате."""
    import httpx

    try:
        async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
            resp = await client.get(
                f"https://api.{source}.com/{handle}/status/{tweet_id}",
                headers={"User-Agent": USER_AGENT},
            )
            resp.raise_for_status()
            return resp.json()
    except Exception as exc:  # noqa: BLE001 - сеть может отказать
        log.info("Эмбеддер %s не ответил: %s", source, type(exc).__name__)
        return {}


async def _tweet_result(
    tweet: dict[str, Any], handle: str, tweet_id: str, ctx: Any, describe: str = ""
) -> dict[str, Any]:
    """Собрать ответ поста: текст, автор, дата и картинки."""
    from ...channels.attachments import describe_image, fetch_image, prepare_image, save_image

    author = tweet.get("author") or {}
    media = tweet.get("media") or {}
    urls = [str(item.get("url") or "") for item in (media.get("all") or [])][:3]
    if not urls:
        # Формат vxtwitter: картинки лежат отдельным списком.
        urls = [str(item) for item in (tweet.get("mediaURLs") or [])][:3]
    pictures: list[dict[str, Any]] = []
    for address in urls:
        if not address:
            continue
        fetched = await fetch_image(address)
        if fetched is None:
            continue
        data_bytes, kind = fetched
        data_bytes, filename = prepare_image(
            data_bytes, kind, f"x-{tweet_id}-{address.rsplit('/', 1)[-1].split('?')[0]}"
        )
        saved = save_image(data_bytes, filename)
        pictures.append({"url": address, "path": saved})
    if pictures and str(describe or "").strip():
        router = ctx.get("router")
        ask = str(describe).strip()
        for picture in pictures:
            fetched = await fetch_image(str(picture.get("url") or ""))
            if fetched is None:
                continue
            picture["description"] = await describe_image(router, fetched[0], ask=ask)
    screen_name = str(author.get("screen_name") or tweet.get("user_screen_name") or handle)
    return {
        "ok": True,
        "source": f"x.com/{screen_name}",
        "url": str(tweet.get("url") or tweet.get("tweetURL") or f"https://x.com/{handle}/status/{tweet_id}"),
        "text": str(tweet.get("text") or "").strip(),
        "author": str(author.get("name") or tweet.get("user_name") or screen_name),
        "handle": screen_name,
        "date": str(tweet.get("created_at") or tweet.get("date") or ""),
        "images": pictures,
    }


# Википедия с этого адреса отвечает 403 («robot policy»), поэтому источники другие:
# RSS-ленты новостей и каталог книг. Оба бесплатны и не требуют регистрации.
#
# Ленты подобраны по тону: наука, технологии, игры, спорт, стартапы. Новостные
# агентства (лента.ру, ТАСС) убраны — из них она читала только трагедии и
# санкции, и после этого весь её день был грустным.
NEWS_FEEDS = {
    "nplus1": "https://nplus1.ru/rss",
    "naked_science": "https://naked-science.ru/feed/",
    "habr": "https://habr.com/ru/rss/news/?fl=ru",
    "ixbt": "https://www.ixbt.com/export/news.rss",
    "vc": "https://vc.ru/rss",
    "3dnews": "https://3dnews.ru/news/rss/",
    "dtf": "https://dtf.ru/rss/",
    "championat": "https://www.championat.com/rss/news",
}


BOOKS_API = "https://openlibrary.org/search.json"


# Заголовки HTTP обязаны быть ASCII: кириллица в User-Agent роняет запрос целиком,
# и лента выглядит «сломанной», хотя сеть в порядке.
USER_AGENT = "companion/0.1 (local ai companion)"


# Правило для чтения снимка экрана живёт в machine.screen: им пользуются и
# инструмент, и её собственное «посмотреть на экран».
def news_feeds() -> dict[str, str]:
    """Ленты новостей: из конфига, а этот список — запасной.

    Ленты живут в config.yaml, чтобы их можно было менять, не трогая код.
    """
    from ...config import load_config

    feeds = dict(load_config().news.feeds)
    return feeds or dict(NEWS_FEEDS)


def twitter_accounts() -> tuple[str, ...]:
    """Аккаунты X, которые она читает."""
    from ...config import load_config

    return tuple(load_config().news.twitter_accounts)


def _clean_handle(account: str) -> str:
    """Ник аккаунта X: только буквы, цифры и подчёркивание.

    Иначе в адрес попадёт мусор от модели — и мы откроем чужую страницу.
    """
    raw = str(account or "").strip().lstrip("@")
    allowed = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_"
    handle = "".join(ch for ch in raw if ch in allowed)
    return handle[:15]


async def _posts_with_images(
    ctx: Any, items: list[Any], *, max_images: int = 5
) -> list[dict[str, Any]]:
    """Посты и их картинки: текст плюс то, что на картинках.

    Картинку она видит сама: байты уходят в модель, а в тексте поста остаётся
    её описание — как с вложениями в Discord.
    """
    from ...channels.attachments import describe_image, fetch_image, prepare_image, save_image

    router = (ctx or {}).get("router")
    out: list[dict[str, Any]] = []
    left = max(0, int(max_images))
    for item in items:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or "").strip()
        title = str(item.get("title") or "").strip()
        pictures: list[dict[str, Any]] = []
        for url in list(item.get("images") or [])[:left]:
            fetched = await fetch_image(str(url))
            if fetched is None:
                continue
            data, kind = fetched
            left -= 1
            # Имя с расширением и без webp: иначе Discord покажет иконку файла.
            data, filename = prepare_image(data, kind, f"x-{url.rsplit('/', 1)[-1].split('?')[0]}")
            saved = save_image(data, filename)
            description = await describe_image(router, data)
            pictures.append(
                {
                    "url": str(url),
                    "path": saved,
                    "description": description,
                    "mark": "[картинка из поста]" if description else "",
                }
            )
            if left <= 0:
                break
        post = {"title": title, "text": text, "images": pictures}
        if pictures:
            described = "; ".join(
                f"{p['description']}" for p in pictures if p.get("description")
            )
            if described:
                post["text"] = f"{text} [на картинках: {described}]".strip()
        out.append(post)
    return out


def _rss_text(xml: str, limit: int) -> list[str]:
    """Заголовки из RSS. Разбор — без внешних библиотек: ленты простые."""
    import html
    import re

    # <item> у некоторых лент с атрибутами («<item >»): жёсткий разбор
    # их молча терял, и лента выглядела пустой.
    items = re.findall(r"<item[^>]*>(.*?)</item>", xml, re.DOTALL)
    out: list[str] = []
    for item in items[:limit]:
        title = re.search(r"<title>(?:<!\[CDATA\[)?(.*?)(?:\]\]>)?</title>", item, re.DOTALL)
        link = re.search(r"<link>(?:<!\[CDATA\[)?(.*?)(?:\]\]>)?</link>", item, re.DOTALL)
        if not title:
            continue
        clean = html.unescape(re.sub(r"<[^>]+>", "", title.group(1))).strip()
        url = html.unescape(link.group(1).strip()) if link else ""
        out.append(f"{clean} — {url}" if url else clean)
    return out


def _register_web(registry: Registry) -> None:
    """Интернет: новости, книги, поиск, посты X и загрузка файлов."""
    _register_web_news(registry)
    _register_web_books(registry)
    _register_web_browser(registry)
    _register_web_twitter(registry)
    _register_web_download(registry)


def _register_web_news(registry: Registry) -> None:
    """Свежие новости из RSS-лент."""
    import httpx

    @registry.tool(
        "web.read_news",
        f"Прочитать свежие новости из RSS-лент ({', '.join(news_feeds())})",
        {
            "type": "object",
            "properties": {
                "source": {
                    "type": "string",
                    "description": f"лента: {' | '.join(news_feeds())}",
                },
                "limit": {"type": "integer", "description": "сколько заголовков, по умолчанию 5"},
            },
        },
        policy=READ,
        tags=["autonomy"],
    )
    async def web_read_news(source: str = "", limit: int = 5, **_: Any) -> dict[str, Any]:
        feeds = news_feeds()
        name = source if source in feeds else random.choice(list(feeds))
        async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
            resp = await client.get(feeds[name], headers={"User-Agent": USER_AGENT})
            resp.raise_for_status()
        return {"source": name, "items": _rss_text(resp.text, max(1, min(int(limit), 10)))}


def _register_web_books(registry: Registry) -> None:
    """Поиск книг в открытом каталоге."""
    import httpx

    @registry.tool(
        "web.find_books",
        "Найти книги по теме в открытом каталоге. Длинная фраза сокращается "
        "до значащих слов: «книга про то, как читать людей» ищется по словам "
        "«читать людей». Если по теме ничего не нашлось — так и говорится, "
        "выдумывать книги нельзя.",
        {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "тема или название, по-русски или по-английски"},
                "limit": {"type": "integer"},
            },
            "required": ["query"],
        },
        policy=READ,
        tags=["autonomy"],
    )
    async def web_find_books(query: str, limit: int = 3, **_: Any) -> dict[str, Any]:
        from ...config import load_config
        from ..bookquery import search_variants

        cfg = load_config()
        variants = search_variants(
            query, cfg.autonomy.book_query_stopwords, cfg.autonomy.book_query_terms
        )
        if not variants:
            return {
                "ok": False,
                "reason": "запрос пустой: нечего искать",
                "query": query,
                "books": [],
            }
        books: list[dict[str, Any]] = []
        used = variants[0]
        async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
            for variant in variants:
                resp = await client.get(
                    BOOKS_API,
                    params={
                        "q": variant,
                        "limit": max(1, min(int(limit), 8)),
                        "fields": "title,author_name,first_publish_year",
                    },
                    headers={"User-Agent": USER_AGENT},
                )
                resp.raise_for_status()
                docs = resp.json().get("docs") or []
                books = [
                    {
                        "title": doc.get("title"),
                        "authors": (doc.get("author_name") or [])[:3],
                        "year": doc.get("first_publish_year"),
                    }
                    for doc in docs
                ]
                used = variant
                if books:
                    break
        if not books:
            # Честный пустой ответ: выдумывать книги нельзя.
            return {
                "ok": False,
                "reason": f"по запросу «{used}» в каталоге ничего не нашлось",
                "query": query,
                "search": used,
                "books": [],
                "hint": "попробуй другие слова или ищи через web.search",
            }
        return {"ok": True, "query": query, "search": used, "books": books}


def _register_web_browser(registry: Registry) -> None:  # noqa: C901 - три близких инструмента
    """Поиск в интернете и чтение страницы браузером."""

    async def _search(tabs: Any, query: str, limit: int) -> dict[str, Any]:
        from ...browser import SEARCH_RESULTS_JS

        url = f"https://duckduckgo.com/?q={quote_plus(query)}"
        # Рабочая вкладка: одна на всё время. Через PageReader каждая выдача
        # открывала и закрывала вкладку — окно дёргалось на глазах.
        tab = await tabs.scratch()
        if tab is None:
            return {"ok": False, "reason": "не открылась рабочая вкладка"}
        opened = await tabs.open(url, tab=tab)
        if not opened.get("ok"):
            return opened
        data = await tabs.read(
            tab=tab,
            extract_js=SEARCH_RESULTS_JS,
            wait_selector="[data-testid='result']",
            limit=max(1, min(int(limit), 20)),
        )
        if not data.get("ok"):
            return data
        items = list(data.get("items") or data.get("cards") or [])
        if not items:
            return {
                "ok": False,
                "reason": "поиск ничего не вернул: страница не отрисовалась",
                "url": url,
            }
        return {"ok": True, "query": query, "url": url, "items": items}

    @registry.tool(
        "web.search",
        "Искать в интернете. Поисковик — DuckDuckGo: он отдаёт выдачу браузеру, "
        "а Google браузеру не доверяет. Возвращает заголовки, ссылки и короткие "
        "описания; читать найденное — инструментом browser.read.",
        {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "что ищем"},
                "limit": {"type": "integer", "description": "сколько результатов, по умолчанию 8"},
            },
            "required": ["query"],
        },
        policy=READ,
        tags=["autonomy"],
    )
    async def web_search(
        query: str = "", limit: int = 8, ctx: Any = None, **_: Any
    ) -> dict[str, Any]:
        tabs = _tabs(ctx)
        if tabs is None or not getattr(tabs, "available", False):
            return {"ok": False, "reason": "браузер не открыт"}
        text = str(query or "").strip()
        if not text:
            return {"ok": False, "reason": "нечего искать"}
        return await _search(tabs, text, limit)

    @registry.tool(
        "concept.study",
        "Изучить непонятное слово или название: найти в интернете, с чем оно "
        "связано, и запомнить. Это чужие сведения — она помечает их как web "
        "и не считает их своими. Выключено, если в конфиге concepts_web_enabled: false.",
        {
            "type": "object",
            "properties": {
                "subject": {"type": "string", "description": "что изучаем"},
                "limit": {"type": "integer", "description": "сколько результатов, по умолчанию 3"},
            },
            "required": ["subject"],
        },
        policy=READ,
        tags=["autonomy", "learning"],
    )
    async def concept_study(
        subject: str = "", limit: int = 3, ctx: Any = None, **_: Any
    ) -> dict[str, Any]:
        from ...cognition.concepts import ConceptLearner
        from ...config import load_config

        cfg = load_config()
        if not cfg.cognition.concepts_web_enabled:
            return {
                "ok": False,
                "reason": "изучение интернета выключено: concepts_web_enabled: false",
            }
        text = str(subject or "").strip()
        if not text:
            return {"ok": False, "reason": "нечего изучать"}
        conn = (ctx or {}).get("conn")
        if conn is None:
            return {"ok": False, "reason": "нет доступа к памяти"}
        tabs = _tabs(ctx)
        if tabs is None or not getattr(tabs, "available", False):
            return {"ok": False, "reason": "браузер не открыт"}
        found = await _search(tabs, text, max(1, min(int(limit), 8)))
        if not found.get("ok"):
            return found
        items = list(found.get("items") or [])
        learner = ConceptLearner(conn)
        learned: list[str] = []
        for item in items:
            title = str(item.get("title") or item.get("text") or "")
            description = str(item.get("description") or item.get("snippet") or "")
            body = " ".join(part for part in (title, description) if part).strip()
            if not body:
                continue
            result = learner.learn_text(body, source="web")
            learned.extend(str(word) for word in result.get("new") or [])
            if title:
                learner.teach(text, title, source="web", confidence=0.5)
        stats = learner.stats()
        return {
            "ok": True,
            "subject": text,
            "results": len(items),
            "new_words": len(set(learned)),
            "concepts": stats["concepts"],
            "note": "это пересказ интернета, а не её собственный опыт",
        }

    @registry.tool(
        "web.read_page",
        "Открыть страницу в браузере и прочитать её: заголовки или текст.",
        {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "адрес страницы, http или https"},
                "selector": {
                    "type": "string",
                    "description": "необязательно: css-селектор нужных элементов",
                },
                "limit": {"type": "integer", "description": "сколько заголовков, по умолчанию 20"},
            },
            "required": ["url"],
        },
        policy=READ,
        tags=["autonomy"],
    )
    async def web_read_page(
        url: str, selector: str = "", limit: int = 20, ctx: Any = None, **_: Any
    ) -> dict[str, Any]:
        reader = (ctx or {}).get("reader")
        if reader is None or not getattr(reader, "available", False):
            return {"ok": False, "reason": "браузер не открыт"}
        # С прокруткой: картинки на странице подгружаются лениво, и без прокрутки
        # в разборе их нет.
        return await reader.read(url, selector=selector, limit=limit, scroll=True)


def _register_web_twitter(registry: Registry) -> None:
    """Посты X: лента аккаунта и отдельный пост по ссылке."""

    @registry.tool(
        "web.read_twitter",
        "Прочитать свежие посты из X (Twitter): страница аккаунта видна и без входа. "
        "Картинки постов тоже приходят — она их видит. Своего аккаунта и ленты в X "
        "у неё нет: читать можно чужие публичные страницы. Её список для листания "
        f"({len(twitter_accounts())}): {' | '.join(twitter_accounts())}.",
        {
            "type": "object",
            "properties": {
                "account": {
                    "type": "string",
                    "description": (
                        "аккаунт, любой публичный. Её список для листания: "
                        f"{' | '.join(twitter_accounts())}. Пусто — наугад из списка"
                    ),
                },
                "limit": {"type": "integer", "description": "сколько постов, по умолчанию 5"},
                "images": {
                    "type": "integer",
                    "description": "сколько картинок разглядеть, по умолчанию 5",
                },
            },
        },
        policy=READ,
        tags=["autonomy"],
    )
    async def web_read_twitter(
        account: str = "",
        limit: int = 5,
        images: int = 5,
        ctx: Any = None,
        **_: Any,
    ) -> dict[str, Any]:
        accounts = list(twitter_accounts())
        name = _clean_handle(account)
        if not name:
            if not accounts:
                return {"ok": False, "reason": "не заданы аккаунты X для чтения"}
            name = random.choice(accounts)
        # Её собственный аккаунт в X — это её же имя, и такой страницы у неё
        # нет: чужой с тем же именем отвечает чужими постами. Сказать про это
        # прямо лучше, чем молча открыть чужую страницу. Проверка идёт до
        # браузера: ответ «у тебя нет своего аккаунта» верен всегда.
        own = ""
        try:
            from ...config import load_config

            own = str(load_config().channel("discord").self_name or "").strip()
        except Exception:  # noqa: BLE001 - без конфига просто пропустим проверку
            own = ""
        if own and name.casefold() == own.casefold():
            return {
                "ok": False,
                "reason": (
                    f"«{name}» — это твоё имя, а своего аккаунта в X у тебя нет: "
                    "страница с таким именем чужая, и постов там не твоих. "
                    "Ленты у тебя тоже нет. Читай аккаунты из списка: "
                    + " | ".join(accounts[:10])
                ),
                "accounts": accounts,
            }
        reader = (ctx or {}).get("reader")
        if reader is None or not getattr(reader, "available", False):
            return {"ok": False, "reason": "браузер не открыт"}
        count = max(1, min(int(limit), 20))
        url = f"https://x.com/{name}"
        # Разбор свой: к постам нужны ещё и картинки. Лента подгружает их лениво,
        # поэтому страницу прокручиваем — иначе адресов картинок в разборе нет.
        data = await reader.read(
            url,
            extract_js=POSTS_WITH_IMAGES_JS,
            wait_selector="article",
            limit=count,
            raw=True,
            scroll=True,
        )
        if not data.get("ok"):
            return data
        items = list(data.get("items") or [])
        if not items:
            # Ничего не пришло: говорим об этом и показываем, что было
            # на странице. Молчаливый пустой список выглядит как «постов
            # нет», а на деле это поломка чтения.
            return {
                "ok": False,
                "reason": "лента X оказалась пустой",
                "title": str(data.get("title") or ""),
                "note": str(data.get("text") or "")[:400],
            }
        posts = await _posts_with_images(ctx, items, max_images=max(0, int(images)))
        return {"ok": True, "source": f"x.com/{name}", "items": posts}

    @registry.tool(
        "web.read_tweet",
        "Прочитать один пост X (Twitter) по ссылке: текст поста, автор, дата и "
        "картинка. Ссылка вида x.com/ник/status/номер — из неё делается "
        "запрос к эмбеддеру, а не к самому X: гостю X отдаёт страницу "
        "аккаунта вместо поста, и картинка не подгружается.",
        {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "ссылка на пост X"},
                "describe": {
                    "type": ["string", "boolean"],
                    "description": "описать картинку поста: вопрос своими словами; пусто — не разглядывать",
                },
            },
            "required": ["url"],
        },
        policy=READ,
    )
    async def web_read_tweet(
        url: str = "", describe: str = "", ctx: Any = None, **_: Any
    ) -> dict[str, Any]:
        parsed = _tweet_from_url(str(url or ""))
        if not parsed:
            return {
                "ok": False,
                "reason": "это не ссылка на пост X: нужен вид x.com/ник/status/номер",
            }
        handle, tweet_id = parsed
        # Эмбеддеры: fxtwitter отдаёт пост целиком, vxtwitter — другой формат
        # того же. Кто не ответил, спрашиваем следующего.
        for source in ("fxtwitter", "vxtwitter"):
            data = await _tweet_from_embedder(source, handle, tweet_id)
            if not data:
                continue
            tweet = data.get("tweet") or data
            if not tweet or not tweet.get("text"):
                continue
            return await _tweet_result(tweet, handle, tweet_id, ctx, str(describe or ""))
        return {"ok": False, "reason": "эмбеддер не отдал пост"}


def _register_web_download(registry: Registry) -> None:
    """Скачивание файла из интернета."""
    import httpx

    @registry.tool(
        "web.download",
        "Скачать файл из интернета и сохранить его: потом его можно отправить в Discord",
        {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "адрес файла, http или https"},
                "name": {
                    "type": "string",
                    "description": "имя файла, как сохранить (необязательно)",
                },
            },
            "required": ["url"],
        },
        policy=READ,
    )
    async def web_download(
        url: str, name: str = "", ctx: Any = None, **_: Any
    ) -> dict[str, Any]:
        from ...channels.attachments import prepare_image
        from ...config import load_config
        from ..files import save_download

        address = str(url or "").strip()
        if not address.startswith(("http://", "https://")):
            return {"ok": False, "reason": "нужен адрес http или https"}
        config = load_config()
        limit = int(config.channel("discord").max_file_mb) * 1024 * 1024
        try:
            async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
                resp = await client.get(address, headers={"User-Agent": USER_AGENT})
                resp.raise_for_status()
                data = resp.content
                kind = resp.headers.get("content-type", "").split(";")[0].strip().lower()
        except Exception as exc:  # noqa: BLE001 - сеть может отказать
            log.info("Файл не скачался: %s", type(exc).__name__)
            return {"ok": False, "reason": "не скачалось"}
        if not data:
            return {"ok": False, "reason": "файл пустой"}
        if len(data) > limit:
            return {"ok": False, "reason": f"файл слишком большой ({len(data) // 1024} КБ)"}
        filename = str(name or "").strip() or address.rstrip("/").rsplit("/", 1)[-1]
        if kind.startswith("image/"):
            # Картинка: имя с расширением и без webp, иначе Discord покажет
            # иконку файла вместо превью.
            data, filename = prepare_image(data, kind, filename)
        path = save_download(data, filename, config.root)
        if not path:
            return {"ok": False, "reason": "не сохранился"}
        return {"ok": True, "path": path, "size": len(data)}
