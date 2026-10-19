"""Вкладки браузера: она открывает страницы, переключается и читает их.

Главное здесь — что рабочие вкладки (личная переписка и навигация по
серверам) закрывать нельзя: на них держится её связь с Discord. И что
разбор страницы общий, а не заточенный под один сайт.
"""

from __future__ import annotations

from companion.browser import CARDS_JS, TabManager, page_cards
from companion.config import load_config
from companion.tools.builtin import _register_browser, browser_pages
from companion.tools.registry import Registry

CFG = load_config()


class FakePage:
    """Вкладка-заглушка: видно, куда её увели и что с неё прочитали."""

    def __init__(self, url: str = "https://discord.com/channels/@me/1", title: str = "Discord") -> None:
        self.url = url
        self._title = title
        self.cards: list[dict[str, str]] = []
        self.body = ""
        self.closed = False
        self.front = False
        self.goto_calls: list[str] = []

    async def goto(self, url: str, wait_until: str = "", **_: object) -> None:
        self.goto_calls.append(url)
        self.url = url

    async def title(self) -> str:
        return self._title

    async def evaluate(self, script: str, arg: object = None) -> object:
        if "querySelectorAll" in script:
            return list(self.cards)
        return None

    async def inner_text(self, selector: str) -> str:
        return self.body

    async def bring_to_front(self) -> None:
        self.front = True

    def is_closed(self) -> bool:
        return self.closed

    async def close(self) -> None:
        self.closed = True


class FakeContext:
    """Окно браузера: список вкладок."""

    def __init__(self, pages: list[FakePage] | None = None) -> None:
        self.pages: list[FakePage] = list(pages or [])

    async def new_page(self) -> FakePage:
        page = FakePage(url="about:blank", title="Новая вкладка")
        self.pages.append(page)
        return page


# --- вкладки ------------------------------------------------------------------


async def test_tabs_are_numbered_and_marked():
    """Рабочие вкладки и её собственные — видно, чем они отличаются."""
    work = FakePage()
    context = FakeContext([work])
    manager = TabManager(context)

    tabs = await manager.list_tabs()
    assert tabs[0]["own"] is False
    assert tabs[0]["url"].startswith("https://discord.com")

    await manager.open("https://x.com/NASA")
    tabs = await manager.list_tabs()
    assert len(tabs) == 2
    own = [tab for tab in tabs if tab["own"]]
    assert len(own) == 1
    assert own[0]["url"] == "https://x.com/NASA"


async def test_open_navigates_the_named_tab():
    """Названную вкладку можно перевести на другой адрес."""
    page = FakePage()
    context = FakeContext([page])
    manager = TabManager(context)
    await manager.list_tabs()  # вкладка получила номер
    result = await manager.open("https://x.com/NASA", tab=1)
    assert result["ok"] is True
    assert page.goto_calls == ["https://x.com/NASA"]
    # Вкладка не плодилась: та же самая.
    assert len(context.pages) == 1


async def test_open_refuses_odd_addresses():
    """Только обычные страницы: никаких file:// и прочего."""
    manager = TabManager(FakeContext())
    result = await manager.open("file:///C:/Windows/system.ini")
    assert result["ok"] is False


async def test_read_returns_cards():
    """Чтение вкладки: заголовок, адрес и сами карточки."""
    page = FakePage(url="https://x.com/NASA", title="NASA (@NASA) / X")
    page.cards = [{"title": "NASA", "text": "The aircraft lineup just keeps getting bigger"}]
    context = FakeContext([page])
    manager = TabManager(context)

    result = await manager.read(limit=5)
    assert result["ok"] is True
    assert result["title"] == "NASA (@NASA) / X"
    assert result["cards"] == ["NASA: The aircraft lineup just keeps getting bigger"]


async def test_read_falls_back_to_page_text():
    """Карточек нет — читается весь текст страницы, а не пустота."""
    page = FakePage()
    page.body = "Здесь пока пусто"
    manager = TabManager(FakeContext([page]))
    result = await manager.read()
    assert result["cards"] == []
    assert result["text"] == "Здесь пока пусто"


async def test_working_tabs_cannot_be_closed():
    """Личная переписка и навигация по серверам — не её вкладки: не закрыть."""
    work = FakePage()
    manager = TabManager(FakeContext([work]))
    await manager.list_tabs()
    result = await manager.close(tab=1)
    assert result["ok"] is False
    assert not work.closed


async def test_own_tab_can_be_closed():
    """Свою вкладку она закрывает сколько хочет."""
    manager = TabManager(FakeContext())
    opened = await manager.open("https://x.com/NASA")
    result = await manager.close(tab=opened["tab"])
    assert result["ok"] is True
    assert manager._context.pages[0].closed


async def test_too_many_tabs_are_trimmed():
    """Вкладок много не становится: самая старая её закрывается."""
    manager = TabManager(FakeContext(), max_tabs=2)
    for account in ("NASA", "Nature", "arxiv"):
        await manager.open(f"https://x.com/{account}")
    own = [page for page in manager._context.pages if page.closed]
    assert len(own) == 1


async def test_focus_switches_the_window():
    """Переключиться на вкладку — значит показать её человеку."""
    page = FakePage()
    manager = TabManager(FakeContext([page]))
    await manager.list_tabs()
    result = await manager.focus(tab=1)
    assert result["ok"] is True
    assert page.front


# --- разбор страницы ----------------------------------------------------------


async def test_cards_are_read_from_the_page():
    """Общий разбор: заголовок карточки и её текст."""
    page = FakePage()
    page.cards = [{"title": "NASA", "text": "The aircraft lineup"}]
    assert await page_cards(page) == ["NASA: The aircraft lineup"]


async def test_cards_without_title_stay_readable():
    """Карточка без заголовка — просто текст."""
    page = FakePage()
    page.cards = [{"title": "", "text": "Просто текст"}]
    assert await page_cards(page) == ["Просто текст"]


# --- инструменты ---------------------------------------------------------------


def _registry() -> Registry:
    registry = Registry()
    _register_browser(registry)
    return registry


def test_browser_tools_are_registered():
    registry = _registry()
    for name in ("browser.tabs", "browser.open", "browser.read", "browser.close", "browser.focus"):
        assert registry.get(name) is not None


async def test_browser_tools_use_the_tabs_manager():
    manager = TabManager(FakeContext())
    registry = _registry()
    ctx = {"tabs": manager}
    opened = await registry.get("browser.open").handler(url="https://x.com/NASA", ctx=ctx)
    assert opened["ok"] is True
    listed = await registry.get("browser.tabs").handler(ctx=ctx)
    assert len(listed["tabs"]) == 1


async def test_browser_open_picks_a_page_from_the_config():
    """Адрес не назвали — берёт любой из своих, список в конфиге."""
    manager = TabManager(FakeContext())
    registry = _registry()
    result = await registry.get("browser.open").handler(url="", ctx={"tabs": manager})
    assert result["ok"] is True
    assert result["url"] in browser_pages()


async def test_browser_tools_without_browser_say_so():
    """Без окна браузера инструмент не выдумывает вкладки."""
    registry = _registry()
    result = await registry.get("browser.tabs").handler(ctx={})
    assert result["ok"] is False
    assert result["reason"]


def test_browser_pages_come_from_the_config():
    """Страницы живут в конфиге: их можно менять без правки кода."""
    assert browser_pages() == tuple(CFG.browser_pages.pages)
    assert browser_pages()


def test_common_parser_is_used_for_cards():
    """Разбор один на все сайты: под X, новости или что-то ещё."""
    assert "article" in CARDS_JS
    assert "querySelectorAll" in CARDS_JS
