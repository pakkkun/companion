"""Вкладки браузера: она открывает страницы, переключается и читает их.

Главное здесь — что рабочие вкладки (личная переписка и навигация по
серверам) закрывать нельзя: на них держится её связь с Discord. И что
разбор страницы общий, а не заточенный под один сайт.
"""

from __future__ import annotations

import sqlite3

from companion.browser import CARDS_JS, ActOptions, TabManager, page_cards
from companion.config import load_config
from companion.tools.builtin import _register_browser, browser_pages
from companion.tools.registry import Registry

CFG = load_config()


class FakeMouse:
    """Мышь страницы: клики и прокрутка, которые она отдаёт окну."""

    def __init__(self, page: FakePage) -> None:
        self.page = page

    async def click(self, x: float, y: float, button: str = "left", click_count: int = 1) -> None:
        self.page.mouse_calls.append((x, y, button, click_count))

    async def wheel(self, dx: float, dy: float) -> None:
        self.page.wheel_calls.append((dx, dy))


class FakeKeyboard:
    """Клавиатура страницы: печать и нажатие клавиш."""

    def __init__(self, page: FakePage) -> None:
        self.page = page

    async def type(self, text: str, delay: float = 0) -> None:
        self.page.typed.append(text)

    async def press(self, key: str) -> None:
        self.page.pressed.append(key)


class FakeLocator:
    """Элемент страницы: по нему можно кликнуть или навести."""

    def __init__(self, page: FakePage, selector: str) -> None:
        self.page = page
        self.selector = selector

    @property
    def first(self) -> FakeLocator:
        return self

    async def wait_for(self, state: str = "", **_: object) -> None:
        if self.selector in self.page.missing_selectors:
            raise TimeoutError(
                f"Locator.wait_for: Timeout 8000ms exceeded. {self.selector}"
            )
        self.page.waited.append((self.selector, state))

    async def scroll_into_view_if_needed(self, **_: object) -> None:
        self.page.scrolled.append(self.selector)

    async def click(self, button: str = "left", **_: object) -> None:
        self.page.clicks.append((self.selector, button))

    async def dblclick(self, **_: object) -> None:
        self.page.double_clicks.append(self.selector)

    async def hover(self, **_: object) -> None:
        self.page.hovers.append(self.selector)

    async def focus(self, **_: object) -> None:
        self.page.focused.append(self.selector)


class FakePage:
    """Вкладка-заглушка: видно, куда её увели и что с неё прочитали."""

    def __init__(self, url: str = "https://discord.com/channels/@me/1", title: str = "Discord") -> None:
        self.url = url
        self._title = title
        self.cards: list[dict[str, str]] = []
        # Поля и кнопки страницы: что она может нажать.
        self.controls: list[dict[str, str]] = []
        self.body = ""
        self.closed = False
        self.front = False
        self.goto_calls: list[str] = []
        # Виртуальные действия: что она нажала, напечатала и прокрутила.
        self.typed: list[str] = []
        self.pressed: list[str] = []
        self.clicks: list[tuple[str, str]] = []
        self.double_clicks: list[str] = []
        self.hovers: list[str] = []
        self.filled: list[tuple[str, str]] = []
        self.mouse_calls: list[tuple[float, float, str, int]] = []
        self.wheel_calls: list[tuple[float, float]] = []
        self.waited: list[tuple[str, str]] = []
        self.scrolled: list[str] = []
        self.focused: list[str] = []
        # Селекторы, которых на странице нет: ждать их — таймаут.
        self.missing_selectors: list[str] = []
        self.waits: list[int] = []
        self.mouse = FakeMouse(self)
        self.keyboard = FakeKeyboard(self)

    def locator(self, selector: str) -> FakeLocator:
        return FakeLocator(self, selector)

    async def fill(self, selector: str, text: str) -> None:
        self.filled.append((selector, text))

    async def wait_for_timeout(self, milliseconds: int) -> None:
        self.waits.append(milliseconds)

    async def goto(self, url: str, wait_until: str = "", **_: object) -> None:
        self.goto_calls.append(url)
        self.url = url

    async def title(self) -> str:
        return self._title

    async def evaluate(self, script: str, arg: object = None) -> object:
        if "CONTROLS_JS" in script:
            return list(self.controls)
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


# --- виртуальные действия ------------------------------------------------------


async def test_act_types_without_focusing_the_window():
    """Печать идёт в страницу: окно не выходит на передний план."""
    page = FakePage(url="https://example.com/", title="Пример")
    manager = TabManager(FakeContext([page]))
    result = await manager.act(action="type", selector="#q", text="привет")
    assert result["ok"] is True
    assert page.typed == ["привет"]
    # Поле должно получить фокус внутри страницы: иначе клавиши уходят в пустоту.
    assert page.clicks == [("#q", "left")]
    assert page.focused == ["#q"]
    assert not page.front


async def test_act_clicks_by_selector():
    """Клик по элементу: селектор, а не координаты."""
    page = FakePage(url="https://example.com/")
    manager = TabManager(FakeContext([page]))
    result = await manager.act(action="click", selector="button.send")
    assert result["ok"] is True
    assert page.clicks == [("button.send", "left")]
    assert page.scrolled == ["button.send"]


async def test_act_clicks_by_coordinates():
    """Без селектора клик идёт по координатам окна."""
    page = FakePage(url="https://example.com/")
    manager = TabManager(FakeContext([page]))
    result = await manager.act(
        action="click", options=ActOptions(x=120, y=240)
    )
    assert result["ok"] is True
    assert page.mouse_calls == [(120.0, 240.0, "left", 1)]


async def test_act_presses_keys_by_name():
    """Клавиша называется по-человечески: «enter» — это Enter."""
    page = FakePage(url="https://example.com/")
    manager = TabManager(FakeContext([page]))
    await manager.act(action="press", key="enter")
    await manager.act(action="press", key="ctrl+a")
    assert page.pressed == ["Enter", "Control+A"]


async def test_act_does_not_type_where_people_write():
    """В Discord она не печатает: писать людям можно только по просьбе."""
    page = FakePage(url="https://discord.com/channels/@me/1")
    manager = TabManager(FakeContext([page]))
    result = await manager.act(
        action="type", text="привет", no_typing_hosts=["discord.com"]
    )
    assert result["ok"] is False
    assert page.typed == []


async def test_controls_list_real_selectors():
    """Список полей и кнопок: селекторы настоящие, а не выдуманные."""
    page = FakePage(url="https://duckduckgo.com/")
    page.controls = [
        {"selector": 'textarea[name="q"]', "kind": "field", "tag": "textarea"},
        {"selector": 'button[type="submit"]', "kind": "button", "tag": "button"},
    ]
    manager = TabManager(FakeContext([page]))
    result = await manager.controls()
    assert result["ok"] is True
    assert result["count"] == 2
    assert result["controls"][0]["selector"] == 'textarea[name="q"]'


async def test_act_points_to_controls_when_element_is_missing():
    """Не нашёлся элемент — отказ говорит, где искать селектор."""
    page = FakePage(url="https://duckduckgo.com/")
    page.missing_selectors.append("input[name=q]")
    manager = TabManager(FakeContext([page]))
    result = await manager.act(action="click", selector="input[name=q]")
    assert result["ok"] is False
    assert "browser.controls" in result["reason"]


async def test_act_refuses_unknown_action():
    """Незнакомое действие — отказ, а не догадка."""
    manager = TabManager(FakeContext([FakePage(url="https://example.com/")]))
    result = await manager.act(action="explode")
    assert result["ok"] is False
    assert result["reason"]


# --- инструменты ---------------------------------------------------------------


def _registry() -> Registry:
    registry = Registry()
    _register_browser(registry)
    return registry


def test_browser_tools_are_registered():
    registry = _registry()
    for name in (
        "browser.tabs",
        "browser.open",
        "browser.read",
        "browser.close",
        "browser.focus",
        "browser.act",
        "browser.controls",
    ):
        assert registry.get(name) is not None


async def test_browser_act_needs_no_permission():
    """Виртуальные действия в её браузере: разрешения не требуется.

    Инструмент не в списке verbal_authorization, поэтому шлюз выполняет его
    без слов человека — события идут в её страницу, а не в его окно.
    """
    from companion.tools.gateway import ToolGateway
    from companion.tools.registry import WRITE

    registry = _registry()
    tool = registry.get("browser.act")
    assert tool is not None
    assert tool.policy == WRITE
    page = FakePage(url="https://example.com/")
    manager = TabManager(FakeContext([page]))
    gateway = ToolGateway(
        registry,
        CFG.tool_policy,
        conn=sqlite3.connect(":memory:"),
        audit_enabled=False,
    )
    result = await gateway.execute(
        "browser.act",
        {"action": "type", "text": "привет"},
        user_request="",
        ctx={"tabs": manager, "policy": CFG.tool_policy},
    )
    assert result.ok is True
    assert page.typed == ["привет"]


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
