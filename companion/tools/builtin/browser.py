"""Инструменты вкладок браузера."""

from __future__ import annotations

import random
from typing import Any

from ...browser import ActOptions
from ..registry import READ, WRITE, Registry
from .common import _tabs


def browser_pages() -> tuple[str, ...]:
    """Страницы, которые она открывает сама, если адрес не назвали."""
    from ...config import load_config

    return tuple(load_config().browser_pages.pages)


def _selector_hint(selector: str) -> str:
    """Подсказка, какой селектор бы сработал.

    Модель сама придумывает селекторы и молча получает пустоту. Одна строка
    экономит ей круг и убирает целый класс бессмысленных ответов.
    """
    known = {
        "discord": "для Discord: «[data-list-item-id]»",
        "x.com": "для X: «article»",
        "twitter": "для X: «article»",
    }
    hints = [text for key, text in known.items() if key in selector.lower()]
    if not hints:
        hints = ["для Discord: «[data-list-item-id]», для X: «article»"]
    return "Подсказка: " + "; ".join(hints) + "."


def _register_browser(registry: Registry) -> None:
    """Вкладки браузера: она сама выбирает, что открыть, и читает это.

    Отдельный инструмент под каждый сайт не нужен: открыть страницу, прочитать
    и закрыть вкладку умеет любой браузер. Под X, новости или что-то ещё
    ничего дописывать не приходится.
    """
    _register_browser_tabs(registry)
    _register_browser_read(registry)
    _register_browser_window(registry)
    _register_browser_act(registry)


def _register_browser_tabs(registry: Registry) -> None:
    """Список вкладок и открытие страницы."""

    @registry.tool(
        "browser.tabs",
        "Список вкладок браузера: номер, заголовок, адрес",
        {"type": "object", "properties": {}},
        policy=READ,
        tags=["autonomy"],
    )
    async def browser_tabs(ctx: Any = None, **_: Any) -> dict[str, Any]:
        tabs = _tabs(ctx)
        if tabs is None or not getattr(tabs, "available", False):
            return {"ok": False, "reason": "браузер не открыт"}
        return {"ok": True, "tabs": await tabs.list_tabs()}

    @registry.tool(
        "browser.open",
        "Открыть страницу в браузере: новая вкладка или переход в уже открытую",
        {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": (
                        "адрес страницы, http или https. Пусто — открыть одну из "
                        f"её страниц: {' | '.join(browser_pages())}"
                    ),
                },
                "tab": {
                    "type": "integer",
                    "description": "номер вкладки из browser.tabs; 0 — новая",
                },
            },
        },
        policy=READ,
        tags=["autonomy"],
    )
    async def browser_open(
        url: str = "", tab: int = 0, ctx: Any = None, **_: Any
    ) -> dict[str, Any]:
        tabs = _tabs(ctx)
        if tabs is None or not getattr(tabs, "available", False):
            return {"ok": False, "reason": "браузер не открыт"}
        target = str(url or "").strip()
        if not target:
            pages = browser_pages()
            if not pages:
                return {"ok": False, "reason": "не задано, какие страницы открывать"}
            target = random.choice(list(pages))
        if int(tab or 0):
            return await tabs.open(target, tab=int(tab))
        # Без номера вкладки — в рабочую: новая вкладка в Chromium становится
        # активной, и окно выводится на экран. Рабочая вкладка тихая.
        return await tabs.open_in_scratch(target)


def _register_browser_read(registry: Registry) -> None:
    """Чтение вкладки: заголовок, карточки и текст страницы."""

    @registry.tool(
        "browser.read",
        "Прочитать вкладку: заголовок страницы и её карточки (посты, статьи, записи)",
        {
            "type": "object",
            "properties": {
                "tab": {"type": "integer", "description": "номер вкладки; 0 — последняя"},
                "selector": {
                    "type": "string",
                    "description": (
                        "необязательно: css-селектор карточек вместо article. "
                        "Для Discord — «[data-list-item-id]», для X — «article»"
                    ),
                },
                "limit": {"type": "integer", "description": "сколько карточек, по умолчанию 10"},
            },
        },
        policy=READ,
        tags=["autonomy"],
    )
    async def browser_read(
        tab: int = 0, selector: str = "", limit: int = 10, ctx: Any = None, **_: Any
    ) -> dict[str, Any]:
        tabs = _tabs(ctx)
        if tabs is None or not getattr(tabs, "available", False):
            return {"ok": False, "reason": "браузер не открыт"}
        data = await tabs.read(tab=int(tab or 0), selector=selector, limit=limit)
        if not data.get("ok"):
            return data
        # TabManager отдаёт карточки под ключом cards, а не items: смотрели
        # не туда — и чтение страниц всегда «не выходило», хотя текст рядом был.
        items = list(data.get("cards") or data.get("items") or [])
        if items:
            return {**data, "items": items}
        # Карточек нет, но текст страницы есть: это чтение, а не пустота.
        # В тексте может быть мусор от интерфейса — поэтому вместе с ним
        # отдаём подсказку, какой селектор дал бы чистые карточки.
        page_text = str(data.get("text") or "").strip()
        if page_text:
            return {
                **data,
                "ok": True,
                "items": [],
                "text": page_text,
                "note": "карточек не нашлось, вот текст страницы целиком",
                "hint": _selector_hint(str(selector or "")),
            }
        # Пусто — это не «прочитала»: страница может быть пустой, а может
        # не подошёл селектор. Молчаливый пустой список она принимала за
        # прочитанное и отвечала не по тому разговору.
        return {
            "ok": False,
            "reason": (
                "прочитать не вышло: по этому селектору ничего не нашлось. "
                "Страница может быть пустой, а может селектор не подошёл. "
                + _selector_hint(str(selector or ""))
            ),
            "title": str(data.get("title") or ""),
            "text": str(data.get("text") or "")[:400],
            "hint": _selector_hint(str(selector or "")),
        }


def _register_browser_window(registry: Registry) -> None:
    """Окно браузера: поля и кнопки, фокус и закрытие вкладки."""

    @registry.tool(
        "browser.controls",
        (
            "Показать поля, кнопки и ссылки страницы с готовыми селекторами: "
            "чтобы напечатать или нажать, не угадывая разметку"
        ),
        {
            "type": "object",
            "properties": {
                "tab": {"type": "integer", "description": "номер вкладки; 0 — последняя"},
                "limit": {
                    "type": "integer",
                    "description": "сколько элементов показать, по умолчанию 40",
                },
            },
        },
        policy=READ,
        tags=["autonomy"],
    )
    async def browser_controls(
        tab: int = 0, limit: int = 40, ctx: Any = None, **_: Any
    ) -> dict[str, Any]:
        """Интерактивные элементы страницы: что можно нажать и куда печатать.

        Селекторы настоящие: сняты с самой страницы. Угадывать разметку
        («input[name=q]», «#search_form_input») она не умеет — на DuckDuckGo
        поле поиска оказалось ``textarea[name=q]``, и четыре попытки подряд
        промахнулись.
        """
        tabs = _tabs(ctx)
        if tabs is None or not getattr(tabs, "available", False):
            return {"ok": False, "reason": "браузер не открыт"}
        return await tabs.controls(tab=int(tab or 0), limit=limit)

    @registry.tool(
        "browser.focus",
        "Переключить окно браузера на вкладку, чтобы человек её увидел",
        {
            "type": "object",
            "properties": {
                "tab": {"type": "integer", "description": "номер вкладки; 0 — последняя"},
            },
        },
        policy=READ,
        tags=["autonomy"],
    )
    async def browser_focus(tab: int = 0, ctx: Any = None, **_: Any) -> dict[str, Any]:
        tabs = _tabs(ctx)
        if tabs is None or not getattr(tabs, "available", False):
            return {"ok": False, "reason": "браузер не открыт"}
        return await tabs.focus(tab=int(tab or 0))

    @registry.tool(
        "browser.close",
        "Закрыть вкладку браузера (только ту, что открыла она сама)",
        {
            "type": "object",
            "properties": {
                "tab": {"type": "integer", "description": "номер вкладки; 0 — последняя"},
            },
        },
        policy=WRITE,
        tags=["autonomy"],
    )
    async def browser_close(tab: int = 0, ctx: Any = None, **_: Any) -> dict[str, Any]:
        tabs = _tabs(ctx)
        if tabs is None or not getattr(tabs, "available", False):
            return {"ok": False, "reason": "браузер не открыт"}
        return await tabs.close(tab=int(tab or 0))


def _register_browser_act(registry: Registry) -> None:
    """Виртуальные действия в её браузере: клики, печать, клавиши, прокрутка."""

    @registry.tool(
        "browser.act",
        (
            "Виртуальное действие в её браузере: клик, печать, клавиша, "
            "прокрутка. Окно не фокусируется и курсор не двигается"
        ),
        {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "description": (
                        "что сделать: click | double_click | right_click | hover | "
                        "type | fill | press | scroll | wait"
                    ),
                },
                "tab": {"type": "integer", "description": "номер вкладки; 0 — последняя"},
                "selector": {
                    "type": "string",
                    "description": (
                        "css-селектор элемента: на что нажать, куда печатать. "
                        "Если нет — клик идёт по координатам x и y"
                    ),
                },
                "text": {"type": "string", "description": "текст для type или fill"},
                "key": {
                    "type": "string",
                    "description": (
                        "клавиша для press: Enter, Tab, Escape, ArrowDown, Control+A"
                    ),
                },
                "x": {"type": "number", "description": "координата клика по окну"},
                "y": {"type": "number", "description": "координата клика по окну"},
                "button": {
                    "type": "string",
                    "description": "какая кнопка мыши: left (по умолчанию), right, middle",
                },
                "dx": {"type": "number", "description": "прокрутка по горизонтали"},
                "dy": {"type": "number", "description": "прокрутка по вертикали"},
                "milliseconds": {
                    "type": "integer",
                    "description": "сколько ждать, если action = wait",
                },
            },
            "required": ["action"],
        },
        policy=WRITE,
        tags=["autonomy"],
    )
    async def browser_act(
        action: str = "",
        tab: int = 0,
        selector: str = "",
        text: str = "",
        key: str = "",
        ctx: Any = None,
        **options: Any,
    ) -> dict[str, Any]:
        """Клики и клавиши в её собственном окне.

        Разрешения не нужно: это её Chrome, события идут в страницу, а не в
        операционную систему. Правила (где печатать нельзя, сколько ждать)
        лежат в политике, а не здесь.
        """
        tabs = _tabs(ctx)
        if tabs is None or not getattr(tabs, "available", False):
            return {"ok": False, "reason": "браузер не открыт"}
        policy = ((ctx or {}).get("policy") or {}).get("browser_act") or {}
        if not policy.get("enabled", True):
            return {"ok": False, "reason": "виртуальные действия в браузере выключены"}
        timeout_ms = int(policy.get("act_timeout_ms") or 8000)
        max_text = int(policy.get("act_max_text") or 2000)
        payload = str(text or "")[:max_text]
        # Координаты, кнопка мыши, прокрутка и ожидание — отдельные поля схемы,
        # но держать их в сигнатуре нельзя: аргументов получается больше
        # десяти. Значения по умолчанию те же, что были у параметров.
        return await tabs.act(
            action=action,
            tab=int(tab or 0),
            selector=selector,
            text=payload,
            key=key,
            options=ActOptions(
                x=options.get("x"),
                y=options.get("y"),
                button=options.get("button", "left"),
                dx=options.get("dx", 0),
                dy=options.get("dy", 0),
                milliseconds=options.get("milliseconds", 500),
            ),
            timeout_ms=timeout_ms,
            no_typing_hosts=list(policy.get("act_no_typing_hosts") or []),
        )
