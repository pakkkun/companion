"""Встроенные инструменты компаньона.

Здесь только безопасные по умолчанию действия: время, память, веб, браузер,
Discord, её файлы и наблюдение. Действия с доступом к файлам закрыты
песочницей из политики: писать можно только в свою папку.

Инструменты разложены по доменам: каждый модуль отвечает за свой круг
(время, память, картинки, интернет, браузер, Discord, заметки, экран и так
далее), а этот файл только собирает их вместе и регистрирует.
"""

from __future__ import annotations

from ..registry import Registry
from .browser import _register_browser, browser_pages
from .canvas import CANVAS_COLORS, _canvas_plan, _register_canvas
from .clock import _register_clock
from .common import activity_result_limit
from .control import _register_control
from .discord import _register_discord
from .empathy import _register_empathy
from .files import _register_files
from .images import _register_images, _resolve_profile
from .machine import _register_machine
from .memory import _register_memory
from .notes import _register_notes
from .screen import _named_block, _register_screen
from .solo import _register_solo
from .steam import _register_steam
from .web import (
    BOOKS_API,
    NEWS_FEEDS,
    USER_AGENT,
    _clean_handle,
    _register_web,
    _tweet_from_url,
    news_feeds,
    twitter_accounts,
)


def register_all(registry: Registry) -> Registry:
    """Зарегистрировать все встроенные инструменты."""
    _register_clock(registry)
    _register_memory(registry)
    _register_images(registry)
    _register_empathy(registry)
    _register_web(registry)
    _register_browser(registry)
    _register_discord(registry)
    _register_notes(registry)
    _register_files(registry)
    _register_canvas(registry)
    _register_machine(registry)
    _register_solo(registry)
    _register_screen(registry)
    _register_control(registry)
    _register_steam(registry)
    return registry


__all__ = [
    "BOOKS_API",
    "CANVAS_COLORS",
    "NEWS_FEEDS",
    "USER_AGENT",
    "_canvas_plan",
    "_clean_handle",
    "_named_block",
    "_register_browser",
    "_register_discord",
    "_register_web",
    "_resolve_profile",
    "_tweet_from_url",
    "activity_result_limit",
    "browser_pages",
    "news_feeds",
    "register_all",
    "twitter_accounts",
]
