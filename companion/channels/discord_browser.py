"""Discord через настоящий браузер, а не через API.

Почему так: Discord хорошо отличает запросы от аккаунта, которые идут не из
браузера, и закрывает отправку («private messages restricted», капча). Настоящий
веб-клиент с настоящим отпечатком — это ровно то, чем Discord не возмущается.

Окно браузера **видимое**. Если Discord потребует капчу, её решает человек, а не
код: обходить проверки автоматизации не нужно — достаточно один раз подтвердить
аккаунт в обычном окне. Ни пароля, ни кодов двухфакторной аутентификации сервис
не знает и не хранит: вход делает человек.

Профиль браузера — отдельный каталог в data/, поэтому сессия переживает
перезапуск сервиса, а аккаунт не смешивается с личными вкладками.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

APP_URL = "https://discord.com/app"
CHAT_URL = "https://discord.com/channels/@me/{channel_id}"
COMPOSER = "div[contenteditable='true'][role='textbox']"
MESSAGE_ITEM = "[data-list-item-id]"
CAPTCHA_FRAME = "iframe[src*='hcaptcha'], iframe[title*='captcha' i]"

# Куда искать установленный Chrome, если путь не задан в конфиге.
CHROME_PATHS = (
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    os.path.expandvars(
        r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"
    ),
)


class DiscordBrowserError(RuntimeError):
    """Что-то в окне браузера пошло не так."""


class DiscordBrowserCaptcha(DiscordBrowserError):
    """Discord показал проверку — её должен решить человек в окне."""


def find_chrome() -> str:
    """Путь к установленному Chrome; пустая строка — если браузера нет."""
    for path in CHROME_PATHS:
        if path and Path(path).exists():
            return path
    return ""


class DiscordBrowser:
    """Видимый Chrome, в котором она живёт в Discord.

    Окно одно на весь сервис: в нём она читает и пишет сама. Человек заходит
    туда только чтобы войти в аккаунт и, если попросят, подтвердить его.
    """

    def __init__(
        self,
        profile_dir: Path,
        executable_path: str | None = None,
        headless: bool = False,
    ) -> None:
        self.profile_dir = Path(profile_dir)
        self.executable_path = executable_path or find_chrome()
        self.headless = headless
        self._playwright: Any = None
        self._context: Any = None
        self._page: Any = None
        self.logged_in = False
        self.last_error = ""
        self._token = ""

    # --- запуск --------------------------------------------------------------

    async def start(self) -> bool:
        """Поднять окно браузера и открыть Discord."""
        if not self.executable_path:
            self.last_error = "не найден установленный Chrome"
            log.error("Discord: браузер не запущен — %s", self.last_error)
            return False
        from playwright.async_api import async_playwright

        self.profile_dir.mkdir(parents=True, exist_ok=True)
        self._playwright = await async_playwright().start()
        self._context = await self._playwright.chromium.launch_persistent_context(
            str(self.profile_dir),
            executable_path=self.executable_path,
            headless=self.headless,
            viewport={"width": 1400, "height": 900},
            args=["--disable-blink-features=AutomationControlled", "--no-first-run"],
        )
        pages = self._context.pages
        self._page = pages[0] if pages else await self._context.new_page()
        await self._page.goto(APP_URL, wait_until="domcontentloaded")
        log.info("Discord: окно браузера открыто (%s)", self.profile_dir)
        return True

    async def close(self) -> None:
        try:
            if self._context is not None:
                await self._context.close()
        except Exception as exc:  # noqa: BLE001 - закрытие не должно ронять сервис
            log.debug("Discord: окно браузера не закрылось: %s", exc)
        try:
            if self._playwright is not None:
                await self._playwright.stop()
        except Exception as exc:  # noqa: BLE001
            log.debug("Discord: playwright не остановился: %s", exc)
        self._context = None
        self._playwright = None
        self._page = None

    # --- вход и токен ---------------------------------------------------------

    async def token(self) -> str:
        """Токен аккаунта из окна: он свежий, его не нужно копировать руками."""
        if self._page is None:
            return self._token
        try:
            value = await self._page.evaluate(
                "() => window.localStorage.getItem('token') || ''"
            )
        except Exception as exc:  # noqa: BLE001 - страница могла переехать
            log.debug("Discord: не прочитала токен из окна: %s", exc)
            return self._token
        token = str(value or "")
        if token:
            self._token = token
            self.logged_in = True
        return token

    async def wait_for_login(self, wait_seconds: float = 300.0) -> bool:
        """Ждёт, пока человек войдёт в аккаунт в открытом окне.

        Возвращает True, если вход случился. Если нет — сервис продолжает
        работать: веб-канал и автономия от Discord не зависят.
        """
        deadline = time.monotonic() + wait_seconds
        while time.monotonic() < deadline:
            if await self.token():
                log.info("Discord: вошла в аккаунт из окна браузера")
                return True
            await asyncio.sleep(2)
        self.last_error = "не вошла в аккаунт"
        return False

    # --- отправка -------------------------------------------------------------

    async def send(self, channel_id: str, chunks: list[str]) -> dict[str, Any]:
        """Написать в канал как человек: открыть беседу, напечатать, отправить.

        Возвращает id отправленного сообщения — по нему потом можно поставить
        реакцию «принято» через обычный API.
        """
        page = self._page
        if page is None:
            raise DiscordBrowserError("окно браузера не открыто")
        if not self.logged_in:
            raise DiscordBrowserError("в окне нет входа в аккаунт")

        await page.goto(CHAT_URL.format(channel_id=channel_id), wait_until="domcontentloaded")
        try:
            await page.wait_for_selector(COMPOSER, timeout=30000)
        except Exception as exc:  # noqa: BLE001
            if await self._captcha_visible():
                raise DiscordBrowserCaptcha("Discord показал проверку в окне браузера") from exc
            raise DiscordBrowserError("не нашлось поле ввода в беседе") from exc

        before = await page.locator(MESSAGE_ITEM).count()
        composer = page.locator(COMPOSER).last
        for chunk in chunks:
            await composer.click()
            await composer.fill(chunk)
            await page.keyboard.press("Enter")
            await page.wait_for_timeout(400)

        try:
            await page.wait_for_function(
                "([n]) => document.querySelectorAll('[data-list-item-id]').length > n",
                arg=before,
                timeout=20000,
            )
        except Exception as exc:  # noqa: BLE001
            if await self._captcha_visible():
                raise DiscordBrowserCaptcha("Discord показал проверку в окне браузера") from exc
            raise DiscordBrowserError("сообщение не отправилось") from exc

        last = page.locator(MESSAGE_ITEM).last
        message_id = await last.get_attribute("data-list-item-id")
        return {"id": str(message_id or ""), "chunks": list(chunks)}

    async def _captcha_visible(self) -> bool:
        """Показана ли проверка: капча живёт в отдельном фрейме."""
        page = self._page
        if page is None:
            return False
        try:
            return await page.locator(CAPTCHA_FRAME).count() > 0
        except Exception:  # noqa: BLE001
            return False

    # --- состояние ------------------------------------------------------------

    def status(self) -> dict[str, Any]:
        """Состояние окна для панели."""
        return {
            "running": self._context is not None,
            "logged_in": self.logged_in,
            "error": self.last_error,
            "profile": str(self.profile_dir),
        }

    async def describe(self) -> dict[str, Any]:
        """Состояние окна плюс страница: видно, куда он сейчас смотрит."""
        data = self.status()
        page = self._page
        if page is None:
            return data
        try:
            data["url"] = page.url
            data["title"] = await page.title()
        except Exception:  # noqa: BLE001 - страница могла закрыться
            pass
        return data


__all__ = [
    "DiscordBrowser",
    "DiscordBrowserCaptcha",
    "DiscordBrowserError",
    "find_chrome",
]
