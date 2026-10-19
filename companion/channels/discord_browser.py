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
COMPOSER = (
    "div[contenteditable='true'][role='textbox'], "
    "div[contenteditable='true'][aria-label='Message'], "
    "form div[contenteditable='true']"
)
MESSAGE_ITEM = "[data-list-item-id]"
CAPTCHA_FRAME = "iframe[src*='hcaptcha'], iframe[title*='captcha' i]"

# Наблюдение за окном. Скрипт живёт в странице и следит за появлением новых
# сообщений: Discord показывает их как новые элементы списка, у каждого в
# data-list-item-id лежит id сообщения, а рядом — автор, текст и время.
# Всё, что было до «взведения», считается историей и не перескакивает в диалог.
WATCH_SCRIPT = """
(() => {
    if (window.__companionWatch) return 'уже слежу';
    const PREFIX = 'chat-messages___chat-messages-';
    const seen = new Set();
    let armed = false;
    let maxId = 0n;

    const readIds = (listId) => {
        const parts = listId.split('-');
        return {channel: parts[parts.length - 2] || '', message: parts[parts.length - 1] || ''};
    };

    const scan = () => {
        document.querySelectorAll('[data-list-item-id]').forEach((el) => {
            const listId = el.getAttribute('data-list-item-id') || '';
            if (!listId.startsWith(PREFIX)) return;
            if (seen.has(listId)) return;
            seen.add(listId);
            const ids = readIds(listId);
            let num = 0n;
            try { num = BigInt(ids.message); } catch (e) { return; }
            if (!armed) { if (num > maxId) maxId = num; return; }
            // Старое сообщение: id в Discord растёт, значит порядок известен.
            if (num <= maxId) return;
            maxId = num;
            const content = el.querySelector('[id^="message-content-"]');
            const time = el.querySelector('time');
            const author = el.querySelector('[class*="username"]');
            const text = content ? (content.innerText || '').trim() : '';
            if (!text) return;
            const payload = {
                id: ids.message,
                channel_id: ids.channel,
                author: author ? (author.innerText || '').trim() : '',
                content: text,
                ts: time ? (time.getAttribute('datetime') || '') : '',
            };
            try { window.__companionMessage(payload); } catch (e) { /* страница могла уйти */ }
        });
    };

    window.__companionWatch = {
        arm: () => {
            // Всё, что уже на экране, — история. Дальше считаем только новое.
            document.querySelectorAll('[data-list-item-id]').forEach((el) => {
                const listId = el.getAttribute('data-list-item-id') || '';
                if (!listId.startsWith(PREFIX)) return;
                const ids = readIds(listId);
                try {
                    const num = BigInt(ids.message);
                    if (num > maxId) maxId = num;
                } catch (e) { /* не сообщение */ }
            });
            armed = true;
            return true;
        },
    };

    new MutationObserver(scan).observe(document.body, {childList: true, subtree: true});
    setInterval(scan, 500);
    return 'слежу';
})()
"""

# Что страница расскажет о себе. Значения сессии не выгружаются: только длина
# токена и имена ключей — этого хватает, чтобы понять, где он лежит.
_PAGE_PROBES = {
    "origin": "() => location.origin",
    "local_storage_type": "() => typeof window.localStorage",
    "session_storage_type": "() => typeof window.sessionStorage",
    "in_frame": "() => (window.frameElement ? 'в фрейме' : 'верхнее окно')",
    "storage_props": (
        "() => Object.getOwnPropertyNames(window).filter(k => /storage/i.test(k)).join(',')"
    ),
    "token_len": (
        "() => { try { return String(window.localStorage.getItem('token') || '').length; }"
        " catch (e) { return 'err: ' + e.message; } }"
    ),
    "storage_keys": (
        "() => { try { return Object.keys(window.localStorage).join(','); }"
        " catch (e) { return 'err: ' + e.message; } }"
    ),
    "cookie_names": (
        "() => { try { return document.cookie.split(';').map(c => c.split('=')[0].trim())"
        ".join(','); } catch (e) { return 'err: ' + e.message; } }"
    ),
    "last_messages": (
        "() => Array.from(document.querySelectorAll("
        "'[data-list-item-id^=\"chat-messages___chat-messages-\"]')).slice(-3).map((el) => {"
        "const c = el.querySelector('[id^=\"message-content-\"]');"
        "return {id: el.getAttribute('data-list-item-id'),"
        " cls: el.className,"
        " ccls: c ? c.className : '',"
        " color: c ? getComputedStyle(c).color : '',"
        " text: (c ? c.innerText : '').slice(0, 60)};})"
    ),
}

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


class DiscordMessageNotDelivered(DiscordBrowserError):
    """Discord показал сообщение, но не доставил его: аккаунт ограничен."""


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
            # Playwright по умолчанию добавляет --no-sandbox: на Windows он не нужен,
            # а Chrome показывает из-за него предупреждение о неподдерживаемом флаге.
            ignore_default_args=["--no-sandbox"],
            args=["--no-first-run"],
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
        """Токен аккаунта из окна: он свежий, его не нужно копировать руками.

        Не у всех версий веб-клиента он лежит в localStorage, поэтому пустой
        результат — не беда: главное в окне — это вход, а не токен.
        """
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
        return token

    async def check_login(self) -> bool:
        """Вошла ли она в аккаунт: страница приложения, а не страница входа.

        Проверяем адрес, а не токен: токен нужен только шлюзу, а работать
        через окно она может и без него.
        """
        page = self._page
        if page is None:
            return False
        try:
            url = page.url
        except Exception:  # noqa: BLE001
            return False
        self.logged_in = "/login" not in url and "discord.com/channels" in url
        return self.logged_in

    async def wait_for_login(self, wait_seconds: float = 300.0) -> bool:
        """Ждёт, пока человек войдёт в аккаунт в открытом окне.

        Возвращает True, если вход случился. Если нет — сервис продолжает
        работать: веб-канал и автономия от Discord не зависят.
        """
        deadline = time.monotonic() + wait_seconds
        while time.monotonic() < deadline:
            if await self.check_login():
                log.info("Discord: вошла в аккаунт в окне браузера")
                return True
            await asyncio.sleep(2)
        self.last_error = "не вошла в аккаунт"
        return False

    # --- чтение входящих из окна ------------------------------------------------

    async def watch_messages(self, handler: Any) -> None:
        """Включает наблюдение за новыми сообщениями прямо в окне.

        handler получает словарь: id, channel_id, author, content, ts. Это
        замена шлюзу: токен не нужен, а сообщения приходят из настоящего
        веб-клиента.
        """
        page = self._page
        if page is None:
            return
        try:
            await page.expose_function("__companionMessage", handler)
        except Exception as exc:  # noqa: BLE001 - уже навешано или страница ушла
            log.debug("Discord: не получилось подписаться на окно: %s", exc)
        await self.install_watch()

    async def install_watch(self) -> None:
        """Вешает наблюдение в страницу (после каждой перезагрузки — заново)."""
        page = self._page
        if page is None:
            return
        try:
            await page.evaluate(WATCH_SCRIPT)
        except Exception as exc:  # noqa: BLE001 - страница могла переехать
            log.debug("Discord: наблюдение за окном не поставилось: %s", exc)

    async def arm_watch(self, max_wait_ms: int = 8000) -> None:
        """Отмечает всё, что видно на экране, как историю.

        Сначала ждём, пока переписка перестанет меняться: значит, история
        доехала и её можно принять за прошлое. Дальше в диалог попадает
        только то, что пришло после.
        """
        page = self._page
        if page is None:
            return
        try:
            stable = 0
            last = -1
            waited = 0
            while waited < max_wait_ms:
                count = await page.evaluate(
                    "() => document.querySelectorAll("
                    "'[data-list-item-id^=\"chat-messages___chat-messages-\"]').length"
                )
                if count == last:
                    stable += 1
                    if stable >= 2:
                        break
                else:
                    stable = 0
                last = count
                await page.wait_for_timeout(400)
                waited += 400
            await page.evaluate("() => window.__companionWatch && window.__companionWatch.arm()")
        except Exception as exc:  # noqa: BLE001
            log.debug("Discord: не получилось взвести наблюдение: %s", exc)

    def current_channel_id(self) -> str:
        """Какая беседа сейчас открыта в окне (по адресу)."""
        page = self._page
        if page is None:
            return ""
        try:
            url = page.url
        except Exception:  # noqa: BLE001
            return ""
        marker = "/channels/@me/"
        if marker not in url:
            return ""
        tail = url.split(marker, 1)[1]
        return tail.split("/", 1)[0].split("?", 1)[0]

    async def open_chat(self, channel_id: str) -> bool:
        """Открыть беседу в окне, если она ещё не открыта."""
        page = self._page
        if page is None:
            return False
        if self.current_channel_id() == str(channel_id):
            return True
        try:
            await page.goto(CHAT_URL.format(channel_id=channel_id), wait_until="domcontentloaded")
        except Exception as exc:  # noqa: BLE001
            log.debug("Discord: не открылась беседа %s: %s", channel_id, exc)
            return False
        await self.install_watch()
        await self.arm_watch()
        return True

    async def show_typing(self, channel_id: str) -> bool:
        """Показать «печатает…» как человек: просто коснуться поля ввода.

        Discord показывает индикатор по событиям ввода, поэтому настоящий
        пробел с последующим удалением — ровно то, что делает человек.
        """
        page = self._page
        if page is None or not self.logged_in:
            return False
        if self.current_channel_id() != str(channel_id):
            return False  # не будем уводить окно в другую беседу
        try:
            composer = page.locator(COMPOSER).last
            await composer.click(timeout=5000)
            await page.keyboard.type(" ")
            await page.keyboard.press("Backspace")
            return True
        except Exception as exc:  # noqa: BLE001
            log.debug("Discord: не показала «печатает…»: %s", exc)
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

        if self.current_channel_id() != str(channel_id):
            await page.goto(CHAT_URL.format(channel_id=channel_id), wait_until="domcontentloaded")
            await self.install_watch()
            # История этой беседы — не новость. Взводим наблюдение до набора
            # текста, чтобы то, что придёт во время ответа, она услышала.
            await self.arm_watch()
        try:
            await page.wait_for_selector(COMPOSER, timeout=30000)
        except Exception as exc:  # noqa: BLE001
            if await self._captcha_visible():
                raise DiscordBrowserCaptcha("Discord показал проверку в окне браузера") from exc
            raise DiscordBrowserError("не нашлось поле ввода в беседе") from exc

        composer = page.locator(COMPOSER).last
        for chunk in chunks:
            await composer.click()
            # Настоящий набор с клавиатуры: Discord не отправляет то, что не
            # «напечатали», — подстановка текста в поле для него пустая.
            await page.keyboard.type(chunk, delay=8)
            await page.keyboard.press("Enter")
            list_id = await self._wait_for_message(chunk)
            if not list_id:
                if await self._captcha_visible():
                    raise DiscordBrowserCaptcha("Discord показал проверку в окне браузера")
                raise DiscordBrowserError("сообщение не появилось в беседе")
            if await self._message_failed(list_id):
                # Discord показал сообщение, но отправить не смог: аккаунт
                # ограничен. Правду говорить — «доставлено» здесь неправда.
                raise DiscordMessageNotDelivered(
                    "Discord не доставил сообщение: аккаунт ограничен"
                )

        last = page.locator(MESSAGE_ITEM).last
        list_id = str(await last.get_attribute("data-list-item-id") or "")
        # В списке id выглядит как chat-messages___chat-messages-<канал>-<сообщение>
        message_id = list_id.rsplit("-", 1)[-1] if list_id else ""
        return {"id": message_id, "chunks": list(chunks)}

    async def _wait_for_message(self, chunk: str, timeout_ms: int = 20000) -> str:
        """Ждёт, пока отправленное сообщение появится в списке беседы.

        Проверяем не число элементов (список виртуализирован и может не
        вырасти), а сам текст последнего сообщения. Возвращает id элемента.
        """
        page = self._page
        if page is None:
            return ""
        needle = " ".join(chunk.split())[:60]
        try:
            await page.wait_for_function(
                """(text) => {
                    const items = document.querySelectorAll('[data-list-item-id]');
                    const last = items[items.length - 1];
                    if (!last) return false;
                    const body = last.querySelector('[id^="message-content-"]') || last;
                    return (body.innerText || '').replace(/\\s+/g, ' ').includes(text);
                }""",
                arg=needle,
                timeout=timeout_ms,
            )
        except Exception:  # noqa: BLE001 - просто не дождались
            return ""
        try:
            return str(
                await page.evaluate(
                    """(text) => {
                        const items = document.querySelectorAll(
                            '[data-list-item-id^="chat-messages___chat-messages-"]');
                        for (const el of items) {
                            const body = el.querySelector('[id^="message-content-"]') || el;
                            if ((body.innerText || '').replace(/\\s+/g, ' ').includes(text)) {
                                return el.getAttribute('data-list-item-id') || '';
                            }
                        }
                        return '';
                    }""",
                    needle,
                )
                or ""
            )
        except Exception:  # noqa: BLE001
            return ""

    async def _message_failed(self, list_id: str, wait_ms: int = 2000) -> bool:
        """Не доставил ли Discord сообщение: он красит такие красным (isFailed).

        Пока сообщение только нарисовано, ответа от сервера ещё нет — поэтому
        ждём и смотрим, не пометил ли его Discord.
        """
        page = self._page
        if page is None or not list_id:
            return False
        try:
            await page.wait_for_timeout(wait_ms)
            return bool(
                await page.evaluate(
                    """(id) => {
                        const el = document.querySelector('[data-list-item-id="' + id + '"]');
                        if (!el) return false;
                        const body = el.querySelector('[id^="message-content-"]');
                        return !!(body && body.className.includes('isFailed'));
                    }""",
                    list_id,
                )
            )
        except Exception as exc:  # noqa: BLE001
            log.debug("Discord: не получилось проверить доставку: %s", exc)
            return False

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

    async def screenshot(self) -> bytes:
        """Снимок окна: видно, что она видит сама и куда смотрит."""
        page = self._page
        if page is None:
            return b""
        try:
            return await page.screenshot(type="png")
        except Exception as exc:  # noqa: BLE001 - снимок не критичен
            log.debug("Discord: не получилось снять окно: %s", exc)
            return b""

    async def describe(self) -> dict[str, Any]:
        """Состояние окна плюс страница: видно, куда он сейчас смотрит."""
        data = self.status()
        page = self._page
        if page is None:
            return data
        await self.check_login()
        data["logged_in"] = self.logged_in
        try:
            data["url"] = page.url
        except Exception as exc:  # noqa: BLE001 - страница могла переехать
            data["url_error"] = str(exc)[:120]
        try:
            data["title"] = await page.title()
        except Exception as exc:  # noqa: BLE001
            data["title_error"] = str(exc)[:120]
        for name, expr in _PAGE_PROBES.items():
            try:
                data[name] = await page.evaluate(expr)
            except Exception as exc:  # noqa: BLE001
                data[f"{name}_error"] = str(exc)[:120]
        return data


__all__ = [
    "DiscordBrowser",
    "DiscordBrowserCaptcha",
    "DiscordBrowserError",
    "DiscordMessageNotDelivered",
    "find_chrome",
]
