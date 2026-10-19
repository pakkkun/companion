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
import random
import time
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

APP_URL = "https://discord.com/app"
CHAT_URL = "https://discord.com/channels/@me/{channel_id}"
GUILD_URL = "https://discord.com/channels/{guild_id}/{channel_id}"
# Сервер без канала: Discord сам откроет первый канал, а список каналов
# в боковой полосе станет виден.
GUILD_HOME_URL = "https://discord.com/channels/{guild_id}"
COMPOSER = (
    "div[contenteditable='true'][role='textbox'], "
    "div[contenteditable='true'][aria-label='Message'], "
    "form div[contenteditable='true']"
)
MESSAGE_ITEM = "[data-list-item-id]"
CHANNEL_ITEM = '[data-list-item-id^="channels___"]'
MESSAGE_LIST = '[data-list-item-id^="chat-messages___chat-messages-"]'
CAPTCHA_FRAME = "iframe[src*='hcaptcha'], iframe[title*='captcha' i]"

# Сколько ждать, пока отрисуется канал сервера.
SERVER_PAGE_TIMEOUT_MS = 20000
# Сколько ждать, пока страница отдаст содержимое.
PAGE_TIMEOUT_MS = 25000
# Типы каналов, куда можно писать: текстовый и объявления.
TEXT_CHANNEL_TYPES = (0, 5)

# Наблюдение за окном. Скрипт живёт в странице и следит за появлением новых
# сообщений: Discord показывает их как новые элементы списка, у каждого в
# data-list-item-id лежит id сообщения, а рядом — автор, текст и время.
# Всё, что было до «взведения», считается историей и не перескакивает в диалог.
WATCH_SCRIPT = r"""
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

    // Адрес канала: /channels/@me/<id> — личка, /channels/<сервер>/<канал> — нет.
    const guildOf = (pathname) => {
        const match = /^\/channels\/(\d+)\//.exec(pathname || '');
        return match ? match[1] : '';
    };

    const authorOf = (el) => {
        // Discord рисует имя только у первого сообщения в группе: у следующих
        // его нет, но ссылка на него остаётся в aria-labelledby. Без этого
        // половина сообщений приходит с пустым автором.
        const own = el.querySelector('[id^="message-username-"]');
        if (own) {
            const text = (own.innerText || own.textContent || '').trim();
            if (text) return text;
        }
        const labelled = el.getAttribute('aria-labelledby') || '';
        for (const ref of labelled.split(/\s+/)) {
            if (!ref.startsWith('message-username-')) continue;
            const node = document.getElementById(ref);
            if (!node) continue;
            const text = (node.innerText || node.textContent || '').trim();
            if (text) return text;
        }
        // Запасной путь: ближайшее сообщение выше, у которого имя есть.
        const item = el.closest('li') || el;
        let above = item.previousElementSibling;
        while (above) {
            const name = above.querySelector('[id^="message-username-"]');
            if (name) {
                const text = (name.innerText || name.textContent || '').trim();
                if (text) return text;
            }
            above = above.previousElementSibling;
        }
        return '';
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
            const author = authorOf(el);
            const text = content ? (content.innerText || '').trim() : '';
            if (!text) return;
            const payload = {
                id: ids.message,
                channel_id: ids.channel,
                author: author,
                content: text,
                ts: time ? (time.getAttribute('datetime') || '') : '',
                // Где это написано: личная переписка или серверный канал.
                // В чат пересылается только личка, поэтому канал известен сразу.
                guild: guildOf(location.pathname),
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
        "'[data-list-item-id^=\"chat-messages___chat-messages-\"]')).slice(-6).map((el) => {"
        "const c = el.querySelector('[id^=\"message-content-\"]');"
        "const u = el.querySelector('[id^=\"message-username-\"]');"
        "return {id: el.getAttribute('data-list-item-id'),"
        " user: u ? (u.innerText || '').trim() : '',"
        " text: (c ? c.innerText : '').slice(0, 60)};})"
    ),
}

# Запрос к API Discord изнутри страницы. Так он выглядит как запрос самого
# веб-клиента: тот же адрес, тот же токен из localStorage, тот же браузер.
# Снаружи такие запросы Discord метит как спам — внутри страницы нет.
API_GET_JS = r"""
async (path) => {
    let token = '';
    try { token = window.localStorage.getItem('token') || ''; } catch (e) { token = ''; }
    const headers = token ? {Authorization: token} : {};
    const resp = await fetch('/api/v10' + path, {headers: headers});
    if (!resp.ok) return {ok: false, status: resp.status};
    try { return {ok: true, status: resp.status, data: await resp.json()}; }
    catch (e) { return {ok: false, status: resp.status}; }
}
"""

# Серверы в левой полосе Discord: у каждого значка свой id.
# В id есть «guildsnav_» и лишние подчёркивания, а кнопки интерфейса
# («Добавить сервер», «Путешествие») лежат рядом с настоящими серверами.
# Настоящий сервер отличается тем, что его id — число.
GUILDS_JS = r"""
() => {
  const out = [];
  for (const el of document.querySelectorAll('[data-list-item-id^="guildsnav_"]')) {
    const raw = el.getAttribute('data-list-item-id') || '';
    const id = raw.replace('guildsnav_', '').replace(/^_+/, '');
    if (!/^\d+$/.test(id)) continue;   // кнопки интерфейса, а не серверы
    // Имя сервера лежит в скрытом span, рядом — аббревиатура (иконка).
    const hidden = el.querySelector('span:not([aria-hidden="true"])');
    const name = ((hidden ? hidden.innerText : el.innerText) || '').trim();
    out.push({id: id, name: name});
  }
  return out;
}
"""

# Каналы сервера в боковой полосе. Текстовый канал — это ссылка на
# /channels/<сервер>/<канал>; категории и голосовые каналы ссылок не имеют.
CHANNELS_JS = r"""
() => {
  const out = [];
  for (const el of document.querySelectorAll('a[data-list-item-id^="channels___"]')) {
    const href = el.getAttribute('href') || '';
    const parts = /\/channels\/(\d+)\/(\d+)/.exec(href);
    if (!parts) continue;   // голосовой канал или категория
    const nameEl = el.querySelector('div[class*="name__"]');
    const label = el.getAttribute('aria-label') || '';
    const name = ((nameEl ? nameEl.innerText : label) || '').trim();
    out.push({id: parts[2], name: name, label: label});
  }
  return out;
}
"""

# Сообщения открытого канала: то, что видно в окне.
MESSAGES_JS = r"""
() => {
  const nameOf = (el) => {
    const own = el.querySelector('[id^="message-username-"]');
    if (own) {
      const text = (own.innerText || own.textContent || '').trim();
      if (text) return text;
    }
    const labelled = el.getAttribute('aria-labelledby') || '';
    for (const ref of labelled.split(/\s+/)) {
      if (!ref.startsWith('message-username-')) continue;
      const node = document.getElementById(ref);
      if (!node) continue;
      const text = (node.innerText || node.textContent || '').trim();
      if (text) return text;
    }
    return '';
  };
  const out = [];
  document.querySelectorAll('[data-list-item-id^="chat-messages___chat-messages-"]')
    .forEach((el) => {
      const body = el.querySelector('[id^="message-content-"]');
      if (!body) return;
      const text = (body.innerText || '').trim();
      if (!text) return;
      const time = el.querySelector('time');
      out.push({
        author: nameOf(el),
        text: text,
        ts: time ? (time.getAttribute('datetime') || '') : '',
      });
    });
  return out;
}
"""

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


# Невидимые символы, которыми Discord помечает пустое поле: для сверки это
# то же самое, что пусто.
_INVISIBLE = "\ufeff\u200b\u200c\u200d\u00a0"


def _clean_field(text: str) -> str:
    """Убирает невидимые символы и хвостовые пробелы из текста поля."""
    for mark in _INVISIBLE:
        text = text.replace(mark, "")
    return text.strip()


def _same_text(got: str, want: str) -> bool:
    """Один и тот же ли текст, без оглядки на пробелы.

    Discord может вставить свои невидимые пробелы или переносы, а человек их
    не видит. Сравнивать без пробелов — иначе проверка ругается на верный
    текст и сообщение не уходит вовсе.
    """
    return "".join(got.split()) == "".join(want.split())


def _same_spacing(got: str, want: str) -> bool:
    """Тот же текст, но и пробелы на месте."""
    return " ".join(got.split()) == " ".join(want.split())


def _describe_difference(got: str, want: str) -> str:
    """Где именно разошлись тексты: с этого и видно, что набор сбился."""
    flat_got = "".join(got.split())
    flat_want = "".join(want.split())
    for index, (left, right) in enumerate(zip(flat_got, flat_want, strict=False)):
        if left != right:
            return (
                f"разница с {index}-го знака: в поле {left!r}, ждали {right!r}; "
                f"в поле начало {flat_got[:60]!r}"
            )
    return (
        f"в поле {len(flat_got)} знаков, ждали {len(flat_want)}; "
        f"начало {flat_got[:60]!r}"
    )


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
        typing_delay_ms: int = 70,
        typing_speed_factor: float = 1.5,
        typing_jitter: float = 0.7,
        word_pause_ms: int = 400,
        message_pause_seconds: float = 6.0,
    ) -> None:
        self.profile_dir = Path(profile_dir)
        self.executable_path = executable_path or find_chrome()
        self.headless = headless
        # Ритм набора: медленный и с разбросом. Быстрый ровный набор Discord
        # читает как автоматизацию, а аккаунт за это метит.
        self.typing_delay_ms = max(1, int(typing_delay_ms))
        self.typing_speed_factor = max(1.0, float(typing_speed_factor))
        self.typing_jitter = max(0.0, float(typing_jitter))
        self.word_pause_ms = max(0, int(word_pause_ms))
        self.message_pause_seconds = max(0.0, float(message_pause_seconds))
        # Поле ввода в окне одно на всех: два набора одновременно перепутали бы
        # текст. Поэтому отправка — под замком.
        self._send_lock = asyncio.Lock()
        self._playwright: Any = None
        self._context: Any = None
        self._page: Any = None
        # Вторая вкладка: в ней она ходит по серверам. Личная переписка живёт
        # в первой: пока она смотрит сервер, входящие в личку не теряются.
        self._free_page: Any = None
        self.logged_in = False
        self.last_error = ""
        self._token = ""

    # --- запуск --------------------------------------------------------------

    @property
    def context(self) -> Any:
        """Контекст браузера — им же читают страницы (companion/browser.py)."""
        return self._context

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
        self._free_page = None

    # --- вкладка для «свободной навигации» -----------------------------------

    async def free_page(self) -> Any:
        """Отдельная вкладка, в которой она ходит по серверам.

        Личная переписка остаётся в первой вкладке: пока она смотрит сервер,
        входящие в личку продолжают приходить. Эта вкладка ей нужна, чтобы
        читать и писать в серверные каналы — и она же показывает человеку,
        где она сейчас.
        """
        if self._free_page is not None:
            try:
                if not self._free_page.is_closed():
                    return self._free_page
            except Exception as exc:  # noqa: BLE001 - вкладку могли закрыть
                log.debug("Discord: вкладка навигации закрыта: %s", exc)
            self._free_page = None
        if self._context is None:
            return None
        try:
            self._free_page = await self._context.new_page()
        except Exception as exc:  # noqa: BLE001 - окно могли закрыть
            log.debug("Discord: не открылась вкладка навигации: %s", exc)
            return None
        return self._free_page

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

    async def arm_watch(self, max_wait_ms: int = 15000) -> None:
        """Отмечает всё, что видно на экране, как историю.

        Сначала ждём, пока переписка перестанет меняться: значит, история
        доехала и её можно принять за прошлое. Дальше в диалог попадает
        только то, что пришло после.

        Ждать надо именно непустую переписку: если взвести наблюдение, пока
        сообщения ещё не отрисовались, вся история потом придёт как новые
        сообщения — и она ответит на каждое.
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
                if count > 0 and count == last:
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

    def current_location(self, page: Any = None) -> tuple[str, str]:
        """Где она сейчас смотрит: (сервер, канал).

        В личной переписке сервер пустой — адрес выглядит как /channels/@me/<id>.
        """
        page = page or self._page
        if page is None:
            return ("", "")
        try:
            url = page.url
        except Exception:  # noqa: BLE001
            return ("", "")
        marker = "/channels/"
        if marker not in url:
            return ("", "")
        tail = url.split(marker, 1)[1]
        parts = [part for part in tail.split("/") if part]
        if not parts:
            return ("", "")
        guild = parts[0]
        channel = parts[1] if len(parts) > 1 else ""
        if guild == "@me":
            guild = ""
        return (guild, channel.split("?", 1)[0])

    def current_channel_id(self) -> str:
        """Какая беседа сейчас открыта в окне (по адресу)."""
        return self.current_location()[1]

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

    # --- серверы: открыть, прочитать, написать --------------------------------

    async def open_server_channel(self, guild_id: str, channel_id: str) -> bool:
        """Открыть канал сервера в отдельной вкладке."""
        page = await self.free_page()
        if page is None:
            return False
        url = GUILD_URL.format(guild_id=guild_id, channel_id=channel_id)
        try:
            if page.url != url:
                await page.goto(url, wait_until="domcontentloaded", timeout=PAGE_TIMEOUT_MS)
        except Exception as exc:  # noqa: BLE001
            log.debug("Discord: не открылся канал сервера %s: %s", channel_id, exc)
            return False
        try:
            await page.wait_for_selector(
                f"{MESSAGE_LIST}, {CHANNEL_ITEM}", timeout=SERVER_PAGE_TIMEOUT_MS
            )
        except Exception as exc:  # noqa: BLE001 - канал мог быть пустым
            log.debug("Discord: канал сервера не отрисовался: %s", exc)
        await page.wait_for_timeout(600)
        return True

    async def list_guilds(self) -> list[dict[str, Any]]:
        """Серверы, к которым у неё есть доступ."""
        data = await self._api_get("/users/@me/guilds")
        out: list[dict[str, Any]] = []
        if isinstance(data, dict) and data.get("ok"):
            for guild in data.get("data") or []:
                if not isinstance(guild, dict):
                    continue
                guild_id = str(guild.get("id") or "")
                if guild_id:
                    out.append({"id": guild_id, "name": str(guild.get("name") or "")})
        if out:
            return out
        return await self._dom_list(GUILDS_JS)

    async def list_channels(self, guild_id: str) -> list[dict[str, Any]]:
        """Текстовые каналы сервера.

        Список каналов виден только у открытого сервера, поэтому сначала
        открываем его в отдельной вкладке и уже потом читаем полосу.
        """
        data = await self._api_get(f"/guilds/{guild_id}/channels")
        out: list[dict[str, Any]] = []
        if isinstance(data, dict) and data.get("ok"):
            for channel in data.get("data") or []:
                if not isinstance(channel, dict):
                    continue
                if int(channel.get("type") or 0) not in TEXT_CHANNEL_TYPES:
                    continue
                channel_id = str(channel.get("id") or "")
                if channel_id:
                    out.append({"id": channel_id, "name": str(channel.get("name") or "")})
        if out:
            return out
        page = await self.open_guild(guild_id)
        if page is None:
            return []
        return await self._dom_list(CHANNELS_JS, page=page)

    async def open_guild(self, guild_id: str) -> Any:
        """Открыть сервер (без указания канала) и дождаться его полосы."""
        page = await self.free_page()
        if page is None:
            return None
        url = GUILD_HOME_URL.format(guild_id=guild_id)
        try:
            if page.url != url:
                await page.goto(url, wait_until="domcontentloaded", timeout=PAGE_TIMEOUT_MS)
        except Exception as exc:  # noqa: BLE001 - страница могла не открыться
            log.debug("Discord: не открылся сервер %s: %s", guild_id, exc)
            return None
        try:
            await page.wait_for_selector(CHANNEL_ITEM, timeout=SERVER_PAGE_TIMEOUT_MS)
        except Exception as exc:  # noqa: BLE001 - полоса могла не отрисоваться
            log.debug("Discord: сервер %s не отрисовался: %s", guild_id, exc)
        await page.wait_for_timeout(600)
        return page

    async def read_messages(self, limit: int = 20) -> list[dict[str, Any]]:
        """Последние сообщения в открытом канале — как она их видит."""
        page = await self.free_page()
        if page is None:
            return []
        try:
            found = await page.evaluate(MESSAGES_JS)
        except Exception as exc:  # noqa: BLE001 - страница могла переехать
            log.debug("Discord: не прочитала сообщения канала: %s", exc)
            return []
        messages = [msg for msg in (found or []) if isinstance(msg, dict)]
        if limit > 0:
            return messages[-limit:]
        return messages

    async def _api_get(self, path: str) -> Any:
        """Запрос к API Discord изнутри окна."""
        page = self._page
        if page is None:
            return None
        try:
            return await page.evaluate(API_GET_JS, path)
        except Exception as exc:  # noqa: BLE001 - запрос мог не пройти
            log.debug("Discord: запрос %s не удался: %s", path, exc)
            return None

    async def _dom_list(self, script: str, page: Any = None) -> list[dict[str, Any]]:
        """Список прямо из разметки окна: запасной путь, если API не ответил."""
        target = page if page is not None else self._page
        if target is None:
            return []
        try:
            found = await target.evaluate(script)
        except Exception as exc:  # noqa: BLE001 - разметка могла поменяться
            log.debug("Discord: не разобрала список в окне: %s", exc)
            return []
        return [item for item in (found or []) if isinstance(item, dict)]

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
        """Написать в личку как человек: открыть беседу, напечатать, отправить.

        Возвращает id отправленного сообщения — по нему потом можно поставить
        реакцию «принято» через обычный API.
        """
        async with self._send_lock:
            try:
                return await self._send(self._page, "", channel_id, chunks)
            except DiscordBrowserError:
                raise
            except Exception as exc:  # noqa: BLE001
                # Окно могли закрыть посреди набора. Это не «ошибка отправки»,
                # а «писать нечем» — так и и говорим, иначе панель решит,
                # будто реплика ушла.
                self._note_window_gone(exc)
                raise DiscordBrowserError(f"окно браузера не справилось: {exc}") from exc

    async def send_to(self, guild_id: str, channel_id: str, chunks: list[str]) -> dict[str, Any]:
        """Написать в серверный канал — в отдельной вкладке.

        Личная переписка от этого не страдает: она остаётся в первой вкладке.
        """
        async with self._send_lock:
            page = await self.free_page()
            if page is None:
                raise DiscordBrowserError("окно браузера не открыто")
            try:
                return await self._send(page, guild_id, channel_id, chunks)
            except DiscordBrowserError:
                raise
            except Exception as exc:  # noqa: BLE001
                self._note_window_gone(exc)
                raise DiscordBrowserError(f"окно браузера не справилось: {exc}") from exc

    def _note_window_gone(self, exc: Exception) -> bool:
        """Окно закрыли или оно упало: дальше писать нечем.

        Сервис продолжает работать, но Discord для неё замолкает, пока окно
        не откроют заново.
        """
        text = str(exc).lower()
        if "closed" not in text and "target page" not in text:
            return False
        self._page = None
        self.logged_in = False
        self.last_error = "окно браузера закрыто"
        log.error("Discord: окно браузера закрыто — писать пока нечем")
        return True

    async def _send(
        self, page: Any, guild_id: str, channel_id: str, chunks: list[str]
    ) -> dict[str, Any]:
        if page is None:
            raise DiscordBrowserError("окно браузера не открыто")
        if not self.logged_in:
            raise DiscordBrowserError("в окне нет входа в аккаунт")

        target = (str(guild_id or ""), str(channel_id))
        if self.current_location(page) != target:
            url = (
                GUILD_URL.format(guild_id=guild_id, channel_id=channel_id)
                if guild_id
                else CHAT_URL.format(channel_id=channel_id)
            )
            await page.goto(url, wait_until="domcontentloaded", timeout=PAGE_TIMEOUT_MS)
            if not guild_id:
                # В личке ещё и наблюдение: входящие не должны потеряться.
                await self.install_watch()
                # История этой беседы — не новость. Взводим наблюдение до набора
                # текста, чтобы то, что придёт во время ответа, она услышала.
                await self.arm_watch()
        try:
            await page.wait_for_selector(COMPOSER, timeout=30000)
        except Exception as exc:  # noqa: BLE001
            if await self._captcha_visible(page):
                raise DiscordBrowserCaptcha("Discord показал проверку в окне браузера") from exc
            if self._note_window_gone(exc):
                raise DiscordBrowserError("окно браузера закрыто") from exc
            raise DiscordBrowserError("не нашлось поле ввода в беседе") from exc

        for index, chunk in enumerate(chunks):
            await self._type_and_verify(page, chunk)
            # Перед отправкой — пауза: человек не жмёт Enter мгновенно.
            await self._pause(int(self.message_pause_seconds * 500))
            await page.keyboard.press("Enter")
            list_id = await self._wait_for_message(page, chunk)
            if not list_id:
                if await self._captcha_visible(page):
                    raise DiscordBrowserCaptcha("Discord показал проверку в окне браузера")
                raise DiscordBrowserError("сообщение не появилось в беседе")
            if await self._message_failed(page, list_id):
                # Discord показал сообщение, но отправить не смог: аккаунт
                # ограничен. Правду говорим — «доставлено» здесь неправда.
                raise DiscordMessageNotDelivered(
                    "Discord не доставил сообщение: аккаунт ограничен"
                )
            sent = await self._sent_text(page, list_id)
            if sent and not _same_text(sent, chunk):
                log.warning(
                    "Discord: отправленное отличается от задуманного: %s",
                    _describe_difference(sent, chunk),
                )
            if index + 1 < len(chunks):
                # Между частями одного сообщения — пауза, как у человека.
                await asyncio.sleep(self.message_pause_seconds)

        last = page.locator(MESSAGE_ITEM).last
        list_id = str(await last.get_attribute("data-list-item-id") or "")
        # В списке id выглядит как chat-messages___chat-messages-<канал>-<сообщение>
        message_id = list_id.rsplit("-", 1)[-1] if list_id else ""
        return {"id": message_id, "chunks": list(chunks)}

    async def _type_and_verify(self, page: Any, chunk: str, attempts: int = 2) -> None:
        """Набирает текст и сверяет, что в поле он целый.

        Discord хранит черновик: если набор оборвался (окно закрыли, сеть
        отвалилась), текст остаётся в поле, и следующий набор ложится поверх
        него — получается перепутанная реплика. Поэтому перед набором поле
        чистим, а после — сверяем. Отправить перепутанное хуже, чем не
        отправить вовсе.
        """
        for attempt in range(attempts + 1):
            await self._clear_composer(page)
            await self._type_text(page, chunk)
            full = _clean_field(await self._composer_text(page))
            visible = _clean_field(await self._composer_visible_text(page))
            if _same_text(full, chunk) or _same_text(visible, chunk):
                # Текст тот же. Но если пробелы съехали — реплика выйдет кривой.
                if len(visible) >= len(chunk) and not _same_spacing(visible, chunk):
                    log.warning(
                        "Discord: в тексте съехали пробелы: %s",
                        _describe_difference(visible, chunk),
                    )
                return
            log.warning(
                "Discord: в поле не то, что задумано (попытка %d из %d): %s",
                attempt + 1,
                attempts + 1,
                _describe_difference(full, chunk),
            )
        raise DiscordBrowserError("текст в поле не совпал с задуманным — не отправляю")

    async def _clear_composer(self, page: Any) -> None:
        """Опустошает поле ввода: там может лежать чужой черновик."""
        try:
            composer = page.locator(COMPOSER).last
            await composer.click(timeout=5000)
            await page.keyboard.press("Control+A")
            await page.keyboard.press("Delete")
            await page.wait_for_timeout(200)
        except Exception as exc:  # noqa: BLE001
            log.debug("Discord: не получилось очистить поле ввода: %s", exc)
            return
        left = _clean_field(await self._composer_text(page)).strip()
        if left:
            log.warning("Discord: поле ввода не опустело: %r", left[:80])

    async def _composer_text(self, page: Any) -> str:
        """Что сейчас в поле ввода.

        Именно textContent, а не innerText: innerText отдаёт только видимую
        часть длинного текста, и сверка сломалось бы на длинных репликах.
        """
        try:
            return str(
                await page.evaluate(
                    """(sel) => {
                        const els = document.querySelectorAll(sel);
                        const last = els[els.length - 1];
                        return last ? (last.textContent || '') : '';
                    }""",
                    COMPOSER,
                )
                or ""
            )
        except Exception as exc:  # noqa: BLE001
            log.debug("Discord: не прочитала поле ввода: %s", exc)
            return ""

    async def _composer_visible_text(self, page: Any) -> str:
        """Текст поля так, как его видно: с переносами строк.

        innerText отдаёт переносы (Shift+Enter) и невидимые пробелы Discord
        вместо обычных — по нему видно, съехал ли пробел.
        """
        try:
            return str(
                await page.evaluate(
                    """(sel) => {
                        const els = document.querySelectorAll(sel);
                        const last = els[els.length - 1];
                        return last ? (last.innerText || '') : '';
                    }""",
                    COMPOSER,
                )
                or ""
            )
        except Exception as exc:  # noqa: BLE001
            log.debug("Discord: не прочитала видимый текст поля: %s", exc)
            return ""

    async def _sent_text(self, page: Any, list_id: str) -> str:
        """Текст уже отправленного сообщения: что Discord показал в переписке."""
        if page is None or not list_id:
            return ""
        try:
            return str(
                await page.evaluate(
                    """(id) => {
                        const el = document.querySelector('[data-list-item-id="' + id + '"]');
                        if (!el) return '';
                        const body = el.querySelector('[id^="message-content-"]');
                        return body ? (body.innerText || '') : '';
                    }""",
                    list_id,
                )
                or ""
            )
        except Exception as exc:  # noqa: BLE001
            log.debug("Discord: не прочитала отправленное сообщение: %s", exc)
            return ""

    async def _type_text(self, page: Any, text: str) -> None:
        """Печатает как человек: посимвольно, с разной паузой и паузами между словами.

        Discord смотрит на ритм клавиш: ровный быстрый набор выглядит как
        автоматизация, и аккаунт за это метит. Поэтому пауза между символами
        всякая разная, а средняя скорость набора — как у живого человека.
        """
        for line_index, line in enumerate(text.split("\n")):
            if line_index:
                # Обычный Enter отправляет сообщение, поэтому перенос строки —
                # это Shift+Enter.
                await page.keyboard.press("Shift+Enter")
                await self._pause(self.word_pause_ms)
            words = line.split(" ")
            for word_index, word in enumerate(words):
                if word:
                    await self._type_word(page, word)
                if word_index < len(words) - 1:
                    await page.keyboard.press("Space")
                    await self._pause(self.word_pause_ms)

    async def _type_word(self, page: Any, word: str) -> None:
        """Одно слово посимвольно: у человека пауза между буквами всякая разная."""
        for char in word:
            await page.keyboard.type(char)
            await asyncio.sleep(self._char_delay_ms() / 1000)

    def _char_delay_ms(self) -> float:
        """Пауза перед очередной буквой, мс: разброс вокруг средней.

        Средняя берётся с поправкой на скорость: typing_delay_ms — это база,
        а typing_speed_factor говорит, во сколько раз набор быстрее неё.
        """
        mean = self.typing_delay_ms / self.typing_speed_factor
        spread = mean * self.typing_jitter
        return max(1.0, mean + random.uniform(-spread, spread))

    async def _pause(self, base_ms: int) -> None:
        """Пауза с разбросом: одинаковые интервалы выдают автоматизацию."""
        if base_ms <= 0:
            return
        await asyncio.sleep(base_ms * random.uniform(0.5, 1.6) / 1000)

    async def _wait_for_message(self, page: Any, chunk: str, timeout_ms: int = 20000) -> str:
        """Ждёт, пока отправленное сообщение появится в списке беседы.

        Проверяем не число элементов (список виртуализирован и может не
        вырасти), а сам текст последнего сообщения. Возвращает id элемента.
        """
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

    async def _message_failed(self, page: Any, list_id: str, wait_ms: int = 2000) -> bool:
        """Не доставил ли Discord сообщение: он красит такие красным (isFailed).

        Пока сообщение только нарисовано, ответа от сервера ещё нет — поэтому
        ждём и смотрим, не пометил ли его Discord.
        """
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

    async def _captcha_visible(self, page: Any = None) -> bool:
        """Показана ли проверка: капча живёт в отдельном фрейме."""
        page = page or self._page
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
            "running": self._context is not None and self._page is not None,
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
