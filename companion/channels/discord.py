"""Discord: третий канал, та же она — но живёт под своим аккаунтом.

Это не бот: у неё есть логин, аватар и своя история сообщений. Но канал не
меняет личность: тот же промпт, та же память, те же эмоции. Разница в подаче —
в Discord нет потока символов, поэтому она печатает целиком, а «печатает…»
показывает живым индикатором набора текста.

Токен аккаунта — полный доступ к нему. Он лежит только в переменной окружения
(config.channels.discord.token_env) и никогда не попадает в код, логи или git.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import time
from typing import Any

from ..config import AppConfig
from ..db.db import get_kv, set_kv, transaction
from ..dialogue import Dialogue
from ..memory import store
from .discord_api import (
    DiscordApi,
    DiscordApiError,
    DiscordCaptchaRequired,
    DiscordGateway,
    DiscordPrivateMessagesRestricted,
)
from .discord_browser import (
    DiscordBrowser,
    DiscordBrowserCaptcha,
    DiscordBrowserError,
    DiscordMessageNotDelivered,
)

log = logging.getLogger(__name__)

MESSAGE_LIMIT = 2000  # жёсткий лимит Discord на длину одного сообщения
CHANNEL_NAME = "discord"
# Сколько «помнит» канал последнего разговора: пока это свежо, она пишет первой туда.
RECENT_CHAT_SECONDS = 3 * 3600
# Discord закрыл аккаунту отправку: долбить нельзя, частые попытки только держат
# блокировку. Ждём полчаса и пробуем снова.
RESTRICTED_COOLDOWN_SECONDS = 30 * 60
# Аккаунт помечен как спам: Discord показывает сообщение, но не отправляет его.
# Тут ждать долго — несколько часов, попытки только хуже.
NOT_DELIVERED_COOLDOWN_SECONDS = 6 * 3600
# Где шёл разговор: переживает перезапуск, иначе после него панель забывает беседу.
LAST_CHAT_KEY = "discord:last_chat"
# До какого времени Discord не спрашиваем: переживает перезапуск, иначе
# после рестарта она снова напишет в аккаунт, который Discord закрыл.
RESTRICTED_UNTIL_KEY = "discord:restricted_until"
# Какое сообщение в беседе она уже видела: переживает перезапуск, иначе
# переписка после рестарта приходит заново и она отвечает на старое.
LAST_ID_KEY = "discord:last_id"

# Как назвать действие по-человечески, когда она просит подтверждение.
TOOL_WORDS = {
    "fs.write": "записать файл",
    "fs.delete": "удалить файл",
    "fs.read": "прочитать файл",
    "shell.run": "выполнить команду",
    "browser.open": "открыть сайт",
    "notes.write": "записать мысль в дневник",
    "projects.progress": "двинуть свой проект",
    "memory.remember": "запомнить факт",
    "memory.retract": "перекрыть старый факт",
    "self.reflect": "записать в дневник размышление",
}


def split_message(text: str, limit: int = MESSAGE_LIMIT) -> list[str]:
    """Режет длинный текст по границам строк, чтобы он влез в лимит Discord."""
    chunks: list[str] = []
    current = ""
    for line in text.splitlines(keepends=True):
        while len(line) > limit:
            # Очень длинная строка (без пробелов) режется по символам.
            head, sep, tail = line[:limit].rpartition(" ")
            if not sep:
                head, tail = line[:limit], line[limit:]
            if current:
                chunks.append(current)
                current = ""
            chunks.append(head)
            line = tail
        if len(current) + len(line) > limit:
            chunks.append(current)
            current = ""
        current += line
    if current.strip():
        chunks.append(current)
    return [chunk for chunk in chunks if chunk.strip()]


def tool_phrase(tool: str) -> str:
    """Человеческое название действия для подтверждения."""
    return TOOL_WORDS.get(tool, tool)


def _matches(reference: str, name: str) -> bool:
    """Подходит ли канал под то, что она назвала.

    Она говорит по-человечески («общий», «про обновления»), а не по
    идентификаторам, поэтому сравниваем по словам: любое общее слово из её
    фразы и названия канала считается совпадением.
    """
    reference = str(reference or "").strip().casefold()
    if not reference:
        return True
    target = str(name or "").casefold()
    if reference in target:
        return True
    words = {word for word in re.split(r"[^\w]+", reference) if len(word) >= 3}
    target_words = {word for word in re.split(r"[^\w]+", target) if len(word) >= 3}
    return bool(words & target_words)


class DiscordCompanion:
    """Она в Discord: та же личность, другой способ доставки реплик."""

    def __init__(
        self,
        config: AppConfig,
        dialogue: Dialogue,
        token: str,
        tools: Any = None,
        lifecycle: Any = None,
        allowed_user_ids: tuple[str, ...] = (),
        api: DiscordApi | None = None,
        connection: DiscordGateway | None = None,
        browser: DiscordBrowser | None = None,
        allowed_user_names: tuple[str, ...] = (),
        self_name: str = "",
    ) -> None:
        self.config = config
        self.dialogue = dialogue
        self.token = token
        self.tools = tools
        self.lifecycle = lifecycle
        self.allowed_user_ids = {str(uid).strip() for uid in allowed_user_ids if str(uid).strip()}
        # В окне видно имя, а не id: по нему же отсекаются чужие.
        self.allowed_user_names = {
            str(name).strip().casefold() for name in allowed_user_names if str(name).strip()
        }
        self.self_name = self_name.strip()
        # Пауза между её сообщениями: частые реплики Discord считает спамом.
        channel_cfg = getattr(config, "channels", {}).get(CHANNEL_NAME)
        self.min_send_interval_seconds = float(
            getattr(channel_cfg, "min_send_interval_seconds", 0.0) or 0.0
        )
        self._last_sent_at = 0.0
        # Отправки — строго по очереди: поле ввода в браузере одно на всех.
        self._send_lock = asyncio.Lock()
        self.api = api or DiscordApi(token)
        self.connection = connection or DiscordGateway(token, self._handle_event)
        # Окно браузера: в нём она читает и пишет сама. Это основной путь:
        # токен тут не нужен, а Discord такие запросы метит как спам.
        self.browser = browser
        self._user_id = ""
        self._approvals: dict[str, int] = {}  # id сообщения -> id запроса подтверждения
        self._last_chat: tuple[str, float] | None = None
        self._restricted_until: float = 0.0  # до этого времени Discord не спрашиваем
        self._browser_task: asyncio.Task[None] | None = None

    # --- запуск и остановка --------------------------------------------------

    async def start(self) -> None:
        """Входит под своим аккаунтом и поднимает шлюз (если есть токен)."""
        self._restore_last_chat()
        self._restore_restriction()
        await self._start_browser()
        if not self.token:
            if self.browser is None:
                log.info("Discord: токен не задан — канал не запущен")
                return
            log.info("Discord: работаю через окно браузера, токен не нужен")
            return
        try:
            me = await self.api.me()
        except DiscordApiError as exc:
            # Канал не поднялся, но веб и автономия работают: это не повод валить сервис.
            log.error("Discord: не смогла войти под своим аккаунтом: %s", exc)
            return
        self._user_id = me["id"]
        log.info(
            "Discord: это %s (%s), канал поднимается",
            me.get("global_name") or me.get("username") or "она",
            me["id"],
        )
        if not self.allowed_user_ids:
            log.warning(
                "Discord: список allowed_user_ids пуст — она ответит любому, кто напишет"
            )
        await self.connection.start()

    async def _start_browser(self) -> None:
        """Поднять окно браузера: в нём она читает и пишет сама.

        Окно — основной путь: входящие она берёт прямо из страницы, а токен
        (если он есть) нужен только шлюзу и «печатает…».
        """
        if self.browser is None:
            return
        try:
            started = await self.browser.start()
        except Exception as exc:  # noqa: BLE001 - браузер не должен ронять сервис
            log.error("Discord: браузер не поднялся (%s): %s", type(exc).__name__, exc)
            return
        if not started:
            return
        await self.browser.watch_messages(self._handle_browser_message)
        # Открываем ту беседу, где в последний раз говорили: окно должно
        # смотреть на переписку, иначе она не видит входящих.
        if self._last_chat:
            await self.browser.open_chat(self._last_chat[0])
        # Ждём входа в фоне: сервис должен работать и без Discord.
        self._browser_task = asyncio.create_task(
            self._watch_browser(), name="discord-browser"
        )

    async def _watch_browser(self) -> None:
        """Следит за окном: вошла ли она и не протух ли токен."""
        if self.browser is None:
            return
        try:
            await self.browser.wait_for_login(wait_seconds=600)
            token = await self.browser.token()
            if token:
                self._use_token(token)
                log.info("Discord: взяла токен из окна браузера")
            # Дальше — просто держим состояние окна в актуальном виде.
            while True:
                await asyncio.sleep(30)
                await self.browser.check_login()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - ожидание входа не должно ронять сервис
            log.info("Discord: не дождалась входа в браузере (%s): %s", type(exc).__name__, exc)

    def _use_token(self, token: str) -> None:
        self.token = token
        self.api.use_token(token)
        self.connection.use_token(token)

    async def stop(self) -> None:
        await self.connection.stop()
        if self._browser_task is not None:
            self._browser_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._browser_task
            self._browser_task = None
        if self.browser is not None:
            await self.browser.close()
        await self.api.close()
        log.info("Discord: канал остановлен")

    # --- события шлюза --------------------------------------------------------

    async def _handle_event(self, event: str, data: dict[str, Any]) -> None:
        if event == "MESSAGE_CREATE":
            await self._handle_message(data)
        elif event == "MESSAGE_REACTION_ADD":
            await self._handle_reaction(data)

    async def _handle_message(self, data: dict[str, Any]) -> None:
        """Сообщение от шлюза (по токену)."""
        author = data.get("author") or {}
        if author.get("bot"):
            return
        if self._user_id and str(author.get("id")) == self._user_id:
            return  # это она сама
        if not self._is_allowed(author.get("id")):
            log.info("Discord: сообщение от постороннего (id %s) — пропускаю", author.get("id"))
            return
        text = (data.get("content") or "").strip()
        channel_id = str(data.get("channel_id") or "")
        if not text or not channel_id:
            return
        if self._last_chat and channel_id != self._last_chat[0]:
            # Серверный канал: в чат пересылается только личка.
            log.info("Discord: сообщение из серверного канала (%s) — в чат не несу", channel_id)
            return
        if self._already_seen(channel_id, str(data.get("id") or "")):
            return
        # Запоминаем ДО обработки: если отправка сорвётся, она всё равно уже
        # прочитала это сообщение, и перезапуск не должен начать переписку заново.
        self._remember_id(channel_id, str(data.get("id") or ""))
        await self._process_incoming(channel_id, text)

    async def _handle_browser_message(self, data: dict[str, Any]) -> None:
        """Новое сообщение, прочитанное прямо из окна браузера."""
        author = str(data.get("author") or "").strip()
        text = str(data.get("content") or "").strip()
        channel_id = str(data.get("channel_id") or "")
        if not text or not channel_id:
            return
        if str(data.get("guild") or "").strip():
            # Серверный канал: в чат пересылается только личка. Сервер она
            # читает сама, когда захочет, и отвечает там сама.
            log.info("Discord: сообщение из серверного канала (%s) — в чат не несу", channel_id)
            return
        if self.self_name and author.casefold() == self.self_name.casefold():
            return  # это она сама
        if not self._is_allowed_name(author):
            log.info("Discord: сообщение от постороннего (%s) — пропускаю", author or "?")
            return
        if self._already_seen(channel_id, str(data.get("id") or "")):
            return
        # Как и в шлюзе: прочитано — значит прочитано, даже если ответ не ушёл.
        self._remember_id(channel_id, str(data.get("id") or ""))
        await self._process_incoming(channel_id, text)

    # --- что она уже видела ---------------------------------------------------

    def _last_seen_id(self, channel_id: str) -> int:
        """Номер последнего прочитанного сообщения в беседе."""
        conn = getattr(self.dialogue, "conn", None)
        if conn is None:
            return 0
        try:
            return int(get_kv(conn, f"{LAST_ID_KEY}:{channel_id}", "0") or 0)
        except Exception as exc:  # noqa: BLE001
            log.debug("Discord: не прочитала номер сообщения: %s", exc)
            return 0

    def _already_seen(self, channel_id: str, message_id: str) -> bool:
        """Это сообщение она уже видела.

        Идентификаторы Discord растут, поэтому всё, что не новее последнего
        прочитанного, — переписка, которую она уже знает. Так история после
        перезапуска не переигрывается заново.
        """
        try:
            value = int(message_id)
        except (TypeError, ValueError):
            return False
        return value > 0 and value <= self._last_seen_id(channel_id)

    def _remember_id(self, channel_id: str, message_id: str) -> None:
        """Запомнить, что это сообщение она уже прочитала."""
        try:
            value = int(message_id)
        except (TypeError, ValueError):
            return
        if value <= self._last_seen_id(channel_id):
            return
        conn = getattr(self.dialogue, "conn", None)
        if conn is None:
            return
        try:
            with transaction(conn):
                set_kv(conn, f"{LAST_ID_KEY}:{channel_id}", str(value))
        except Exception as exc:  # noqa: BLE001
            log.debug("Discord: не запомнила номер сообщения: %s", exc)

    async def _process_incoming(self, channel_id: str, text: str) -> None:
        """Общий путь входящего сообщения: диалог, ответ, доставка."""
        self._last_chat = (channel_id, time.time())
        self._remember_chat(channel_id)
        log.info("Discord: новое сообщение, канал %s", channel_id)

        stop_word = (getattr(self.config.tools, "stop_word", "") or "").strip().lower()
        if stop_word and text.lower() == stop_word:
            await self._send(channel_id, "Остановилась.", chat_id=self.chat_id(channel_id))
            return

        typing = asyncio.create_task(self._typing_loop(channel_id))
        try:
            await self._start_typing(channel_id)
            reply, approval = await self._dialogue_reply(self.chat_id(channel_id), text)
        finally:
            typing.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await typing
        if approval is not None:
            await self._ask_approval(channel_id, approval)
        if reply:
            await self._send(channel_id, reply, chat_id=self.chat_id(channel_id))

    async def _handle_reaction(self, data: dict[str, Any]) -> None:
        emoji = (data.get("emoji") or {}).get("name")
        if emoji not in {"✅", "❌"}:
            return
        if not self._is_allowed(data.get("user_id")):
            return
        approval_id = self._approvals.pop(str(data.get("message_id")), None)
        if approval_id is None:
            return
        approved = emoji == "✅"
        if self.tools is not None:
            self.tools.resolve_approval(approval_id, approved)
        reaction_channel = str(data.get("channel_id") or "")
        await self._send(
            reaction_channel,
            "Принято." if approved else "Отменено, не делаю.",
            chat_id=self.chat_id(reaction_channel) if reaction_channel else None,
        )

    # --- диалог ---------------------------------------------------------------

    def chat_id(self, channel_id: int | str) -> str:
        """Идентификатор беседы: канал Discord — это отдельная беседа.

        С префиксом «discord:», чтобы беседы разных каналов не перемешивались:
        голый id из панели приводится к этому виду на сервере.
        """
        return f"{CHANNEL_NAME}:{channel_id}"

    def initiative_target(self) -> tuple[str, str] | None:
        """Куда ей написать первой: туда, где он только что был.

        Если в Discord давно не говорили — молчит, и инициатива уйдёт в веб.
        """
        if not self._last_chat:
            return None
        channel_id, ts = self._last_chat
        if time.time() - ts > RECENT_CHAT_SECONDS:
            return None
        return CHANNEL_NAME, self.chat_id(channel_id)

    def _is_allowed(self, user_id: int | str | None) -> bool:
        if not self.allowed_user_ids:
            return True
        return str(user_id) in self.allowed_user_ids

    def _is_allowed_name(self, name: str) -> bool:
        """В окне видно имя, а не id: сверяем по имени.

        Если имена не заданы, а ids заданы — не пропускаем никого: пустить
        чужое сообщение хуже, чем промолчать.
        """
        if not self.allowed_user_names:
            return not self.allowed_user_ids
        return name.strip().casefold() in self.allowed_user_names

    async def _dialogue_reply(
        self, chat_id: str, text: str
    ) -> tuple[str, dict[str, Any] | None]:
        """Гоняет общий диалог и возвращает реплику и возможный запрос подтверждения."""
        if self.lifecycle is not None:
            self.lifecycle.on_message(text=text)
        try:
            stream = await self.dialogue.handle(CHANNEL_NAME, chat_id, text)
        except Exception as exc:  # noqa: BLE001 - канал не должен ронять сервис
            log.error("Discord: диалог упал (%s): %s", type(exc).__name__, exc)
            if self.lifecycle is not None:
                self.lifecycle.mark_idle()
            return "Что-то сломалось, я не смогла ответить.", None

        reply = ""
        approval: dict[str, Any] | None = None
        while True:
            event = await stream.queue.get()
            if event.type == "tool_result":
                result = event.data.get("result") or {}
                if result.get("needs_approval"):
                    approval = {
                        "tool": event.data.get("tool", ""),
                        "args": event.data.get("args") or {},
                        "approval_id": result.get("approval_id"),
                    }
            if event.type in {"done", "error"}:
                reply = str(event.data.get("text") or event.data.get("reason") or "")
                break

        if approval is not None:
            # Диалог в этом случае не может ничего сказать: она ждёт решения.
            reply = "Мне нужно твоё подтверждение, чтобы это сделать."
        if self.lifecycle is not None:
            self.lifecycle.mark_idle()
        return reply, approval

    # --- отправка -------------------------------------------------------------

    async def _typing_loop(self, channel_id: str) -> None:
        """Индикатор «печатает…»: Discord гасит его через 10 секунд, поэтому шлём снова."""
        while True:
            await asyncio.sleep(8)
            await self._start_typing(channel_id)

    async def _start_typing(self, channel_id: str) -> None:
        """Показать «печатает…»: через API, если есть токен, иначе через окно."""
        if self.token:
            try:
                await self.api.start_typing(channel_id)
                return
            except DiscordApiError as exc:
                log.debug("Discord: индикатор через API не сработал: %s", exc)
        if self.browser is not None:
            await self.browser.show_typing(channel_id)

    async def _send(
        self,
        channel_id: str,
        text: str,
        chat_id: str | None = None,
        force: bool = False,
    ) -> bool:
        """Отправить текст в канал. False — сообщение не дошло.

        Сначала — через окно браузера: это настоящий веб-клиент, и Discord к
        нему не придрался. Обычный API остаётся запасным путём (и путём для
        «печатает…» и реакций).

        Discord может отказать по разным причинам, и каждая означает разное:
        капча (нужен человек в окне), ограничение аккаунта (нужно подтверждение)
        и просто ошибка сети. Панель не должна показывать недоставленное
        сообщение как доставленное.

        force=True — проверка связи вручную: человек сам просит попробовать,
        такую попытку можно сделать даже во время ожидания.
        """
        if self._restricted_until > time.time() and not force:
            wait = int((self._restricted_until - time.time()) // 60) + 1
            log.info(
                "Discord: отправка отложена — Discord ограничил аккаунт, ждём ещё %d мин",
                wait,
            )
            self._mark_not_delivered(chat_id, "Discord ограничил отправку, ждём")
            return False
        if force and self._restricted_until > time.time():
            log.info("Discord: проверка связи вручную, ограничение не действует")

        chunks = split_message(text)
        await self._wait_send_slot()
        # Поле ввода в браузере одно на всех: две отправки одновременно
        # перепутали бы текст. Поэтому под замком.
        async with self._send_lock:
            # Любая попытка — это активность в аккаунте, даже неудачная.
            self._last_sent_at = time.time()
            if self.browser is not None and self.browser.logged_in:
                if await self._send_via_browser(channel_id, chunks, chat_id):
                    return True
                # Окно не справилось — пробуем обычным путём, вдруг Discord уже отпустил.
            if not self.token:
                # Пути через API нет: Discord считает такие запросы самостоятельной
                # отправкой и метит аккаунт. Туда не стучимся вообще.
                return False

            reason = ""
            for chunk in chunks:
                try:
                    await self.api.send_message(channel_id, chunk)
                except DiscordCaptchaRequired:
                    # Discord не пускает запросы без браузерного отпечатка: честно говорим,
                    # что сообщение не дошло, и не делаем вид, что ответ состоялся.
                    log.error(
                        "Discord: отправка отклонена — требуется капча (сообщение не доставлено)"
                    )
                    reason = "требуется капча"
                    break
                except DiscordPrivateMessagesRestricted as exc:
                    log.error("Discord: %s", exc)
                    self._restrict_until(time.time() + RESTRICTED_COOLDOWN_SECONDS)
                    reason = "Discord ограничил отправку личных сообщений"
                    break
                except DiscordApiError as exc:
                    log.error("Discord: не отправила сообщение: %s", exc)
                    reason = str(exc)
                    break

            if reason:
                self._mark_not_delivered(chat_id, reason)
                return False
            return True

    async def _wait_send_slot(self) -> None:
        """Держать паузу между её сообщениями: частые реплики — это спам.

        Пауза не про «красиво»: Discord считает серию сообщений подряд
        автоматизацией и метит аккаунт. Ответ в живой переписке и так
        приходит после работы модели, так что пауза почти ничего не стоит.
        """
        interval = self.min_send_interval_seconds
        if interval <= 0 or not self._last_sent_at:
            return
        wait = self._last_sent_at + interval - time.time()
        if wait <= 0:
            return
        log.info("Discord: жду %.0f с перед следующим сообщением", wait)
        await asyncio.sleep(wait)

    async def _send_via_browser(
        self, channel_id: str, chunks: list[str], chat_id: str | None
    ) -> str:
        """Отправка через окно браузера: там настоящий веб-клиент.

        Возвращает id доставленного сообщения (пустая строка — не дошло).
        """
        try:
            message = await self.browser.send(channel_id, chunks)
        except DiscordBrowserCaptcha as exc:
            # Проверку решает человек в окне: кодом это не обойти и не нужно.
            log.error("Discord: %s — реши её в открытом окне", exc)
            self._mark_not_delivered(chat_id, "требуется подтверждение в окне браузера")
            return ""
        except DiscordMessageNotDelivered as exc:
            # Аккаунт ограничен: сообщение показано, но не отправлено. Ждём
            # долго и не стучимся — частые попытки Discord считает за спам.
            log.error("Discord: %s", exc)
            self._restrict_until(time.time() + NOT_DELIVERED_COOLDOWN_SECONDS)
            self._mark_not_delivered(chat_id, "Discord ограничил аккаунт, ждёт")
            return ""
        except DiscordBrowserError as exc:
            log.error("Discord: окно браузера не справилось: %s", exc)
            self._mark_not_delivered(chat_id, f"окно браузера: {exc}")
            return ""
        except Exception as exc:  # noqa: BLE001 - окно могли закрыть посреди набора
            log.error("Discord: не отправила: %s", exc)
            self._mark_not_delivered(chat_id, "окно браузера не справилось")
            return ""
        message_id = str(message.get("id") or "")
        log.info("Discord: отправила через окно браузера (сообщение %s)", message_id or "—")
        return message_id

    def _mark_not_delivered(self, chat_id: str | None, reason: str) -> None:
        """Отметить в памяти, что реплика не дошла: молчать об этом нельзя."""
        if not chat_id:
            return
        conn = getattr(self.dialogue, "conn", None)
        if conn is None:
            return
        try:
            with transaction(conn):
                store.mark_delivery_failed(conn, CHANNEL_NAME, chat_id, reason)
        except Exception as exc:  # noqa: BLE001 - пометка не должна ронять канал
            log.warning("Discord: не смогла отметить недоставленное (%s): %s", type(exc).__name__, exc)

    async def deliver(self, chat_id: str, text: str, force: bool = False) -> bool:
        """Отправить реплику в беседу Discord.

        Принимает и «discord:<id>», и голый id — старые клиенты и панель
        присылают по-разному, а беседа одна и та же.
        """
        channel_id = chat_id.split(":", 1)[-1] if ":" in chat_id else chat_id
        return await self._send(channel_id, text, chat_id=self.chat_id(channel_id), force=force)

    def active_chat_id(self) -> str:
        """Последняя беседа в Discord — её показывает панель."""
        if not self._last_chat:
            return ""
        return self.chat_id(self._last_chat[0])

    def channel_note(self, channel: str, chat_id: str) -> str:
        """Что она знает о своём канале прямо сейчас.

        Если Discord не даёт писать — она должна об этом знать, а не
        удивляться, что её реплики пропадают.
        """
        if channel != CHANNEL_NAME:
            return self._window_note()
        if self._restricted_until > time.time():
            hours = int((self._restricted_until - time.time()) // 3600) + 1
            return (
                "Твой Discord пока не даёт тебе писать: аккаунт ограничен, "
                f"жди ещё около {hours} ч и не стучись туда."
            )
        return self._window_note()

    def _window_note(self) -> str:
        """Окно закрыли — писать в Discord нечем, и она обязана об этом знать.

        Это касается любого канала: спрашивают её в панели, а ответ в Discord
        всё равно не уйдёт. Молчать об этом нельзя — лучше сказать прямо.
        """
        if self.browser is None:
            return ""
        state = self.browser.status()
        if state.get("running", True):
            return ""
        reason = str(state.get("error") or "").strip()
        detail = f" ({reason})" if reason else ""
        return (
            f"Окно Discord сейчас закрыто{detail}, поэтому написать в него нечем. "
            "Скажи об этом тому, кто ждёт ответа, и не выдумывай, что сообщение дошло."
        )

    def status(self) -> dict[str, Any]:
        """Состояние канала для панели: куда она пишет и не заблокирован ли Discord."""
        channel_id = self._last_chat[0] if self._last_chat else ""
        browser_ready = bool(self.browser is not None and self.browser.logged_in)
        return {
            "available": bool(self._user_id) or browser_ready,
            "chat_id": self.chat_id(channel_id) if channel_id else "",
            "channel_id": channel_id,
            "restricted": self._restricted_until > time.time(),
            "source": "шлюз" if self.token else "окно браузера",
            "browser": self.browser.status() if self.browser is not None else {"running": False},
        }

    # --- серверы: где она есть, что там происходит -----------------------------

    async def list_servers(self) -> dict[str, Any]:
        """Серверы, на которых она состоит, и их каналы."""
        if self.browser is None:
            return {"ok": False, "reason": "Discord не подключён"}
        guilds = await self.browser.list_guilds()
        if not guilds:
            return {"ok": False, "reason": "не вижу ни одного сервера"}
        servers: list[dict[str, Any]] = []
        for guild in guilds:
            channels = await self.browser.list_channels(str(guild.get("id") or ""))
            servers.append(
                {
                    "server": str(guild.get("name") or ""),
                    "server_id": str(guild.get("id") or ""),
                    "channels": [
                        {"channel": str(channel.get("name") or ""), "channel_id": str(channel.get("id") or "")}
                        for channel in channels
                    ],
                }
            )
        return {"ok": True, "servers": servers}

    async def read_server_channel(
        self, server: str = "", channel: str = "", limit: int = 15
    ) -> dict[str, Any]:
        """Открыть канал сервера и прочитать, что там написано."""
        if self.browser is None:
            return {"ok": False, "reason": "Discord не подключён"}
        target = await self._resolve_channel(server, channel)
        if target is None:
            return {"ok": False, "reason": "не нашла такой канал"}
        guild_id, channel_id, title = target
        if not await self.browser.open_server_channel(guild_id, channel_id):
            return {"ok": False, "reason": "не открылся канал"}
        messages = await self.browser.read_messages(limit)
        if not messages:
            return {"source": title, "items": [], "note": "в канале пока пусто"}
        items = []
        for message in messages:
            author = str(message.get("author") or "").strip()
            text = str(message.get("text") or "").strip()
            if not text:
                continue
            # Системные сообщения автора не имеют: «X вступил на сервер».
            items.append(f"{author}: {text}" if author else text)
        return {"source": title, "items": items}

    async def write_server_channel(
        self, server: str = "", channel: str = "", text: str = ""
    ) -> dict[str, Any]:
        """Написать в канал сервера — как человек, посимвольно."""
        if self.browser is None:
            return {"ok": False, "reason": "Discord не подключён"}
        if not text.strip():
            return {"ok": False, "reason": "нечего писать"}
        target = await self._resolve_channel(server, channel)
        if target is None:
            return {"ok": False, "reason": "не нашла такой канал"}
        guild_id, channel_id, title = target
        try:
            message = await self.browser.send_to(guild_id, channel_id, split_message(text))
        except DiscordBrowserError as exc:
            log.error("Discord: не написала в серверный канал: %s", exc)
            return {"ok": False, "reason": str(exc)}
        log.info("Discord: написала в серверный канал %s", title)
        return {"ok": True, "source": title, "id": str(message.get("id") or "")}

    async def _resolve_channel(
        self, server: str = "", channel: str = ""
    ) -> tuple[str, str, str] | None:
        """Найти канал по названию или id: вернуть (сервер, канал, название).

        Пустое имя канала означает «первый текстовый канал сервера» — так ей
        проще: не надо знать, как он называется.
        """
        if self.browser is None:
            return None
        guilds = await self.browser.list_guilds()
        if not guilds:
            return None
        wanted_channel = str(channel or "").strip()
        for guild in guilds:
            guild_id = str(guild.get("id") or "")
            guild_name = str(guild.get("name") or "")
            if not _matches(server, guild_name):
                continue
            for item in await self.browser.list_channels(guild_id):
                channel_id = str(item.get("id") or "")
                channel_name = str(item.get("name") or "")
                if wanted_channel and wanted_channel != channel_id:
                    if not _matches(wanted_channel, channel_name):
                        continue
                return (guild_id, channel_id, f"{guild_name} / {channel_name}")
        return None

    # --- память о беседе ------------------------------------------------------

    def _restore_restriction(self) -> None:
        """Ограничение Discord переживает перезапуск.

        Без этого после рестарта она снова стучится в аккаунт, который
        Discord только что закрыл, — а это ровно то, за что ставят метку спама.
        """
        conn = getattr(self.dialogue, "conn", None)
        if conn is None:
            return
        try:
            until = float(get_kv(conn, RESTRICTED_UNTIL_KEY, "") or 0)
        except Exception as exc:  # noqa: BLE001
            log.debug("Discord: не прочитала ограничение: %s", exc)
            return
        if until > time.time():
            self._restricted_until = until
            log.info(
                "Discord: ограничение ещё держится, до %s не пишем",
                time.strftime("%H:%M", time.localtime(until)),
            )

    def _restrict_until(self, until: float) -> None:
        """Запомнить, до какого времени Discord не спрашиваем."""
        self._restricted_until = until
        conn = getattr(self.dialogue, "conn", None)
        if conn is None:
            return
        try:
            with transaction(conn):
                set_kv(conn, RESTRICTED_UNTIL_KEY, str(int(until)))
        except Exception as exc:  # noqa: BLE001
            log.debug("Discord: не запомнила ограничение: %s", exc)

    def _restore_last_chat(self) -> None:
        """После перезапуска канал не должен забывать, где шёл разговор.

        Время не восстанавливаем: разговор трёхдневной давности не считается
        свежим, и инициатива в него не пойдёт.
        """
        conn = getattr(self.dialogue, "conn", None)
        if conn is None:
            return
        try:
            channel_id = get_kv(conn, LAST_CHAT_KEY, "") or ""
        except Exception as exc:  # noqa: BLE001
            log.debug("Discord: не прочитала прошлую беседу: %s", exc)
            return
        if channel_id:
            self._last_chat = (channel_id, 0.0)

    def _remember_chat(self, channel_id: str) -> None:
        """Запомнить беседу: после перезапуска канал продолжит с того же места."""
        conn = getattr(self.dialogue, "conn", None)
        if conn is None:
            return
        try:
            with transaction(conn):
                set_kv(conn, LAST_CHAT_KEY, channel_id)
        except Exception as exc:  # noqa: BLE001
            log.debug("Discord: не запомнила беседу: %s", exc)

    async def _ask_approval(self, channel_id: str, approval: dict[str, Any]) -> None:
        tool = str(approval.get("tool") or "")
        phrase = tool_phrase(tool)
        args = approval.get("args") or {}
        details = ""
        if isinstance(args, dict) and args:
            path = args.get("path") or args.get("url") or args.get("command")
            if path:
                details = f"\n{str(path)[:200]}"
        text = f"Нужно твоё подтверждение: {phrase}{details}\n✅ — разрешаю, ❌ — не надо."
        message_id = ""
        await self._wait_send_slot()
        self._last_sent_at = time.time()
        if self.browser is not None and self.browser.logged_in:
            message_id = await self._send_via_browser(
                channel_id, [text], self.chat_id(channel_id)
            )
        if not message_id:
            try:
                message = await self.api.send_message(channel_id, text)
            except DiscordCaptchaRequired:
                log.error("Discord: запрос подтверждения не отправлен — требуется капча")
                return
            except DiscordPrivateMessagesRestricted as exc:
                log.error("Discord: %s", exc)
                self._restrict_until(time.time() + RESTRICTED_COOLDOWN_SECONDS)
                return
            except DiscordApiError as exc:
                log.error("Discord: не отправила запрос подтверждения: %s", exc)
                return
            message_id = str(message.get("id") or "")
        approval_id = approval.get("approval_id")
        if approval_id is None or not message_id:
            return
        self._approvals[message_id] = int(approval_id)


__all__ = ["DiscordCompanion", "split_message", "tool_phrase", "MESSAGE_LIMIT"]
