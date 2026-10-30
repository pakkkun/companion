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
from datetime import UTC, datetime
from typing import Any

from ..config import AppConfig
from ..db.db import get_kv, run_db, set_kv, transaction
from ..dialogue import STOP_REPLY, Dialogue
from ..memory import store
from .attachments import (
    Attachment,
    as_picture,
    describe_attachments,
    from_dom,
    from_message,
)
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
    _pick_chat,
)

log = logging.getLogger(__name__)

MESSAGE_LIMIT = 2000  # жёсткий лимит Discord на длину одного сообщения
# Пауза перед повтором запроса к API: после перезапуска страница могла ещё
# не догрузиться, и первый запрос за вложением возвращает пустоту.
API_RETRY_DELAY_S = 0.4
CHANNEL_NAME = "discord"
# Сколько «помнит» канал последнего разговора: пока это свежо, она пишет первой туда.
RECENT_CHAT_SECONDS = 3 * 3600
# Discord закрыл аккаунту отправку: долбить нельзя, частые попытки только держат
# блокировку. Ждём полчаса и пробуем снова.
RESTRICTED_COOLDOWN_SECONDS = 30 * 60
# Аккаунт помечен как спам: Discord показывает сообщение, но не отправляет его.
# Тут ждать долго — несколько часов, попытки только хуже.
NOT_DELIVERED_COOLDOWN_SECONDS = 6 * 3600
# Сколько недоставленных реплик держать в очереди и как часто её проверять.
PENDING_LIMIT = 5
PENDING_RETRY_SECONDS = 30.0
# Сколько ждать, пока модель разглядит присланную картинку.
ATTACHMENT_WAIT_SECONDS = 60.0
# Насколько далеко в переписке искать картинку, о которой её позвали.
# Картинка из позапрошлой недели — это не то, о чём её звали.
PICTURE_ABOVE_LIMIT = 12
# Как часто перечитывать список друзей: по нему она узнаёт его, когда по
# нику и аватарке сразу выйти не удалось.
FRIENDS_CACHE_SECONDS = 300.0
# Где шёл разговор: переживает перезапуск, иначе после него панель забывает беседу.
LAST_CHAT_KEY = "discord:last_chat"
# До какого времени Discord не спрашиваем: переживает перезапуск, иначе
# после рестарта она снова напишет в аккаунт, который Discord закрыл.
RESTRICTED_UNTIL_KEY = "discord:restricted_until"
# Какое сообщение в беседе она уже видела: переживает перезапуск, иначе
# переписка после рестарта приходит заново и она отвечает на старое.
LAST_ID_KEY = "discord:last_id"
# Пометка в начале сообщения: «к ней обратились». По ней пачка сообщений
# собирается правильно — обращение к ней идёт первым.
MENTION_MARK = "Тебя позвали в беседе."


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


def _message_number(message: dict[str, Any]) -> int:
    """Номер сообщения как число: по нему видно, что новее.

    Идентификаторы Discord растут, поэтому их сравнение и есть порядок
    переписки. Неразобранный номер считаем нулём: такой просто пропустим.
    """
    try:
        return int(str(message.get("id") or ""))
    except (TypeError, ValueError):
        return 0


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

    def __init__(  # noqa: PLR0913 - сигнатура задана вызывающим кодом
        self,
        config: AppConfig,
        dialogue: Dialogue,
        token: str,
        *,
        tools: Any = None,
        lifecycle: Any = None,
        allowed_user_ids: tuple[str, ...] = (),
        api: DiscordApi | None = None,
        connection: DiscordGateway | None = None,
        browser: DiscordBrowser | None = None,
        allowed_user_names: tuple[str, ...] = (),
        self_name: str = "",
        read_token: str = "",
    ) -> None:
        self.config = config
        self.dialogue = dialogue
        self.token = token
        # Токен только для чтения: через API она читает, но не пишет. Discord
        # считает самостоятельную отправку спамом и метит аккаунт.
        self.read_token = read_token.strip()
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
        # Через API она читает только если так решено в конфиге: по умолчанию
        # всё идёт через окно, где сидит живой человек. Так её аккаунт в API
        # не ходит вовсе, и её можно позвать на любой сервер.
        self.use_api_reads = bool(getattr(channel_cfg, "use_token_for_reads", False))
        self.use_gateway = bool(getattr(channel_cfg, "use_gateway", False))
        # Главный собеседник: его личка закреплена за первой вкладкой, чтобы
        # входящие в неё нельзя было потерять, переключившись на другую беседу.
        self.primary_user_id = str(getattr(channel_cfg, "primary_user_id", "") or "").strip()
        if not self.primary_user_id and allowed_user_ids:
            self.primary_user_id = str(allowed_user_ids[0]).strip()
        # Кто именно он: его слова разрешают ей печатать и нажимать. Идентификация
        # — по нику и по аватарке: ник можно сменить, аватарку — нет.
        self.owner_names = {
            str(item).strip().casefold()
            for item in (getattr(channel_cfg, "owner_names", ()) or ())
            if str(item).strip()
        }
        self.owner_avatar = str(getattr(channel_cfg, "owner_avatar", "") or "").strip()
        # Список друзей: кэш, чтобы на каждую чужую реплику не ходить в окно.
        self._friends_cache: list[dict[str, Any]] = []
        self._friends_at: float = 0.0
        self.min_send_interval_seconds = float(
            getattr(channel_cfg, "min_send_interval_seconds", 0.0) or 0.0
        )
        # Как часто спрашивать Discord, где есть новое сообщение.
        self.poll_interval_seconds = float(
            getattr(channel_cfg, "poll_interval_seconds", 15.0) or 15.0
        )
        # Сколько ждать тишины, прежде чем ответить: человек пишет по частям,
        # и отвечать на каждое сообщение — значит повторяться.
        self.bundle_wait_seconds = float(
            getattr(channel_cfg, "bundle_wait_seconds", 4.0) or 4.0
        )
        # Насколько свежим считается призыв в канале, который она видит впервые.
        self.mention_grace_seconds = float(
            getattr(channel_cfg, "mention_grace_seconds", 900.0) or 900.0
        )
        # Окно контекста: позвали — и она остаётся в разговоре, пока тема
        # та же. Каждое сообщение продлевает окно.
        self.context_minutes = float(
            getattr(channel_cfg, "context_minutes", 10.0) or 10.0
        )
        self._context_until: dict[str, float] = {}
        self._last_sent_at = 0.0
        # Отправки — строго по очереди: поле ввода в браузере одно на всех.
        self._send_lock = asyncio.Lock()
        self.api = api or DiscordApi(token or self.read_token)
        self.connection = connection or DiscordGateway(token, self._handle_event)        # Окно браузера: в нём она читает и пишет сама. Это основной путь:
        # токен тут не нужен, а Discord такие запросы метит как спам.
        self.browser = browser
        if browser is not None:
            # Окну нужно знать, что она уже прочитала: по этому номеру оно
            # отличает старую историю от того, что пришло мимо наблюдения.
            browser.set_last_seen(self._last_seen_id)
        self._user_id = ""
        self._username = ""
        # Беседа, где её позвали: «читать выше» нужно именно там.
        self._mention_channel = ""
        self._last_chat: tuple[str, float] | None = None
        self._restricted_until: float = 0.0  # до этого времени Discord не спрашиваем
        self._browser_task: asyncio.Task[None] | None = None
        self._poll_task: asyncio.Task[None] | None = None
        self._retry_task: asyncio.Task[None] | None = None
        # Реплики, которые не дошли: окно вернётся — и они уйдут.
        self._pending: list[dict[str, Any]] = []
        # Пришедшие подряд сообщения и задача на ответ по ним.
        self._incoming: dict[str, list[str]] = {}
        self._incoming_task: dict[str, asyncio.Task[None]] = {}
        # Если к ней обратились — что было в беседе до призыва.
        self._incoming_mention: dict[str, str] = {}
        # Кто печатает: беседа -> когда видели индикатор. Из размышления нельзя
        # ждать ответа браузера, поэтому состояние обновляется в фоне.
        self._typing: dict[str, float] = {}
        # Кто написал: по этому id видно, может ли она решить промолчать.
        self._incoming_author: dict[str, str] = {}
        # Чьи это слова — по каждому сообщению пачки: его слова разрешают
        # печатать и нажимать, чужие — нет.
        self._incoming_owner: dict[str, list[bool]] = {}
        # Канал -> сервер: в серверном канале адрес канала другой, и отвечать
        # туда надо по-настоящему, а не в личку.
        self._channel_guild: dict[str, str] = {}
        # Прикреплённые картинки: их надо разглядеть, иначе она не поймёт,
        # что ей прислали. Описание идёт параллельно ожиданию тишины.
        self._incoming_attachments: dict[str, list[Attachment]] = {}
        self._attachment_task: dict[str, asyncio.Task[None]] = {}
        self._attachment_pictures: dict[str, list[dict[str, Any]]] = {}

    # --- запуск и остановка --------------------------------------------------

    async def start(self) -> None:
        """Входит под своим аккаунтом и поднимает шлюз (если есть токен)."""
        self._restore_last_chat()
        self._restore_restriction()
        await self._start_browser()
        if self.read_token and self.use_api_reads:
            # Через API видно новое во всех личных беседах сразу.
            await self._start_polling()
        if not self.token:
            # Отправки через API не будет: токен тут только для чтения. Но
            # свой id и имя ей нужны — по ним она замечает упоминания.
            await self._learn_identity()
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
        self._username = str(me.get("username") or "")
        await self._refresh_mentions()
        log.info(
            "Discord: это %s (%s), канал поднимается",
            me.get("global_name") or me.get("username") or "она",
            me["id"],
        )
        if not self.allowed_user_ids:
            log.warning(
                "Discord: список allowed_user_ids пуст — она ответит любому, кто напишет"
            )
        if self.use_gateway:
            await self.connection.start()
        else:
            # Без шлюза входящие она берёт из окна: там тот же человек, а не робот.
            log.info("Discord: шлюз выключен — входящие беру из окна")

    async def _learn_identity(self) -> None:
        """Узнать свой id и имя: по ним она замечает упоминания.

        Хватает чтения: спрашиваем себя, а не пишем за себя.
        """
        if self.read_token and not self._user_id:
            try:
                me = await self.api.me()
            except DiscordApiError as exc:
                log.debug("Discord: не узнала свой id: %s", exc)
            else:
                self._user_id = str(me.get("id") or "")
                self._username = str(me.get("username") or "")
                if self._user_id:
                    log.info(
                        "Discord: это %s (%s)", me.get("username") or "она", self._user_id
                    )
        await self._refresh_mentions()

    async def _refresh_mentions(self) -> None:
        """Передать окну, кого она замечает: себя — по id и по именам.

        По id — надёжно: в разметке Discord у упоминания есть data-id. По
        имени — запасной путь: «@Zera» может быть и без привязки.
        """
        if self.browser is None:
            return
        names = [self.self_name, self._username]
        await self.browser.set_mentions(
            ids=[self._user_id] if self._user_id else [],
            names=[name for name in names if name],
        )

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
        # Сказать окну, кого она замечает: по этому она видит упоминания.
        await self._refresh_mentions()
        # Личка с ним закрепляется за первой вкладкой: её нельзя вытеснить
        # другой беседой, иначе входящие перестанут доходить.
        main_chat = await self.browser.open_main_chat(self.primary_user_id)
        # Открываем ту беседу, где в последний раз говорили: окно должно
        # смотреть на переписку, иначе она не видит входящих.
        if self._last_chat and self._last_chat[0] != main_chat:
            await self.browser.open_chat(self._last_chat[0])
        # Ждём входа в фоне: сервис должен работать и без Discord.
        self._browser_task = asyncio.create_task(
            self._watch_browser(), name="discord-browser"
        )        # Очередь недоставленного: окно вернётся — и реплики уйдут.
        self._retry_task = asyncio.create_task(self._retry_pending(), name="discord-retry")
        # Индикатор «печатает…»: он говорит, что человек ещё дописывает.
        self._typing_task = asyncio.create_task(self._watch_typing(), name="discord-typing")

    async def _watch_typing(self) -> None:
        """Следить за индикатором «печатает…» в окне.

        Человек дробит ответы на части, и между частями он печатает. Это
        дешёвый и честный признак «контекст неполон» — размышление видит его
        и решает помолчать.
        """
        while True:
            try:
                await asyncio.sleep(2)
                if self.browser is None:
                    continue
                channel_id = self.browser.current_channel_id()
                if not channel_id:
                    continue
                if await self.browser.someone_typing():
                    self._typing[channel_id] = time.time()
                else:
                    self._typing.pop(channel_id, None)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - фоновая задача не должна умирать
                log.debug("Discord: не уследила за «печатает…»: %s", exc)

    async def _watch_browser(self) -> None:
        """Следит за окном: вошла ли она и не протух ли токен."""
        if self.browser is None:
            return
        try:
            # Личка с ним закрепляется за первой вкладкой сразу: пока это не
            # сделано, писать в неё нечем — окно смотрит в другую беседу.
            await self._pin_main_chat()
            await self.browser.wait_for_login(wait_seconds=600)
            # Теперь окно вошло в аккаунт: беседу с ним найти можно. Раньше
            # это делалось здесь же, но после ожидания входа — минуты, в
            # которые писать было нечем.
            if not self.browser.main_chat:
                await self.browser.open_main_chat(self.primary_user_id)
            token = await self.browser.token()
            if token:
                self._use_token(token)
                log.info("Discord: взяла токен из окна браузера")
                if self.use_api_reads:
                    await self._start_polling()
                else:
                    # По умолчанию её аккаунт в API не ходит вовсе: всё идёт
                    # через окно, где сидит живой человек. Раньше опрос
                    # включался в любом случае, и обещание конфига было
                    # пустым словом.
                    log.info("Discord: чтение через API выключено, читаю окном")
            # Дальше — просто держим состояние окна в актуальном виде.
            # Ошибка здесь не должна убивать канал: человек закрыл окно или
            # Discord перезагрузил страницу — через минуту всё починится.
            failures = 0
            while True:
                await asyncio.sleep(30)
                try:
                    await self.browser.check_login()
                    # Закрепление могло не удаться при запуске: боковая панель
                    # ещё не была загружена. Пробуем снова — иначе отправка в
                    # его личку идёт мимо.
                    if not self.browser.main_chat:
                        await self.browser.open_main_chat(self.primary_user_id)
                    # Вкладки могли появиться не только её руками (например,
                    # через browser.open): входящие из них тоже должны долетать.
                    await self.browser.adopt_pages()
                    failures = 0
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001 - окно могли закрыть
                    failures += 1
                    log.info(
                        "Discord: окно недоступно (%s): %s",
                        type(exc).__name__,
                        exc,
                    )
                    # Чем дольше не работает, тем реже пробуем: иначе она
                    # долбится в мёртвое окно каждые полминуты.
                    await asyncio.sleep(min(300, 5 * failures))
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - ожидание входа не должно ронять сервис
            log.info("Discord: не дождалась входа в браузере (%s): %s", type(exc).__name__, exc)

    async def _pin_main_chat(self, attempts: int = 5) -> str:
        """Закрепить первую вкладку за личкой с главным собеседником.

        При запуске боковая панель ещё пуста, и беседу он не находит. Раньше
        закрепление откладывалось до конца ожидания входа (минуты), а писать
        было нечем: реплики уходили в никуда. Поэтому пробуем сразу и
        повторяем.
        """
        if self.browser is None:
            return ""
        for _ in range(attempts):
            if self.browser.main_chat:
                return self.browser.main_chat
            channel_id = await self.browser.open_main_chat(self.primary_user_id)
            if channel_id:
                return channel_id
            await asyncio.sleep(5)
        return ""

    # --- слежение за личными беседами -----------------------------------------

    async def _start_polling(self) -> None:
        """Включить слежение за личными беседами через API.

        Окно слышит ту беседу, в которой сейчас смотрит, а бесед больше.
        Поэтому она ещё и спрашивает у Discord, где вообще есть новое: так
        ни одна личка не зависит от того, какая вкладка сейчас открыта.
        """
        if self._poll_task is not None:
            return
        try:
            me = await self.api.me()
            self._user_id = str(me.get("id") or "")
            self._username = str(me.get("username") or "")
            # Теперь страница знает, чьи упоминания замечать.
            await self._refresh_mentions()
        except DiscordApiError as exc:
            log.info("Discord: не узнала свой id через API (%s)", exc)
        self._poll_task = asyncio.create_task(self._poll_dms(), name="discord-poll")
        log.info(
            "Discord: слежу за личными беседами через API (раз в %d с)",
            int(self.poll_interval_seconds),
        )

    async def _poll_dms(self) -> None:
        """Раз в минуту спрашивать: где в личках и на серверах появилось новое."""
        while True:
            try:
                await self._check_dms()
                await self._check_guilds()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - опрос не должен ронять сервис
                log.debug("Discord: не проверил беседы: %s", exc)
            await asyncio.sleep(self.poll_interval_seconds)

    async def _check_dms(self) -> None:
        """Забрать новое из всех личных бесед."""
        if not (self.read_token or self.token):
            return
        channels = await self.api.dm_channels()
        for channel in channels:
            channel_id = str(channel.get("id") or "")
            last_message_id = str(channel.get("last_message_id") or "")
            if not channel_id or not last_message_id:
                continue
            known = await self._seen_id(channel_id)
            if known <= 0:
                # Эту беседу она ещё не читала: всё, что там есть, — просто
                # история, а не новости.
                await self._remember_id(channel_id, last_message_id)
                continue
            try:
                if int(last_message_id) <= known:
                    continue
            except (TypeError, ValueError):
                continue
            await self._read_new_messages(channel_id)

    async def _check_guilds(self) -> None:
        """Серверные каналы: ловим только призывы.

        Серверные сообщения сами по себе в беседу не идут, но если позвали —
        это уже к ней, и она отвечает там же.
        """
        if not (self.read_token or self.token):
            return
        for channel in await self._guild_channels():
            channel_id = str(channel.get("id") or "")
            last_message_id = str(channel.get("last_message_id") or "")
            if not channel_id or not last_message_id:
                continue
            guild_id = str(channel.get("guild_id") or "")
            if guild_id:
                self._channel_guild[channel_id] = guild_id
            known = await self._seen_id(channel_id)
            if known <= 0:
                # Канал, который она ещё не читала: всё, что там было, — это
                # история. Но призыв, случившийся только что, пропускать нельзя.
                await self._read_new_messages(
                    channel_id,
                    only_mentions=True,
                    grace_seconds=self.mention_grace_seconds,
                )
                continue
            try:
                if int(last_message_id) <= known:
                    continue
            except (TypeError, ValueError):
                continue
            await self._read_new_messages(channel_id, only_mentions=True)

    async def _guild_channels(self) -> list[dict[str, Any]]:
        """Серверные каналы, где она состоит: спрашиваем у Discord.

        Список каналов меняется редко, но спрашивать приходится каждый раз:
        номер последнего сообщения — это и есть признак нового.
        """
        channels: list[dict[str, Any]] = []
        for guild in await self.api.guilds():
            guild_id = str(guild.get("id") or "")
            if not guild_id:
                continue
            try:
                found = await self.api.guild_channels(guild_id)
            except DiscordApiError as exc:
                log.debug("Discord: не прочитала каналы сервера: %s", exc)
                continue
            channels.extend(found)
        return channels

    async def _read_new_messages(
        self,
        channel_id: str,
        only_mentions: bool = False,
        grace_seconds: float = 0.0,
    ) -> None:
        """Забрать из беседы то, что она ещё не читала.

        only_mentions=True — режим серверного канала: там в беседу идёт
        только призыв по имени, остальное — чужая болтовня.

        grace_seconds — насколько свежим считается призыв в канале, который
        она видит впервые: всё, что было раньше, — это история.
        """
        # Забираем щедро: между опросами могло набежать много сообщений, а
        # пропущенные она уже не увидит никогда.
        messages = await self.api.recent_messages(channel_id, limit=50)
        # Discord отдаёт новые сначала: для порядка в диалоге разворачиваем.
        ordered = sorted(
            (msg for msg in messages if isinstance(msg, dict)),
            key=lambda msg: _message_number(msg),
        )
        # Канал, который она видит впервые, — это история целиком. Призыв,
        # случившийся совсем недавно, — уже к ней.
        first_sight = await self._seen_id(channel_id) <= 0
        # Контекст накапливается по ходу: что было до тега — это часть пачки.
        context: list[dict[str, Any]] = []
        for message in ordered:
            message_id = str(message.get("id") or "")
            author = message.get("author") or {}
            author_id = str(author.get("id") or "")
            text = str(message.get("content") or "").strip()
            # Картинка в сообщении — тоже сообщение: без текста она выглядит
            # пустым, и она бы решила, что ему нечего показать.
            attachments = from_message(message)
            mentioned = self._is_mention(text)
            is_own = bool(self._user_id) and author_id == self._user_id
            if message_id and not await self._seen_message(channel_id, message_id):
                # Считали: что бы это ни было, повторно не переберём. Свои
                # сообщения тоже — иначе опрос всё время перечитывал бы их.
                await self._remember_id(channel_id, message_id)
                if (text or attachments) and not is_own and not author.get("bot"):
                    if mentioned and first_sight and not self._is_recent(
                        message, grace_seconds
                    ):
                        # Старый призыв: это история, а не разговор.
                        log.info(
                            "Discord: старое упоминание в канале %s — не отвечаю",
                            channel_id,
                        )
                    elif mentioned:
                        # К ней обратились: даже от незнакомца, даже в серверном
                        # канале. Это ровно то, о чём она должна узнать.
                        self._mention_channel = channel_id
                        # Окно контекста: дальше в этом канале тегать её
                        # не нужно — тема та же.
                        self._open_context(channel_id)
                        log.info("Discord: позвали в беседе %s — отвечаю", channel_id)
                        await self._process_incoming(
                            channel_id,
                            self._readable(text),
                            mention=self._mention_note(context[-8:]),
                            author_id=author_id,
                            attachments=attachments,
                            context_attachments=self._picture_above(context),
                        )
                    elif only_mentions:
                        if self._context_open(channel_id):
                            # Окно открыто: беседу читает, отвечать не обязана.
                            self._open_context(channel_id)
                            await self._process_incoming(
                                channel_id,
                                text,
                                mention=self._context_note(channel_id),
                                author_id=author_id,
                                attachments=attachments,
                            )
                        # Серверный канал: без призыва это чужая болтовня,
                        # в беседу она не идёт.
                    elif self._is_allowed(author_id):
                        await self._process_incoming(
                            channel_id, text, author_id=author_id, attachments=attachments
                        )
                    else:
                        log.info(
                            "Discord: сообщение от постороннего (id %s) — пропускаю",
                            author_id,
                        )
            if text or attachments:
                content = text
                if attachments:
                    # В контексте она видит, что было картинкой: иначе разговор
                    # выглядит пустым.
                    names = ", ".join(item.label for item in attachments)
                    content = f"{text} (вложение: {names})".strip()
                context.append(
                    {
                        "author": str(
                            author.get("global_name") or author.get("username") or "кто-то"
                        ),
                        "content": content,
                        "attachments": attachments,
                    }
                )

    @staticmethod
    def _picture_above(context: list[dict[str, Any]]) -> list[Attachment]:
        """Картинка из переписки выше призыва.

        В серверном канале картинка и призыв — разные сообщения: «посмотри
        картинку» без самой картинки она разглядеть не могла, только
        догадывалась по слову «вложение». Теперь картинка доходит до неё.

        Ищем недалеко от призыва: картинка из позапрошлой недели — это не то,
        о чём её звали. Если не нашлось, она поднимет переписку сама.
        """
        for item in reversed(context[-PICTURE_ABOVE_LIMIT:]):
            for attachment in item.get("attachments") or []:
                if attachment.is_image:
                    return [attachment]
        return []

    @staticmethod
    def _is_recent(message: dict[str, Any], grace_seconds: float) -> bool:
        """Свежее ли это сообщение.

        Призыв, который случился полчаса назад, — уже не призыв: на него не
        отвечают, как на старые сообщения.
        """
        if grace_seconds <= 0:
            return False
        stamp = str(message.get("timestamp") or "").strip()
        if not stamp:
            return False
        try:
            when = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
        except ValueError:
            return False
        if when.tzinfo is None:
            when = when.replace(tzinfo=UTC)
        age = (datetime.now(UTC) - when).total_seconds()
        return 0 <= age <= grace_seconds

    def _readable(self, text: str) -> str:
        """Текст так, как его видит человек, а не как его отдаёт Discord.

        Discord отдаёт упоминание как «<@id>» — для модели это просто число,
        и она не понимает, что к ней обратились.
        """
        if not text or not self._user_id:
            return text
        name = self.self_name or self._username or "Zera"
        text = text.replace(f"<@!{self._user_id}>", f"@{name}")
        text = text.replace(f"<@{self._user_id}>", f"@{name}")
        return text.strip()

    def _is_mention(self, text: str) -> bool:
        """Упомянули ли её в тексте.

        Discord отдаёт упоминание как «<@id>» (или «<@!id>», если с ником).
        Если id неизвестен, остаётся запасной путь — «@Имя» в тексте.
        """
        if not text:
            return False
        if self._user_id and f"<@{self._user_id}>" in text:
            return True
        if self._user_id and f"<@!{self._user_id}>" in text:
            return True
        lowered = text.casefold()
        for name in (self.self_name, self._username):
            if not name:
                continue
            # Граница после имени: «@Zera» — это она, «@Zeratov» — нет.
            if re.search(rf"@{re.escape(name.casefold())}(?!\w)", lowered):
                return True
        return False

    # --- окно контекста --------------------------------------------------------

    def _open_context(self, channel_id: str) -> None:
        """Позвали: она остаётся в разговоре этого канала.

        Окно скользящее: каждое новое сообщение продлевает его, пока она сама
        не решит, что тема ушла.
        """
        self._context_until[channel_id] = time.time() + self.context_minutes * 60

    def _context_open(self, channel_id: str) -> bool:
        """Открыто ли окно контекста в этом канале."""
        until = float(self._context_until.get(channel_id) or 0.0)
        if until <= 0:
            return False
        if time.time() > until:
            self._context_until.pop(channel_id, None)
            return False
        return True

    def _close_context(self, channel_id: str) -> None:
        """Тема ушла — разговор закрыт."""
        self._context_until.pop(channel_id, None)

    def _context_note(self, channel_id: str) -> str:
        """Строка для промпта: она в контексте канала."""
        minutes = max(1, int(self.context_minutes))
        return (
            f"Ты в контексте этого канала: тебя позвали, и разговор всё тот же "
            f"(окно {minutes} мин, каждое сообщение его продлевает). Отвечать "
            "не обязана на каждое сообщение — только если есть повод, и тому, "
            "кому по делу. Если тема ушла — промолчи, и разговор закроется."
        )

    def _use_token(self, token: str) -> None:
        """Токен из окна: он годится для чтения, но не для отправки.
        Отправку через API мы не включаем: Discord считает такие запросы
        самостоятельным письмом и метит аккаунт.
        """
        self.read_token = token
        self.api.use_token(token)
        self.connection.use_token(token)

    async def stop(self) -> None:
        await self.connection.stop()
        for task in self._incoming_task.values():
            task.cancel()
        for task in self._incoming_task.values():
            with contextlib.suppress(asyncio.CancelledError):
                await task
        self._incoming_task.clear()
        self._incoming.clear()
        self._incoming_mention.clear()
        if self._poll_task is not None:
            self._poll_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._poll_task
            self._poll_task = None
        if self._browser_task is not None:
            self._browser_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._browser_task
            self._browser_task = None
        if self._retry_task is not None:
            self._retry_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._retry_task
            self._retry_task = None
        if self.browser is not None:
            await self.browser.close()
        await self.api.close()
        log.info("Discord: канал остановлен")

    # --- события шлюза --------------------------------------------------------

    async def _handle_event(self, event: str, data: dict[str, Any]) -> None:
        if event == "MESSAGE_CREATE":
            await self._handle_message(data)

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
        attachments = from_message(data)
        if not (text or attachments) or not channel_id:
            return
        if str(data.get("guild_id") or "").strip():
            # Серверный канал: в чат пересылается только личка. Сервер она
            # читает сама, когда захочет, и отвечает там сама.
            log.info("Discord: сообщение из серверного канала (%s) — в чат не несу", channel_id)
            return
        if await self._seen_message(channel_id, str(data.get("id") or "")):
            return
        # Запоминаем ДО обработки: если отправка сорвётся, она всё равно уже
        # прочитала это сообщение, и перезапуск не должен начать переписку заново.
        await self._remember_id(channel_id, str(data.get("id") or ""))
        await self._process_incoming(
            channel_id,
            text,
            author_id=str(author.get("id") or ""),
            attachments=attachments,
            owner=await self.is_owner(
                str(author.get("global_name") or author.get("username") or ""),
                "",
                str(author.get("id") or ""),
            ),
        )

    async def _handle_browser_message(self, data: dict[str, Any]) -> None:
        """Новое сообщение, прочитанное прямо из окна браузера."""
        author = str(data.get("author") or "").strip()
        text = str(data.get("content") or "").strip()
        channel_id = str(data.get("channel_id") or "")
        # Картинка в сообщении: в окне у неё только адрес, без текста.
        attachments = from_dom(data)
        # В сообщении есть что-то похожее на картинку, даже если её адрес
        # ещё не загрузился: такое сообщение нельзя выбрасывать как пустое.
        has_media = bool(data.get("has_media"))
        # Тегнули её: к ней обратились, а не просто написали рядом.
        mentioned = bool(data.get("mentioned"))
        if not (text or attachments or has_media) or not channel_id:
            return
        guild_id = str(data.get("guild") or "").strip()
        in_context = bool(guild_id) and not mentioned and self._context_open(channel_id)
        if guild_id and not mentioned and not in_context:
            # Серверный канал: в чат пересылается только личка. Но если
            # позвали — это уже к ней, и она отвечает там же.
            log.info("Discord: сообщение из серверного канала (%s) — в чат не несу", channel_id)
            return
        if guild_id:
            # Какому серверу принадлежит канал: без этого ответ ушёл бы в
            # личку вместо того канала, где её позвали.
            self._channel_guild[channel_id] = guild_id
        if self.self_name and author.casefold() == self.self_name.casefold():
            return  # это она сама
        if not mentioned and not in_context and not self._is_allowed_name(author):
            log.info("Discord: сообщение от постороннего (%s) — пропускаю", author or "?")
            return
        if await self._seen_message(channel_id, str(data.get("id") or "")):
            return
        # Как и в шлюзе: прочитано — значит прочитано, даже если ответ не ушёл.
        await self._remember_id(channel_id, str(data.get("id") or ""))
        if has_media and not attachments:
            # В окне видно картинку, но адрес ещё не подставился. API знает
            # настоящее вложение; без этого сообщение с одной картинкой
            # выглядело бы пустым и терялось бы.
            attachments = await self._attachments_from_api(
                channel_id, str(data.get("id") or "")
            )
        if not (text or attachments):
            log.info(
                "Discord: в сообщении была картинка, но адрес не удалось достать (канал %s)",
                channel_id,
            )
            return
        if mentioned:
            # Запоминаем, где позвали: «читать выше» нужно в той же беседе.
            self._mention_channel = channel_id
            # Окно контекста: дальше в этом канале тегать её не нужно.
            self._open_context(channel_id)
            log.info("Discord: позвали в беседе %s — отвечаю", channel_id)
            await self._process_incoming(
                channel_id,
                self._readable(text),
                mention=self._mention_note(data.get("before") or []),
                author_id=str(data.get("user_id") or ""),
                attachments=attachments,
                context_attachments=self._picture_above_browser(data.get("before") or []),
                owner=await self.is_owner(
                    author,
                    str(data.get("avatar") or ""),
                    str(data.get("user_id") or ""),
                ),
            )
            return
        if in_context:
            # Окно открыто: беседу читает, отвечать не обязана. Каждое
            # сообщение продлевает окно, пока тема та же.
            self._open_context(channel_id)
            log.info("Discord: канал %s — она в контексте, читаю", channel_id)
            await self._process_incoming(
                channel_id,
                text,
                mention=self._context_note(channel_id),
                author_id=str(data.get("user_id") or ""),
                attachments=attachments,
                owner=await self.is_owner(
                    author,
                    str(data.get("avatar") or ""),
                    str(data.get("user_id") or ""),
                ),
            )
            return
        await self._process_incoming(
            channel_id,
            text,
            attachments=attachments,
            owner=await self.is_owner(
                author,
                str(data.get("avatar") or ""),
                str(data.get("user_id") or ""),
            ),
        )

    @staticmethod
    def _picture_above_browser(before: Any) -> list[Attachment]:
        """Картинка из переписки выше призыва — окно Discord.

        Как и в канале по API: картинка и призыв — разные сообщения, и без неё
        она только гадала бы, о какой картинке речь.
        """
        items = [item for item in (before or []) if isinstance(item, dict)]
        for item in reversed(items):
            for attachment in from_dom(item):
                if attachment.is_image:
                    return [attachment]
        return []

    @staticmethod
    def _mention_note(before: Any) -> str:
        """Заметка для контекста: к ней обратились, и вот что было до призыва.

        Это контекст разговора, а не слова, которые ей сказали, — поэтому
        уходит отдельной строкой в контекст, а не в текст сообщения.
        """
        lines = [MENTION_MARK]
        items = [item for item in (before or []) if isinstance(item, dict)]
        if items:
            lines.append("Что было до тега:")
            for item in items:
                who = str(item.get("author") or "").strip() or "кто-то"
                content = str(item.get("content") or "").strip()
                names = ", ".join(att.label for att in from_dom(item) if att.is_image)
                if names:
                    # Картинка видна в контексте как вложение: иначе строка
                    # выглядит пустой, и она не поймёт, о чём речь.
                    content = f"{content} (вложение: {names})".strip()
                lines.append(f"- {who}: {content}")
        return "\n".join(lines)

    async def read_above(self, limit: int = 10, channel_id: str = "") -> dict[str, Any]:
        """Поднять переписку в окне и вернуть то, что было выше.

        Когда позвали, а что было до тега — непонятно, она читает выше сама.
        """
        if self.browser is None:
            return {"ok": False, "reason": "окно браузера не открыто"}
        where = str(channel_id or "").strip() or self._mention_channel
        try:
            messages = await self.browser.read_above(
                limit=limit,
                channel_id=where,
                guild_id=self._channel_guild.get(where, ""),
            )
        except Exception as exc:  # noqa: BLE001 - окно могло закрыться
            log.info("Discord: не подняла переписку: %s", exc)
            return {"ok": False, "reason": "не подняла переписку"}
        if not messages:
            return {"ok": True, "messages": [], "reason": "выше ничего не нашлось"}
        return {"ok": True, "messages": messages}

    # --- что она уже видела ---------------------------------------------------

    def _last_seen_id(self, channel_id: str) -> int:
        """Номер последнего прочитанного сообщения в беседе."""
        conn = getattr(self.dialogue, "conn", None)
        if conn is None:
            return 0
        try:
            return int(get_kv(conn, f"{LAST_ID_KEY}:{channel_id}", "0") or 0)
        except Exception as exc:  # noqa: BLE001 - номер сообщения не прочитался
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

    async def _seen_id(self, channel_id: str) -> int:
        """Номер последнего прочитанного сообщения. Чтение базы — вне цикла."""
        return await run_db(self._last_seen_id, channel_id)

    async def _seen_message(self, channel_id: str, message_id: str) -> bool:
        """Видела ли она это сообщение. Чтение базы — вне цикла."""
        return await run_db(self._already_seen, channel_id, message_id)

    def _remember_id_sync(self, channel_id: str, message_id: str) -> None:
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
        except Exception as exc:  # noqa: BLE001 - номер сообщения не сохранился
            log.debug("Discord: не запомнила номер сообщения: %s", exc)

    async def _remember_id(self, channel_id: str, message_id: str) -> None:
        """Запомнить прочитанное сообщение. Запись идёт в поток БД."""
        await run_db(self._remember_id_sync, channel_id, message_id)

    async def _process_incoming(
        self,
        channel_id: str,
        text: str,
        mention: str = "",
        author_id: str = "",
        attachments: list[Attachment] | None = None,
        context_attachments: list[Attachment] | None = None,
        owner: bool = False,
    ) -> None:
        """Входящее сообщение: копим и отвечаем, когда он закончит писать.

        Человек пишет несколькими сообщениями («ты там за книгами?» — «нет» —
        «может, дать твиттер-аккаунт?»). Отвечать на каждое отдельно — значит
        повторяться и выглядеть так, будто она не поняла вопрос. Поэтому
        ждём тишины и отвечаем один раз на всю пачку.

        mention — если к ней обратились, тут то, что было в беседе до призыва.
        author_id — кто написал: главный собеседник или нет.
        attachments — картинки из сообщения: их надо разглядеть.
        context_attachments — картинки из переписки выше: в серверном канале
        картинка и призыв — разные сообщения, и без неё она не поняла бы,
        о какой картинке речь.
        """
        self._last_chat = (channel_id, time.time())
        await self._remember_chat(channel_id)
        log.info("Discord: новое сообщение, канал %s", channel_id)
        # «Стоп» ловим сразу, не дожидаясь тишины: иначе остановка пришла бы
        # после того, как ход и так закончился, и ничего бы не остановила.
        if self._is_stop(text):
            await self._stop_turn(channel_id)
            return
        self._incoming.setdefault(channel_id, []).append(text)
        # Чьи это слова: по этому флагу они разрешают печатать и нажимать.
        self._incoming_owner.setdefault(channel_id, []).append(bool(owner))
        if mention:
            self._incoming_mention[channel_id] = mention
        if author_id:
            self._incoming_author[channel_id] = author_id
        if attachments:
            self._note_attachments(channel_id, attachments)
        if context_attachments:
            self._note_attachments(channel_id, context_attachments)
        if self.bundle_wait_seconds <= 0:
            # Без ожидания тишины отвечаем сразу: так проверяют сам диалог.
            texts = self._incoming.pop(channel_id, [])
            picture = await self._attachment_picture_for(channel_id)
            await self._answer(
                channel_id,
                texts,
                self._incoming_mention.pop(channel_id, ""),
                self._incoming_author.pop(channel_id, ""),
                picture=picture,
            )
            return
        task = self._incoming_task.get(channel_id)
        if task is not None and not task.done():
            task.cancel()
        self._incoming_task[channel_id] = asyncio.create_task(
            self._reply_to_incoming(channel_id), name=f"discord-turn-{channel_id}"
        )

    # --- вложения -------------------------------------------------------------

    async def _attachments_from_api(
        self, channel_id: str, message_id: str
    ) -> list[Attachment]:
        """Вложения из API, если в окне адрес картинки не разобрался."""
        browser = self.browser
        if browser is None or not message_id:
            return []
        message: dict[str, Any] | None = None
        for attempt in (1, 2):
            try:
                message = await browser.message_from_api(channel_id, message_id)
            except Exception as exc:  # noqa: BLE001 - API мог не ответить
                log.info(
                    "Discord: вложение через API не достала (попытка %s): %s",
                    attempt,
                    exc,
                )
                message = None
            if message:
                break
            if attempt == 1:
                # После перезапуска страница могла ещё не догрузиться.
                await asyncio.sleep(API_RETRY_DELAY_S)
        if not message:
            log.info(
                "Discord: API не отдал сообщение %s (канал %s)",
                message_id,
                channel_id,
            )
            return []
        items = from_message(message)
        if items:
            names = ", ".join(item.label for item in items)
            log.info("Discord: вложение взяла из API (%s)", names)
        else:
            log.info("Discord: в сообщении %s API не увидел вложений", message_id)
        return items

    def _note_attachments(self, channel_id: str, attachments: list[Attachment]) -> None:
        """Картинки из сообщения: разглядеть и запомнить, что она увидела."""
        items = self._incoming_attachments.setdefault(channel_id, [])
        for item in attachments:
            if item not in items:
                items.append(item)
        task = self._attachment_task.get(channel_id)
        if task is not None and not task.done():
            # Описание уже идёт: новые вложения оно подхватит само.
            return
        self._attachment_task[channel_id] = asyncio.create_task(
            self._describe_attachments(channel_id), name=f"discord-attach-{channel_id}"
        )

    async def _describe_attachments(self, channel_id: str) -> None:
        """Разглядеть вложения: модель со зрением смотрит картинку и говорит словами."""
        while True:
            items = list(self._incoming_attachments.get(channel_id) or [])
            if not items:
                self._incoming_attachments.pop(channel_id, None)
                return
            try:
                pictures = await describe_attachments(getattr(self.dialogue, "router", None), items)
            except Exception as exc:  # noqa: BLE001 - картинка не та, беда не наша
                log.info("Discord: вложения не разглядели: %s", exc)
                pictures = []
            if pictures:
                self._attachment_pictures.setdefault(channel_id, []).extend(pictures)
            # Убираем то, что разглядели: всё остальное пришло позже.
            self._incoming_attachments[channel_id] = [
                item for item in (self._incoming_attachments.get(channel_id) or []) if item not in items
            ]

    async def _attachment_picture_for(self, channel_id: str) -> dict[str, Any] | None:
        """Дождаться описания картинок: отвечать, не разглядев их, — значит врать.

        Возвращает картинку целиком: и слова о ней, и саму картинку — модель
        должна увидеть её своими глазами, а не читать чужой пересказ.
        """
        task = self._attachment_task.get(channel_id)
        if task is not None and not task.done():
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=ATTACHMENT_WAIT_SECONDS)
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - не разглядели, ответим без этого
                pass
        pictures = self._attachment_pictures.pop(channel_id, [])
        self._attachment_task.pop(channel_id, None)
        return as_picture(pictures)

    async def _reply_to_incoming(self, channel_id: str) -> None:
        """Дождаться тишины и ответить на всё, что пришло подряд."""
        try:
            await asyncio.sleep(self.bundle_wait_seconds)
            # Человек дробит ответ на части: между ними он печатает. Увидев
            # индикатор, ждём дальше — отвечать на половину фразы значит
            # ответить не на то.
            waited = 0.0
            limit = float(getattr(self.config.channels["discord"], "typing_wait_seconds", 0) or 0)
            while limit > waited and await self.someone_typing(channel_id):
                await asyncio.sleep(1.0)
                waited += 1.0
            if waited:
                log.info("Discord: жду, пока он допишет (%.0f с)", waited)
        except asyncio.CancelledError:
            raise
        texts = self._incoming.pop(channel_id, [])
        owners = self._incoming_owner.pop(channel_id, [])
        mention = self._incoming_mention.pop(channel_id, "")
        author_id = self._incoming_author.pop(channel_id, "")
        # Пачка считается его словами, только если каждое сообщение в ней его.
        owner = bool(owners) and all(owners)
        self._incoming_task.pop(channel_id, None)
        if not texts:
            return
        picture = await self._attachment_picture_for(channel_id)
        if len(texts) > 1:
            log.info("Discord: отвечаю на %d сообщений подряд, канал %s", len(texts), channel_id)
        await self._answer(
            channel_id, texts, mention, author_id, picture=picture, owner=owner
        )

    def _is_stop(self, text: str) -> bool:
        """Слово остановки — ровно то, что им названо в конфиге."""
        word = (getattr(self.config.tools, "stop_word", "") or "").strip().casefold()
        if not word:
            return False
        return str(text or "").strip().casefold() == word

    async def _stop_turn(self, channel_id: str) -> None:
        """Остановить её текущий ход в этой беседе."""
        dialogue = getattr(self, "dialogue", None)
        stopped = False
        if dialogue is not None and hasattr(dialogue, "stop"):
            stopped = bool(dialogue.stop(CHANNEL_NAME, self.chat_id(channel_id)))
        await self._send(channel_id, STOP_REPLY, chat_id=self.chat_id(channel_id))
        log.info(
            "Discord: %s",
            "ход остановлен" if stopped else "останавливать было нечего",
        )

    async def _answer(
        self,
        channel_id: str,
        texts: list[str],
        mention: str = "",
        author_id: str = "",
        picture: dict[str, Any] | None = None,
        owner: bool = False,
    ) -> None:
        """Диалог, ответ, доставка."""
        text = "\n".join(texts)

        typing = asyncio.create_task(self._typing_loop(channel_id))
        try:
            await self._start_typing(channel_id)
            reply = await self._dialogue_reply(
                self.chat_id(channel_id),
                text,
                mention,
                author_id,
                picture=picture,
                owner=owner,
            )
        finally:
            typing.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await typing
        if reply:
            await self._send(channel_id, reply, chat_id=self.chat_id(channel_id))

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

    async def is_owner(self, name: str = "", avatar: str = "", user_id: str = "") -> bool:
        """Это он — тот, чьи слова разрешают ей печатать и нажимать.

        Сначала ник и аватарка: ник можно сменить, аватарку — нет. Если сразу
        не вышло, спрашиваем список друзей: там он есть (оба его аккаунта).

        Чужое сообщение — даже с его ником — разрешением не является: поэтому
        проверка по друзьям идёт только после неудачи, а не вместо неё.
        """
        if (
            self.owner_names
            and str(name or "").strip().casefold() in self.owner_names
            and (not self.owner_avatar or self.owner_avatar in str(avatar or ""))
        ):
            return True
        # Сразу не определили: он может быть в друзьях.
        return await self._is_friend(name, user_id)

    async def _is_friend(self, name: str, user_id: str = "") -> bool:
        """Есть ли этот человек в её списке друзей.

        Друзей она спрашивает нечасто: список кэшируется, иначе на каждый
        чужой репликой мы ходили бы в окно браузера.
        """
        if self.browser is None:
            return False
        friends = await self._friends_cached()
        if not friends:
            return False
        wanted_id = str(user_id or "").strip()
        if wanted_id and wanted_id in {str(item.get("id") or "").strip() for item in friends}:
            return True
        wanted_name = str(name or "").strip().casefold()
        if not wanted_name:
            return False
        return any(
            wanted_name == str(item.get("name") or "").strip().casefold() for item in friends
        )

    async def _friends_cached(self) -> list[dict[str, Any]]:
        """Список друзей из окна браузера: не чаще, чем раз в пять минут."""
        now = time.time()
        if self._friends_cache and now - self._friends_at < FRIENDS_CACHE_SECONDS:
            return self._friends_cache
        try:
            friends = await self.browser.list_friends()
        except Exception as exc:  # noqa: BLE001 - список друзей не критичен
            log.info("Discord: список друзей не прочитан (%s): %s", type(exc).__name__, exc)
            return self._friends_cache
        self._friends_cache = [item for item in friends if isinstance(item, dict)]
        self._friends_at = now
        return self._friends_cache

    async def _dialogue_reply(
        self,
        chat_id: str,
        text: str,
        mention: str = "",
        author_id: str = "",
        picture: dict[str, Any] | None = None,
        owner: bool = False,
    ) -> str:
        """Гоняет общий диалог и возвращает реплику."""
        if self.lifecycle is not None:
            self.lifecycle.on_message(text=text)
        # В серверном канале ей можно промолчать: отвечать на каждое сообщение
        # беседы нельзя, и решает она сама.
        may_silence = bool(self._channel_guild.get(chat_id))
        try:
            stream = await self.dialogue.handle(
                CHANNEL_NAME,
                chat_id,
                text,
                mention=mention,
                author_id=author_id,
                picture=picture,
                may_silence=may_silence,
                owner=owner,
            )
        except Exception as exc:  # noqa: BLE001 - канал не должен ронять сервис
            log.error("Discord: диалог упал (%s): %s", type(exc).__name__, exc)
            if self.lifecycle is not None:
                self.lifecycle.mark_idle()
            return "Что-то сломалось, я не смогла ответить."

        reply = ""
        while True:
            event = await stream.queue.get()
            if event.type in {"done", "error"}:
                reply = str(event.data.get("text") or event.data.get("reason") or "")
                break

        # Она промолчала: тема в этом канале её больше не держит — окно
        # контекста закрывается, и снова звать её придётся.
        if not reply.strip() and may_silence and self._context_open(chat_id):
            log.info("Discord: канал %s — она промолчала, окно контекста закрыто", chat_id)
            self._close_context(chat_id)
        if self.lifecycle is not None:
            self.lifecycle.mark_idle()
        return reply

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
        dedupe: bool = False,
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

        dedupe=True — повторная отправка: если такое сообщение уже в беседе,
        второй раз оно не пишется.
        """
        if self._restricted_until > time.time() and not force:
            wait = int((self._restricted_until - time.time()) // 60) + 1
            log.info(
                "Discord: отправка отложена — Discord ограничил аккаунт, ждём ещё %d мин",
                wait,
            )
            reply_id = await self._reply_id(chat_id)
            await self._mark_not_delivered(
                chat_id, "Discord ограничил отправку, ждём", reply_id
            )
            self._queue_pending(channel_id, text, chat_id, reply_id)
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
            browser_reason = ""
            if self.browser is not None:
                # Готовность окна проверяется на живо: записанный флаг успевал
                # устареть, и отправка молча уходила в никуда — реплика была в
                # базе, а в беседе её не было.
                if not await self.browser.ensure_ready():
                    browser_reason = "окно браузера не готово"
                elif await self._send_via_browser(channel_id, chunks, chat_id, dedupe=dedupe):
                    return True
                else:
                    browser_reason = "окно браузера не справилось"
            if not self.token:
                # Пути через API нет: Discord считает такие запросы самостоятельной
                # отправкой и метит аккаунт. Туда не стучимся вообще.
                # Но молчать об этом нельзя: реплика осталась бы в базе и
                # выгляделала бы отправленной.
                reason = browser_reason or "писать нечем"
                log.warning("Discord: %s — сообщение не доставлено", reason)
                reply_id = await self._reply_id(chat_id)
                await self._mark_not_delivered(chat_id, reason, reply_id)
                self._queue_pending(channel_id, text, chat_id, reply_id)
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
                    await self._restrict_until(time.time() + RESTRICTED_COOLDOWN_SECONDS)
                    reason = "Discord ограничил отправку личных сообщений"
                    break
                except DiscordApiError as exc:
                    log.error("Discord: не отправила сообщение: %s", exc)
                    reason = str(exc)
                    break

            if reason:
                reply_id = await self._reply_id(chat_id)
                await self._mark_not_delivered(chat_id, reason, reply_id)
                self._queue_pending(channel_id, text, chat_id, reply_id)
                return False
            return True

    def _queue_pending(
        self,
        channel_id: str,
        text: str,
        chat_id: str | None,
        message_id: int | None = None,
    ) -> None:
        """Отложить реплику, которая не дошла: окно вернётся — и она уйдёт.

        Без этого сообщение просто исчезает: в базе оно есть, в беседе его
        нет, и человек решает, что она промолчала.
        """
        if not text.strip():
            return
        if any(
            item["channel_id"] == channel_id and item["text"] == text
            for item in self._pending
        ):
            return
        if len(self._pending) >= PENDING_LIMIT:
            # Дальше очередь не растёт: старые реплики всё равно уже неактуальны.
            self._pending.pop(0)
        self._pending.append(
            {
                "channel_id": channel_id,
                "text": text,
                "chat_id": chat_id,
                "message_id": message_id,
            }
        )
        log.info("Discord: реплика отложена до отправки (%d в очереди)", len(self._pending))

    async def _retry_pending(self) -> None:
        """Отправляет отложенное, как только окно снова готово."""
        while True:
            try:
                await asyncio.sleep(PENDING_RETRY_SECONDS)
                await self._retry_pending_once()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - очередь не должна ронять сервис
                log.info("Discord: не смогла отправить отложенное (%s)", exc)

    async def _retry_pending_once(self) -> bool:
        """Одна попытка отправить отложенное. True — реплика ушла."""
        if not self._pending:
            return False
        if self.browser is None or not await self.browser.ensure_ready():
            return False
        item = self._pending[0]
        # Повтор идёт с dedupe: если сообщение уже в беседе (оно могло уйти
        # даже тогда, когда подтверждения мы не дождались), второй раз его
        # не пишем — иначе в чате живут дубли.
        sent = await self._send(
            item["channel_id"], item["text"], chat_id=item["chat_id"], dedupe=True
        )
        if not sent:
            return False
        self._pending.pop(0)
        log.info("Discord: отправила то, что раньше не дошло")
        await self._mark_delivered(item["chat_id"], item.get("message_id"))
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

    async def _limits_stop(self) -> str:
        """Ограничение аккаунта и пауза между сообщениями — для всех отправок.

        Серверный канал, личка и файл шли мимо этих правил: серия сообщений
        подряд — метка спама, а во время кулдауна «Discord ограничил аккаунт»
        стучаться ещё хуже. Пустая строка — отправлять можно.
        """
        if self._restricted_until > time.time():
            wait = int((self._restricted_until - time.time()) // 60) + 1
            return f"Discord ограничил аккаунт, ждём ещё {wait} мин"
        await self._wait_send_slot()
        return ""

    async def _send_via_browser(
        self, channel_id: str, chunks: list[str], chat_id: str | None, dedupe: bool = False
    ) -> str:
        """Отправка через окно браузера: там настоящий веб-клиент.

        Возвращает id доставленного сообщения (пустая строка — не дошло).
        """
        guild_id = self._channel_guild.get(channel_id, "")
        try:
            if guild_id:
                # Серверный канал: адрес другой, вкладка навигации.
                message = await self.browser.send_to(guild_id, channel_id, chunks, dedupe=dedupe)
            else:
                message = await self.browser.send(channel_id, chunks, dedupe=dedupe)
        except DiscordBrowserCaptcha as exc:
            # Проверку решает человек в окне: кодом это не обойти и не нужно.
            log.error("Discord: %s — реши её в открытом окне", exc)
            await self._mark_not_delivered(
                chat_id, "требуется подтверждение в окне браузера"
            )
            return ""
        except DiscordMessageNotDelivered as exc:
            # Аккаунт ограничен: сообщение показано, но не отправлено. Ждём
            # долго и не стучимся — частые попытки Discord считает за спам.
            log.error("Discord: %s", exc)
            await self._restrict_until(time.time() + NOT_DELIVERED_COOLDOWN_SECONDS)
            await self._mark_not_delivered(chat_id, "Discord ограничил аккаунт, ждёт")
            return ""
        except DiscordBrowserError as exc:
            log.error("Discord: окно браузера не справилось: %s", exc)
            await self._mark_not_delivered(chat_id, f"окно браузера: {exc}")
            return ""
        except Exception as exc:  # noqa: BLE001 - окно могли закрыть посреди набора
            log.error("Discord: не отправила: %s", exc)
            await self._mark_not_delivered(chat_id, "окно браузера не справилось")
            return ""
        message_id = str(message.get("id") or "")
        log.info("Discord: отправила через окно браузера (сообщение %s)", message_id or "—")
        return message_id

    def _mark_not_delivered_sync(
        self, chat_id: str | None, reason: str, message_id: int | None = None
    ) -> None:
        """Отметить в памяти, что реплика не дошла: молчать об этом нельзя."""
        if not chat_id:
            return
        conn = getattr(self.dialogue, "conn", None)
        if conn is None:
            return
        try:
            with transaction(conn):
                store.mark_delivery_failed(
                    conn, CHANNEL_NAME, chat_id, reason, message_id=message_id
                )
        except Exception as exc:  # noqa: BLE001 - пометка не должна ронять канал
            log.warning("Discord: не смогла отметить недоставленное (%s): %s", type(exc).__name__, exc)

    async def _mark_not_delivered(
        self, chat_id: str | None, reason: str, message_id: int | None = None
    ) -> None:
        """Пометка о недоставке. Запись идёт в поток БД."""
        await run_db(self._mark_not_delivered_sync, chat_id, reason, message_id)

    def _mark_delivered_sync(self, chat_id: str | None, message_id: int | None = None) -> None:
        """Реплика всё-таки ушла — пометка о недоставленности лишняя."""
        if not chat_id:
            return
        conn = getattr(self.dialogue, "conn", None)
        if conn is None:
            return
        try:
            with transaction(conn):
                store.mark_delivered(conn, CHANNEL_NAME, chat_id, message_id=message_id)
        except Exception as exc:  # noqa: BLE001 - пометка не должна ронять канал
            log.warning("Discord: не смогла снять пометку о доставке (%s)", type(exc).__name__)

    async def _mark_delivered(self, chat_id: str | None, message_id: int | None = None) -> None:
        """Снять пометку о недоставке. Запись идёт в поток БД."""
        await run_db(self._mark_delivered_sync, chat_id, message_id)

    def _last_reply_id(self, chat_id: str | None) -> int | None:
        """Id последней её реплики в беседе: пометка должна попасть именно в неё.

        Отправка идёт после того, как реплика сохранена, поэтому последняя
        запись — это ровно то сообщение, которое мы отправляем.
        """
        if not chat_id:
            return None
        conn = getattr(self.dialogue, "conn", None)
        if conn is None:
            return None
        try:
            row = conn.execute(
                "SELECT id FROM messages WHERE channel = ? AND chat_id = ? AND role = 'her' "
                "ORDER BY id DESC LIMIT 1",
                (CHANNEL_NAME, chat_id),
            ).fetchone()
        except Exception as exc:  # noqa: BLE001 - база может быть занята
            log.debug("Discord: не нашла id реплики (%s): %s", type(exc).__name__, exc)
            return None
        return int(row["id"]) if row else None

    async def _reply_id(self, chat_id: str | None) -> int | None:
        """Id последней её реплики. Чтение базы — вне цикла событий."""
        return await run_db(self._last_reply_id, chat_id)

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

    def typing_now(self, channel_id: str) -> bool:
        """Печатает ли сейчас тот, с кем она говорит (по последней проверке).

        Проверка идёт в фоне: из размышления нельзя ждать ответа браузера,
        поэтому здесь лежит то, что видели секунду назад.
        """
        seen = float(self._typing.get(str(channel_id), 0.0))
        return bool(seen and (time.time() - seen) < 6.0)

    async def someone_typing(self, channel_id: str) -> bool:
        """Печатает ли сейчас тот, с кем она говорит: свежая проверка окна."""
        if self.browser is None:
            return False
        try:
            return bool(await self.browser.someone_typing())
        except Exception as exc:  # noqa: BLE001 - вкладку могли переключить
            log.debug("Discord: не поняла, печатает ли собеседник: %s", exc)
            return False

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
        typing = self._typing_note()
        if typing:
            return typing
        return self._window_note()

    def _typing_note(self) -> str:
        """Он сейчас печатает: сообщение, скорее всего, не дописано."""
        for seen in self._typing.values():
            if seen and (time.time() - seen) < 6.0:
                return (
                    "Он сейчас печатает в этой беседе: сообщение, скорее всего, "
                    "не дописано, и ждать его надо. Отвечать на половину фразы — "
                    "значит отвечать не на то."
                )
        return ""

    def _window_note(self) -> str:
        """Окно закрыли — писать в Discord нечем, и она обязана об этом знать.

        Это касается любого канала: спрашивают её в панели, а ответ в Discord
        всё равно не уйдёт. Молчать об этом нельзя — лучше сказать прямо.
        """
        if self.browser is None:
            return ""
        state = self.browser.status()
        if not state.get("running", True):
            reason = str(state.get("error") or "").strip()
            detail = f" ({reason})" if reason else ""
            return (
                f"Окно Discord сейчас закрыто{detail}, поэтому написать в него нечем. "
                "Скажи об этом тому, кто ждёт ответа, и не выдумывай, что сообщение дошло."
            )
        if not state.get("logged_in", True):
            return (
                "Окно Discord ещё не вошло в аккаунт, поэтому написать в него нечем. "
                "Скажи об этом тому, кто ждёт ответа, и не выдумывай, что сообщение дошло."
            )
        return ""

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
            # Реплики, которые ждут отправки: панель показывает их честно.
            "pending": len(self._pending),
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
            # Адреса картинок: без них она в канале картинку не увидит.
            images = [str(url) for url in (message.get("images") or []) if str(url).strip()]
            if not text and not images:
                continue
            # Системные сообщения автора не имеют: «X вступил на сервер».
            line = f"{author}: {text}" if author else text
            if images:
                line = f"{line} (картинка: {', '.join(images)})".strip()
            items.append(line)
        return {"source": title, "items": items}

    async def write_server_channel(
        self, server: str = "", channel: str = "", text: str = ""
    ) -> dict[str, Any]:
        """Написать в канал сервера — как человек, посимвольно."""
        if self.browser is None:
            return {"ok": False, "reason": "Discord не подключён"}
        if not text.strip():
            return {"ok": False, "reason": "нечего писать"}
        blocked = await self._limits_stop()
        if blocked:
            return {"ok": False, "reason": blocked}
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

    # --- файлы: картинки и документы --------------------------------------------

    async def _send_file_to_channel(
        self, path: str, text: str, server: str, channel: str
    ) -> dict[str, Any]:
        """Отправить файл в канал сервера."""
        target = await self._resolve_channel(server, channel)
        if target is None:
            return {"ok": False, "reason": "не нашла такой канал"}
        guild_id, channel_id, title = target
        try:
            message = await self.browser.send_file(channel_id, path, text, guild_id=guild_id)
        except DiscordBrowserError as exc:
            log.error("Discord: не отправила файл в канал %s: %s", title, exc)
            return {"ok": False, "reason": str(exc)}
        return {
            "ok": True,
            "source": title,
            "id": str(message.get("id") or ""),
            "file": str(message.get("file") or ""),
        }

    async def _resolve_file_chat(self, chat: str, chat_id: str) -> tuple[str, str, str]:
        """Беседа для файла: канал, название и причина отказа."""
        direct = self._channel_from_chat_id(chat_id)
        if direct:
            channel_id, source = direct
            return channel_id, source, ""
        name = str(chat or "").strip()
        if not name:
            return self.browser.main_chat, "его личка", ""
        opened = await self.browser.open_friend_dm(name)
        if not opened.get("ok"):
            return "", "", str(opened.get("reason") or "не открылась беседа")
        return str(opened.get("id") or ""), str(opened.get("friend") or name), ""

    async def send_file(
        self,
        path: str = "",
        caption: str = "",
        chat: str = "",
        server: str = "",
        channel: str = "",
        chat_id: str = "",
    ) -> dict[str, Any]:
        """Отправить файл: снимок экрана, картинку или документ.

        Куда отправлять — в его личку (по умолчанию), в беседу с другом
        (по имени), в канал сервера (по названию сервера и канала) или в
        конкретную беседу Discord (по chat_id вида «discord:<id>»).
        """
        if self.browser is None:
            return {"ok": False, "reason": "Discord не подключён"}
        # Перед отправкой окно должно быть живо и открыто: иначе файл
        # уйдёт в никуда, а человек решит, что снимок отправлен.
        if not await self.browser.ensure_ready():
            return {"ok": False, "reason": "окно Discord не готово к отправке"}
        text = str(caption or "").strip()
        blocked = await self._limits_stop()
        if blocked:
            return {"ok": False, "reason": blocked}
        if server or channel:
            return await self._send_file_to_channel(path, text, server, channel)
        channel_id, source, error = await self._resolve_file_chat(chat, chat_id)
        if error:
            return {"ok": False, "reason": error}
        if not channel_id:
            return {"ok": False, "reason": "не знаю, в какую беседу писать"}
        try:
            message = await self.browser.send_file(channel_id, path, text)
        except DiscordBrowserError as exc:
            log.error("Discord: не отправила файл: %s", exc, exc_info=True)
            return {"ok": False, "reason": str(exc)}
        return {
            "ok": True,
            "source": source,
            "id": str(message.get("id") or ""),
            "file": str(message.get("file") or ""),
        }

    def _channel_from_chat_id(self, chat_id: str) -> tuple[str, str] | None:
        """Беседа Discord по её идентификатору («discord:<id>»).

        Пустой результат — беседа не в Discord (или её не указали): тогда
        файл уходит по обычному правилу, в его личку.
        """
        raw = str(chat_id or "").strip()
        if not raw:
            return None
        if ":" not in raw:
            return None
        prefix, channel_id = raw.split(":", 1)
        if prefix.strip().casefold() != CHANNEL_NAME:
            return None
        channel_id = channel_id.strip()
        if not channel_id:
            return None
        return channel_id, f"{CHANNEL_NAME}:{channel_id}"

    # --- друзья: кому написать в личку -------------------------------------------

    async def list_chats(self) -> dict[str, Any]:
        """Беседы, между которыми она может переключаться.

        Личные переписки и групповые беседы из боковой полосы: серверы она
        видит через discord.servers.
        """
        if self.browser is None:
            return {"ok": False, "reason": "Discord не подключён"}
        dms = await self.browser.list_dms()
        items = [
            {
                "name": str(chat.get("name") or ""),
                "note": str(chat.get("note") or ""),
            }
            for chat in dms
            if str(chat.get("name") or "").strip()
        ]
        if not items:
            return {"ok": False, "reason": "не вижу списка бесед"}
        return {"ok": True, "chats": items}

    async def open_chat(self, chat: str = "") -> dict[str, Any]:
        """Переключиться на беседу: открыть её во вкладке и слушать её.

        Личная беседа получает свою вкладку и наблюдение — входящие из неё
        долетают до диалога. Канал сервера — своя вкладка навигации.
        """
        if self.browser is None:
            return {"ok": False, "reason": "Discord не подключён"}
        name = str(chat or "").strip()
        if not name:
            return {"ok": False, "reason": "не указана беседа"}
        picked = _pick_chat(await self.browser.list_dms(), name)
        if picked is not None:
            channel_id = str(picked.get("id") or "")
            if await self.browser.open_chat(channel_id):
                title = str(picked.get("name") or name)
                await self._remember_chat(channel_id)
                log.info("Discord: переключилась на беседу %s", title)
                return {"ok": True, "chat": title}
            return {"ok": False, "reason": "не открылась беседа"}
        target = await self._resolve_channel("", name)
        if target is not None:
            guild_id, channel_id, title = target
            if await self.browser.open_server_channel(guild_id, channel_id):
                log.info("Discord: открыла канал %s", title)
                return {"ok": True, "chat": title}
            return {"ok": False, "reason": "не открылся канал"}
        return {"ok": False, "reason": "не нашла такой беседы"}

    async def list_friends(self) -> dict[str, Any]:
        """Список друзей: кому она может написать в личку."""
        if self.browser is None:
            return {"ok": False, "reason": "Discord не подключён"}
        friends = await self.browser.list_friends()
        items = [
            {
                "name": str(friend.get("name") or ""),
                "status": str(friend.get("status") or ""),
            }
            for friend in friends
            if str(friend.get("name") or "").strip()
        ]
        if not items:
            return {"ok": False, "reason": "не вижу списка друзей"}
        return {"ok": True, "friends": items}

    async def write_dm(self, user: str = "", text: str = "") -> dict[str, Any]:
        """Написать в личку: имя — из списка бесед, а если беседы нет — из друзей."""
        if self.browser is None:
            return {"ok": False, "reason": "Discord не подключён"}
        name = str(user or "").strip()
        if not name:
            return {"ok": False, "reason": "не указано, кому писать"}
        if not str(text or "").strip():
            return {"ok": False, "reason": "нечего писать"}
        blocked = await self._limits_stop()
        if blocked:
            return {"ok": False, "reason": blocked}
        try:
            message = await self.browser.send_to_friend(name, split_message(text))
        except DiscordBrowserError as exc:
            log.error("Discord: не написала другу %s: %s", name, exc)
            return {"ok": False, "reason": str(exc)}
        log.info("Discord: написала другу %s", name)
        return {"ok": True, "friend": name, "id": str(message.get("id") or "")}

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
                if (
                    wanted_channel
                    and wanted_channel != channel_id
                    and not _matches(wanted_channel, channel_name)
                ):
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
        except Exception as exc:  # noqa: BLE001 - ограничение не прочиталось
            log.debug("Discord: не прочитала ограничение: %s", exc)
            return
        if until > time.time():
            self._restricted_until = until
            log.info(
                "Discord: ограничение ещё держится, до %s не пишем",
                time.strftime("%H:%M", time.localtime(until)),
            )

    def _restrict_until_sync(self, until: float) -> None:
        """Запомнить, до какого времени Discord не спрашиваем."""
        conn = getattr(self.dialogue, "conn", None)
        if conn is None:
            return
        try:
            with transaction(conn):
                set_kv(conn, RESTRICTED_UNTIL_KEY, str(int(until)))
        except Exception as exc:  # noqa: BLE001 - ограничение не сохранилось
            log.debug("Discord: не запомнила ограничение: %s", exc)

    async def _restrict_until(self, until: float) -> None:
        """Ограничение Discord: помним его и в памяти, и в базе."""
        self._restricted_until = until
        await run_db(self._restrict_until_sync, until)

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
        except Exception as exc:  # noqa: BLE001 - прошлая беседа не прочиталась
            log.debug("Discord: не прочитала прошлую беседу: %s", exc)
            return
        if channel_id:
            self._last_chat = (channel_id, 0.0)

    def _remember_chat_sync(self, channel_id: str) -> None:
        """Запомнить беседу: после перезапуска канал продолжит с того же места."""
        conn = getattr(self.dialogue, "conn", None)
        if conn is None:
            return
        try:
            with transaction(conn):
                set_kv(conn, LAST_CHAT_KEY, channel_id)
        except Exception as exc:  # noqa: BLE001 - беседа не сохранилась
            log.debug("Discord: не запомнила беседу: %s", exc)

    async def _remember_chat(self, channel_id: str) -> None:
        """Запомнить беседу. Запись идёт в поток БД."""
        await run_db(self._remember_chat_sync, channel_id)

__all__ = ["DiscordCompanion", "split_message", "MESSAGE_LIMIT"]
