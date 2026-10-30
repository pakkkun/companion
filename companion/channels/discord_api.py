"""Протокол Discord для обычного аккаунта.

Бот и живой аккаунт — разные вещи: боту нужен токен приложения и приглашение
на сервер, а аккаунт просто пишет от себя. Здесь минимальный клиент, который
умеет ровно то, что нужно компаньону: держать шлюз, читать входящие сообщения,
отвечать в тот же канал и выглядеть «в сети».

Токен аккаунта — это полный доступ к нему, поэтому он живёт только в переменной
окружения и никогда не попадает в код, логи или git.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import Awaitable, Callable
from typing import Any

import httpx
from websockets.asyncio.client import connect

log = logging.getLogger(__name__)

REST_BASE = "https://discord.com/api/v10"
GATEWAY_URL = "wss://gateway.discord.gg/?v=10&encoding=json"
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)

# Намерения шлюза: сообщения в каналах и личных чатах, реакции, набор текста
# и содержимое сообщений — без последнего она не прочитает, что ей написали.
INTENT_GUILDS = 1 << 0
INTENT_GUILD_MESSAGES = 1 << 9
INTENT_GUILD_MESSAGE_REACTIONS = 1 << 10
INTENT_GUILD_MESSAGE_TYPING = 1 << 11
INTENT_DIRECT_MESSAGES = 1 << 12
INTENT_DIRECT_MESSAGE_REACTIONS = 1 << 14
INTENT_DIRECT_MESSAGE_TYPING = 1 << 13
INTENT_MESSAGE_CONTENT = 1 << 15

DEFAULT_INTENTS = (
    INTENT_GUILDS
    | INTENT_GUILD_MESSAGES
    | INTENT_GUILD_MESSAGE_REACTIONS
    | INTENT_GUILD_MESSAGE_TYPING
    | INTENT_DIRECT_MESSAGES
    | INTENT_DIRECT_MESSAGE_REACTIONS
    | INTENT_DIRECT_MESSAGE_TYPING
    | INTENT_MESSAGE_CONTENT
)

EventHandler = Callable[[str, dict[str, Any]], Awaitable[None]]

# Каналы сервера, где пишут: текстовый, анонсы и ветки. Голос и форумы — мимо.
GUILD_CHANNEL_TYPES = frozenset({0, 5, 10, 11})

# Отпечаток веб-клиента. Discord проверяет, что запрос похож на настоящий
# браузерный, и без этого требует капчу (captcha-required) на отправке.
_BROWSER_PROPS = {
    "os": "Windows",
    "browser": "Chrome",
    "device": "",
    "system_locale": "ru-RU",
    "has_client_mods": False,
    "browser_user_agent": USER_AGENT,
    "browser_version": "124.0.0.0",
    "os_version": "10",
    "referrer": "",
    "referring_domain": "",
    "referrer_current": "",
    "referring_domain_current": "",
    "release_channel": "stable",
    "client_build_number": 322_000,
    "client_event_source": None,
}


def _super_properties() -> str:
    import base64

    raw = json.dumps(_BROWSER_PROPS, separators=(",", ":")).encode("utf-8")
    return base64.b64encode(raw).decode("ascii")


class DiscordApiError(RuntimeError):
    """Дискорд отказал в запросе."""


class DiscordCaptchaRequired(DiscordApiError):
    """Discord потребовал капчу: обычный запрос с аккаунта он не принимает."""

    def __init__(self, details: dict[str, Any]) -> None:
        super().__init__("Discord требует капчу для отправки сообщения")
        self.details = details


class DiscordPrivateMessagesRestricted(DiscordApiError):
    """Discord закрыл аккаунту отправку личных сообщений (анти-спам)."""

    def __init__(self) -> None:
        super().__init__(
            "Discord ограничил отправку личных сообщений для этого аккаунта: "
            "нужно подтвердить аккаунт в браузере или писать в серверном канале"
        )


class DiscordApi:
    """REST-часть Discord: кто я, написать сообщение, открыть личный чат."""

    def __init__(self, token: str, rest_base: str = REST_BASE) -> None:
        self._token = token
        self._rest_base = rest_base
        self._client = httpx.AsyncClient(timeout=30.0, headers=self._headers())

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": self._token,
            "User-Agent": USER_AGENT,
            "Origin": "https://discord.com",
            "Referer": "https://discord.com/channels/@me",
            "X-Super-Properties": _super_properties(),
            "X-Debug-Options": "bugReporterEnabled",
            "X-Discord-Locale": "ru",
            "X-Discord-Timezone": "Europe/Moscow",
            "Sec-Fetch-Site": "same-origin",
            "Sec-Fetch-Mode": "cors",
            "Sec-Fetch-Dest": "empty",
            "Accept-Language": "ru-RU,ru;q=0.9,en-US;q=0.8,en;q=0.7",
        }

    async def _request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> Any:
        url = f"{self._rest_base}{path}"
        try:
            response = await self._client.request(method, url, json=payload)
        except httpx.HTTPError as exc:
            raise DiscordApiError(f"сеть недоступна: {exc}") from exc
        if response.status_code == 401:
            raise DiscordApiError(
                "токен отозван или неверен (401) — нужен новый DISCORD_USER_TOKEN"
            )
        if response.status_code >= 400:
            details = _captcha_details(response)
            if details is not None:
                raise DiscordCaptchaRequired(details)
            if _is_private_messages_restricted(response):
                raise DiscordPrivateMessagesRestricted()
            # Текст ответа может содержать токен? Нет — но текст в лог не пишем целиком.
            raise DiscordApiError(f"Discord отвечает {response.status_code}")
        if response.status_code == 204 or not response.content:
            return {}
        return response.json()

    async def _get(self, path: str) -> Any:
        return await self._request("GET", path)

    async def _post(self, path: str, payload: dict[str, Any]) -> Any:
        return await self._request("POST", path, payload)

    async def me(self) -> dict[str, Any]:
        """Кто она: id, имя, логин."""
        data = await self._get("/users/@me")
        return {
            "id": str(data.get("id", "")),
            "username": str(data.get("username", "")),
            "global_name": str(data.get("global_name") or ""),
        }

    async def send_message(self, channel_id: str, content: str) -> dict[str, Any]:
        return await self._post(f"/channels/{channel_id}/messages", {"content": content})

    async def start_typing(self, channel_id: str) -> None:
        """Индикатор «печатает…»: Discord держит его 10 секунд."""
        with contextlib.suppress(DiscordApiError):
            await self._post(f"/channels/{channel_id}/typing", {})

    async def open_dm(self, user_id: str) -> str:
        """Открыть личный чат с пользователем и вернуть id канала."""
        data = await self._post("/users/@me/channels", {"recipient_id": user_id})
        return str(data.get("id", ""))

    async def dm_channels(self) -> list[dict[str, Any]]:
        """Личные беседы: id и номер последнего сообщения в каждой.

        Одним запросом видно, где вообще есть новое: остальное можно и не
        спрашивать. Сюда попадают и лички, и групповые переписки — обе она
        читает как «личку».
        """
        data = await self._get("/users/@me/channels")
        if not isinstance(data, list):
            return []
        out: list[dict[str, Any]] = []
        for item in data:
            if not isinstance(item, dict):
                continue
            channel_id = str(item.get("id") or "")
            if not channel_id:
                continue
            out.append(
                {
                    "id": channel_id,
                    "last_message_id": str(item.get("last_message_id") or ""),
                }
            )
        return out

    async def recent_messages(self, channel_id: str, limit: int = 20) -> list[dict[str, Any]]:
        """Последние сообщения беседы: Discord отдаёт новые сначала."""
        data = await self._get(f"/channels/{channel_id}/messages?limit={max(1, int(limit))}")
        if not isinstance(data, list):
            return []
        return [item for item in data if isinstance(item, dict)]

    async def guilds(self) -> list[dict[str, Any]]:
        """Серверы, где она состоит."""
        data = await self._get("/users/@me/guilds")
        if not isinstance(data, list):
            return []
        out: list[dict[str, Any]] = []
        for item in data:
            if not isinstance(item, dict):
                continue
            guild_id = str(item.get("id") or "")
            if guild_id:
                out.append({"id": guild_id, "name": str(item.get("name") or "")})
        return out

    async def guild_channels(self, guild_id: str) -> list[dict[str, Any]]:
        """Каналы сервера, где можно говорить: id, имя и номер последнего сообщения.

        Голосовые и форумы пропускаем: там не пишут, и упоминаний не бывает.
        """
        data = await self._get(f"/guilds/{guild_id}/channels")
        if not isinstance(data, list):
            return []
        out: list[dict[str, Any]] = []
        for item in data:
            if not isinstance(item, dict):
                continue
            channel_id = str(item.get("id") or "")
            if not channel_id:
                continue
            try:
                channel_type = int(item.get("type"))
            except (TypeError, ValueError):
                channel_type = -1
            if channel_type not in GUILD_CHANNEL_TYPES:
                continue
            out.append(
                {
                    "id": channel_id,
                    "guild_id": guild_id,
                    "name": str(item.get("name") or ""),
                    "last_message_id": str(item.get("last_message_id") or ""),
                }
            )
        return out

    async def close(self) -> None:
        await self._client.aclose()

    def use_token(self, token: str) -> None:
        """Сменить токен на ходу: веб-клиент выдаёт новый при каждом входе."""
        if not token:
            return
        self._token = token
        self._client.headers["Authorization"] = token


class DiscordGateway:
    """Шлюз Discord: держит соединение и отдаёт события обработчику."""

    def __init__(
        self,
        token: str,
        on_event: EventHandler,
        intents: int = DEFAULT_INTENTS,
        gateway_url: str = GATEWAY_URL,
    ) -> None:
        self._token = token
        self._on_event = on_event
        self._intents = intents
        self._gateway_url = gateway_url
        self._seq: int | None = None
        self._session_id: str | None = None
        self._resume_url: str | None = None
        self._stop = asyncio.Event()
        self._wake = asyncio.Event()
        self._task: asyncio.Task[None] | None = None

    # --- запуск --------------------------------------------------------------

    def use_token(self, token: str) -> None:
        """Сменить токен на ходу: вход в веб-клиенте отзывает старый."""
        if token:
            self._token = token
            # Новый токен — надо переподключиться сразу, а не ждать конца паузы.
            self._wake.set()

    async def start(self) -> None:
        self._stop.clear()
        self._task = asyncio.create_task(self._run(), name="discord-gateway")

    async def stop(self) -> None:
        self._stop.set()
        if self._task is not None:
            self._task.cancel()
            # Задача могла умереть сама: при остановке это не повод падать.
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._task
            self._task = None

    async def _run(self) -> None:
        fails = 0
        while not self._stop.is_set():
            try:
                await self._session()
                fails = 0
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - шлюз обязан подниматься снова
                fails += 1
                if _is_auth_error(exc):
                    # Токен отозван (например, вошёл веб-клиент и Discord выдал новый).
                    # Торопиться бессмысленно: ждём новый токен и не сыпем в лог.
                    log.error(
                        "Discord: токен отозван или неверен (%s) — нужен новый %s",
                        type(exc).__name__,
                        "DISCORD_USER_TOKEN",
                    )
                    await self._sleep(300)
                    continue
                log.warning("Discord: шлюз оборвался (%s): %s", type(exc).__name__, exc)
            if self._stop.is_set():
                break
            await self._sleep(min(5 * fails, 60) if fails else 5)

    async def _sleep(self, seconds: float) -> None:
        """Пауза, которую прерывает либо остановка канала, либо новый токен."""
        stop_task = asyncio.create_task(self._stop.wait())
        wake_task = asyncio.create_task(self._wake.wait())
        try:
            await asyncio.wait(
                {stop_task, wake_task},
                timeout=seconds,
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            for task in (stop_task, wake_task):
                task.cancel()
            self._wake.clear()

    # --- соединение ----------------------------------------------------------

    def _connect_url(self) -> str:
        base = self._resume_url or self._gateway_url
        if "?" in base:
            return base
        return f"{base}?v=10&encoding=json"

    async def _session(self) -> None:
        async with connect(self._connect_url(), max_size=None, ping_interval=None) as ws:
            if self._session_id and self._seq is not None:
                await ws.send(
                    json.dumps(
                        {
                            "op": 6,
                            "d": {
                                "token": self._token,
                                "session_id": self._session_id,
                                "seq": self._seq,
                            },
                        }
                    )
                )
            else:
                await ws.send(json.dumps({"op": 2, "d": self._identify()}))
            await self._read_loop(ws)

    def _identify(self) -> dict[str, Any]:
        return {
            "token": self._token,
            "properties": {
                "os": "Windows",
                "browser": "Chrome",
                "device": "",
                "system_locale": "ru-RU",
                "browser_user_agent": USER_AGENT,
                "browser_version": "124.0.0.0",
                "os_version": "10",
            },
            "compress": False,
            "large_threshold": 250,
            "intents": self._intents,
            "capabilities": 509,
            "presence": {"status": "online", "activities": [], "since": 0, "afk": False},
        }

    async def _read_loop(self, ws: Any) -> None:
        async for raw in ws:
            try:
                payload = json.loads(raw)
            except (TypeError, ValueError):
                continue
            seq = payload.get("s")
            if isinstance(seq, int):
                self._seq = seq
            op = payload.get("op")
            if op == 0:
                await self._dispatch(payload)
            elif op == 1:
                # Heartbeat: ответить тем же номером последнего события.
                await ws.send(json.dumps({"op": 1, "d": self._seq}))
            elif op == 7:
                # Discord просит переподключиться — без возобновления сессии.
                self._session_id = None
                self._resume_url = None
                return
            elif op == 9:
                # Недействительная сессия: начинаем заново.
                self._session_id = None
                self._resume_url = None
                return

    async def _dispatch(self, payload: dict[str, Any]) -> None:
        event = str(payload.get("t") or "")
        data = payload.get("d")
        if not isinstance(data, dict):
            return
        if event == "READY":
            self._session_id = str(data.get("session_id") or "") or None
            resume = data.get("resume_gateway_url")
            if resume:
                self._resume_url = str(resume)
            user = data.get("user") or {}
            log.info(
                "Discord: шлюз готов (%s#%s)",
                user.get("username", "?"),
                user.get("discriminator", "0"),
            )
        try:
            await self._on_event(event, data)
        except Exception as exc:  # noqa: BLE001 - одно событие не должно рвать шлюз
            log.error("Discord: событие %s не обработалось (%s): %s", event, type(exc).__name__, exc)


def _captcha_details(response: httpx.Response) -> dict[str, Any] | None:
    """Если Discord требует капчу — достаём её параметры (иначе это просто ошибка)."""
    try:
        data = response.json()
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    key = data.get("captcha_key")
    if isinstance(key, list) and "captcha-required" in key:
        return data
    return None


def _is_private_messages_restricted(response: httpx.Response) -> bool:
    """Код 340002: аккаунту закрыли отправку личных сообщений."""
    if response.status_code != 403:
        return False
    try:
        data = response.json()
    except ValueError:
        return False
    return isinstance(data, dict) and data.get("code") == 340002


def _is_auth_error(exc: BaseException) -> bool:
    """Похоже ли, что Discord не признал токен.

    4003 — «Not authenticated», 4004 — «Authentication failed». Обычно это значит,
    что токен отозван: например, вход в веб-клиент выдал новый.
    """
    code = getattr(exc, "code", None)
    if code in {4003, 4004}:
        return True
    reason = str(getattr(exc, "reason", "") or exc).lower()
    return "not authenticated" in reason or "authentication failed" in reason


__all__ = [
    "DEFAULT_INTENTS",
    "GUILD_CHANNEL_TYPES",
    "DiscordApi",
    "DiscordApiError",
    "DiscordCaptchaRequired",
    "DiscordGateway",
    "DiscordPrivateMessagesRestricted",
    "GATEWAY_URL",
    "REST_BASE",
]
