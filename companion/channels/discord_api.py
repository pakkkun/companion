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


class DiscordApiError(RuntimeError):
    """Дискорд отказал в запросе."""


class DiscordApi:
    """REST-часть Discord: кто я, написать сообщение, открыть личный чат."""

    def __init__(self, token: str, rest_base: str = REST_BASE) -> None:
        self._token = token
        self._rest_base = rest_base
        self._client = httpx.AsyncClient(timeout=30.0, headers=self._headers())

    def _headers(self) -> dict[str, str]:
        return {"Authorization": self._token, "User-Agent": USER_AGENT}

    async def _request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> Any:
        url = f"{self._rest_base}{path}"
        try:
            response = await self._client.request(method, url, json=payload)
        except httpx.HTTPError as exc:
            raise DiscordApiError(f"сеть недоступна: {exc}") from exc
        if response.status_code >= 400:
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
        try:
            await self._post(f"/channels/{channel_id}/typing", {})
        except DiscordApiError:
            pass

    async def open_dm(self, user_id: str) -> str:
        """Открыть личный чат с пользователем и вернуть id канала."""
        data = await self._post("/users/@me/channels", {"recipient_id": user_id})
        return str(data.get("id", ""))

    async def close(self) -> None:
        await self._client.aclose()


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
        self._task: asyncio.Task[None] | None = None

    # --- запуск --------------------------------------------------------------

    async def start(self) -> None:
        self._stop.clear()
        self._task = asyncio.create_task(self._run(), name="discord-gateway")

    async def stop(self) -> None:
        self._stop.set()
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001 - задача могла умереть сама
                pass
            self._task = None

    async def _run(self) -> None:
        while not self._stop.is_set():
            try:
                await self._session()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - шлюз обязан подниматься снова
                log.warning("Discord: шлюз оборвался (%s): %s", type(exc).__name__, exc)
            if self._stop.is_set():
                break
            await asyncio.sleep(5)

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


__all__ = [
    "DEFAULT_INTENTS",
    "DiscordApi",
    "DiscordApiError",
    "DiscordGateway",
    "GATEWAY_URL",
    "REST_BASE",
]
