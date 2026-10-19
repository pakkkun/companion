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
import time
from typing import Any

from ..config import AppConfig
from ..dialogue import Dialogue
from .discord_api import (
    DiscordApi,
    DiscordApiError,
    DiscordCaptchaRequired,
    DiscordGateway,
    DiscordPrivateMessagesRestricted,
)

log = logging.getLogger(__name__)

MESSAGE_LIMIT = 2000  # жёсткий лимит Discord на длину одного сообщения
CHANNEL_NAME = "discord"
# Сколько «помнит» канал последнего разговора: пока это свежо, она пишет первой туда.
RECENT_CHAT_SECONDS = 3 * 3600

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
    ) -> None:
        self.config = config
        self.dialogue = dialogue
        self.token = token
        self.tools = tools
        self.lifecycle = lifecycle
        self.allowed_user_ids = {str(uid).strip() for uid in allowed_user_ids if str(uid).strip()}
        self.api = api or DiscordApi(token)
        self.connection = connection or DiscordGateway(token, self._handle_event)
        self._user_id = ""
        self._approvals: dict[str, int] = {}  # id сообщения -> id запроса подтверждения
        self._last_chat: tuple[str, float] | None = None

    # --- запуск и остановка --------------------------------------------------

    async def start(self) -> None:
        """Входит под своим аккаунтом и поднимает шлюз."""
        if not self.token:
            log.info("Discord: токен не задан — канал не запущен")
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

    async def stop(self) -> None:
        await self.connection.stop()
        await self.api.close()
        log.info("Discord: канал остановлен")

    # --- события шлюза --------------------------------------------------------

    async def _handle_event(self, event: str, data: dict[str, Any]) -> None:
        if event == "MESSAGE_CREATE":
            await self._handle_message(data)
        elif event == "MESSAGE_REACTION_ADD":
            await self._handle_reaction(data)

    async def _handle_message(self, data: dict[str, Any]) -> None:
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
        self._last_chat = (channel_id, time.time())

        stop_word = (getattr(self.config.tools, "stop_word", "") or "").strip().lower()
        if stop_word and text.lower() == stop_word:
            await self._send(channel_id, "Остановилась.")
            return

        typing = asyncio.create_task(self._typing_loop(channel_id))
        try:
            await self.api.start_typing(channel_id)
            reply, approval = await self._dialogue_reply(self.chat_id(channel_id), text)
        finally:
            typing.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await typing
        if approval is not None:
            await self._ask_approval(channel_id, approval)
        if reply:
            await self._send(channel_id, reply)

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
        await self._send(
            str(data.get("channel_id") or ""),
            "Принято." if approved else "Отменено, не делаю.",
        )

    # --- диалог ---------------------------------------------------------------

    def chat_id(self, channel_id: int | str) -> str:
        """Идентификатор беседы: канал Discord — это отдельная беседа."""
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
            await self.api.start_typing(channel_id)

    async def _send(self, channel_id: str, text: str) -> None:
        for chunk in split_message(text):
            try:
                await self.api.send_message(channel_id, chunk)
            except DiscordCaptchaRequired:
                # Discord не пускает запросы без браузерного отпечатка: честно говорим,
                # что сообщение не дошло, и не делаем вид, что ответ состоялся.
                log.error(
                    "Discord: отправка отклонена — требуется капча (сообщение не доставлено)"
                )
                return
            except DiscordPrivateMessagesRestricted as exc:
                log.error("Discord: %s", exc)
                return
            except DiscordApiError as exc:
                log.error("Discord: не отправила сообщение: %s", exc)
                return

    async def _ask_approval(self, channel_id: str, approval: dict[str, Any]) -> None:
        tool = str(approval.get("tool") or "")
        phrase = tool_phrase(tool)
        args = approval.get("args") or {}
        details = ""
        if isinstance(args, dict) and args:
            path = args.get("path") or args.get("url") or args.get("command")
            if path:
                details = f"\n{str(path)[:200]}"
        try:
            message = await self.api.send_message(
                channel_id,
                f"Нужно твоё подтверждение: {phrase}{details}\n✅ — разрешаю, ❌ — не надо.",
            )
        except DiscordCaptchaRequired:
            log.error("Discord: запрос подтверждения не отправлен — требуется капча")
            return
        except DiscordApiError as exc:
            log.error("Discord: не отправила запрос подтверждения: %s", exc)
            return
        approval_id = approval.get("approval_id")
        if approval_id is None or not isinstance(message, dict):
            return
        self._approvals[str(message.get("id"))] = int(approval_id)


__all__ = ["DiscordCompanion", "split_message", "tool_phrase", "MESSAGE_LIMIT"]
