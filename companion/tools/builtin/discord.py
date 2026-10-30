"""Инструменты Discord: серверы, каналы, друзья, файлы."""

from __future__ import annotations

import logging
from typing import Any

from ..registry import ATTACH, READ, WRITE, Registry

log = logging.getLogger(__name__)


def _discord_bot(ctx: Any) -> Any:
    """Подключённый Discord-бот из контекста (None — не подключён)."""
    return (ctx or {}).get("discord")


def _register_discord(registry: Registry) -> None:
    """Серверы Discord: где она есть, что там написано и как она туда пишет.

    В чат (диалог) пересылается только личка. Серверные каналы она читает и
    пишет сама — но в разговор они не превращаются.
    """
    _register_discord_servers(registry)
    _register_discord_chats(registry)
    _register_discord_files(registry)


def _register_discord_servers(registry: Registry) -> None:
    """Серверы и каналы Discord."""

    @registry.tool(
        "discord.servers",
        "Список серверов Discord, где она состоит, и их каналов",
        {"type": "object", "properties": {}},
        policy=READ,
        tags=["autonomy"],
    )
    async def discord_servers(ctx: Any = None, **_: Any) -> dict[str, Any]:
        bot = _discord_bot(ctx)
        if bot is None:
            return {"ok": False, "reason": "Discord не подключён"}
        return await bot.list_servers()

    @registry.tool(
        "discord.read_channel",
        "Открыть канал сервера Discord и прочитать последние сообщения",
        {
            "type": "object",
            "properties": {
                "server": {"type": "string", "description": "название сервера, если известно"},
                "channel": {"type": "string", "description": "название канала"},
                "limit": {"type": "integer", "description": "сколько сообщений, по умолчанию 15"},
            },
        },
        policy=READ,
        tags=["autonomy"],
    )
    async def discord_read_channel(
        server: str = "", channel: str = "", limit: int = 15, ctx: Any = None, **_: Any
    ) -> dict[str, Any]:
        bot = _discord_bot(ctx)
        if bot is None:
            return {"ok": False, "reason": "Discord не подключён"}
        return await bot.read_server_channel(server=server, channel=channel, limit=limit)

    @registry.tool(
        "discord.write_channel",
        "Написать сообщение в канал сервера Discord",
        {
            "type": "object",
            "properties": {
                "server": {"type": "string", "description": "название сервера"},
                "channel": {"type": "string", "description": "название канала"},
                "text": {"type": "string", "description": "что написать"},
            },
            "required": ["text"],
        },
        policy=WRITE,
    )
    async def discord_write_channel(
        server: str = "", channel: str = "", text: str = "", ctx: Any = None, **_: Any
    ) -> dict[str, Any]:
        bot = _discord_bot(ctx)
        if bot is None:
            return {"ok": False, "reason": "Discord не подключён"}
        return await bot.write_server_channel(server=server, channel=channel, text=text)

    @registry.tool(
        "discord.read_above",
        "Поднять переписку в Discord выше и прочитать, что там было до тега",
        {
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "description": "сколько сообщений, по умолчанию 10"},
            },
        },
        policy=READ,
        tags=["autonomy"],
    )
    async def discord_read_above(limit: int = 10, ctx: Any = None, **_: Any) -> dict[str, Any]:
        bot = _discord_bot(ctx)
        if bot is None:
            return {"ok": False, "reason": "Discord не подключён"}
        return await bot.read_above(limit=limit)


def _register_discord_chats(registry: Registry) -> None:
    """Беседы Discord: друзья, список бесед и личные сообщения."""

    @registry.tool(
        "discord.friends",
        "Список друзей Discord: кому она может написать в личку",
        {"type": "object", "properties": {}},
        policy=READ,
        tags=["autonomy"],
    )
    async def discord_friends(ctx: Any = None, **_: Any) -> dict[str, Any]:
        bot = _discord_bot(ctx)
        if bot is None:
            return {"ok": False, "reason": "Discord не подключён"}
        return await bot.list_friends()

    @registry.tool(
        "discord.chats",
        "Список бесед Discord: личные переписки и групповые беседы, между которыми она может переключаться",
        {"type": "object", "properties": {}},
        policy=READ,
        tags=["autonomy"],
    )
    async def discord_chats(ctx: Any = None, **_: Any) -> dict[str, Any]:
        bot = _discord_bot(ctx)
        if bot is None:
            return {"ok": False, "reason": "Discord не подключён"}
        return await bot.list_chats()

    @registry.tool(
        "discord.open_chat",
        "Переключиться на беседу Discord: открыть её во вкладке и слушать её",
        {
            "type": "object",
            "properties": {
                "chat": {"type": "string", "description": "имя беседы из списка бесед"},
            },
            "required": ["chat"],
        },
        policy=READ,
        tags=["autonomy"],
    )
    async def discord_open_chat(chat: str = "", ctx: Any = None, **_: Any) -> dict[str, Any]:
        bot = _discord_bot(ctx)
        if bot is None:
            return {"ok": False, "reason": "Discord не подключён"}
        return await bot.open_chat(chat=chat)

    @registry.tool(
        "discord.write_dm",
        "Написать в личку Discord: имя — из списка бесед, а если беседы нет — из списка друзей",
        {
            "type": "object",
            "properties": {
                "friend": {
                    "type": "string",
                    "description": "имя беседы или друга",
                },
                "text": {"type": "string", "description": "что написать"},
            },
            "required": ["friend", "text"],
        },
        policy=WRITE,
    )
    async def discord_write_dm(
        friend: str = "", text: str = "", ctx: Any = None, **_: Any
    ) -> dict[str, Any]:
        bot = _discord_bot(ctx)
        if bot is None:
            return {"ok": False, "reason": "Discord не подключён"}
        return await bot.write_dm(user=friend, text=text)


def _register_discord_files(registry: Registry) -> None:
    """Отправка файлов в Discord."""

    @registry.tool(
        "discord.send_file",
        "Отправить файл в Discord: свой снимок, обрезок, скачанное или то, "
        "что он назвал. Подпись — коротко, своими словами.",
        {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": (
                        "путь к файлу, например data/screenshots/shot-20261021-012759.png"
                    ),
                },
                "caption": {
                    "type": "string",
                    "description": "подпись к файлу (необязательно)",
                },
                "friend": {
                    "type": "string",
                    "description": "имя беседы или друга; пусто — его личка",
                },
                "server": {
                    "type": "string",
                    "description": "сервер Discord (если файл идёт в канал сервера)",
                },
                "channel": {
                    "type": "string",
                    "description": "канал сервера",
                },
            },
            "required": ["path"],
        },
        policy=WRITE,
        file_scope=ATTACH,
    )
    async def discord_send_file(
        path: str = "",
        caption: str = "",
        friend: str = "",
        server: str = "",
        channel: str = "",
        conn: Any = None,
        ctx: Any = None,
        **_: Any,
    ) -> dict[str, Any]:
        from ...config import load_config
        from ..files import attach_roots, mentioned_files, resolve_sendable

        bot = _discord_bot(ctx)
        if bot is None:
            return {"ok": False, "reason": "Discord не подключён"}
        config = load_config()
        max_bytes = int(config.channel("discord").max_file_mb) * 1024 * 1024
        # Отправлять можно свои файлы и те, что он назвал своими словами.
        allowed = mentioned_files(conn, config.root)
        roots = attach_roots(config.root, config.tool_policy)
        target, reason = resolve_sendable(
            path,
            root=config.root,
            max_bytes=max_bytes,
            roots=roots,
            allowed=allowed,
        )
        if target is None:
            return {"ok": False, "reason": reason}
        result = await bot.send_file(
            path=str(target),
            caption=caption,
            chat=friend,
            server=server,
            channel=channel,
        )
        if result.get("ok"):
            log.info("Discord: отправила файл %s (%s)", target.name, result.get("source"))
        return result
