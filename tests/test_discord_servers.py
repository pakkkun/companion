"""Серверы Discord: читать и писать там, но в чат нести только личку.

Тут две разные вещи, и путать их нельзя. Сервер она читает и пишет сама — это
её собственная жизнь. А в переписку (диалог) попадает только личная переписка
с ним: иначе весь серверный чат превращается в один длинный диалог, в котором
она отвечает на чужой шум.
"""

from __future__ import annotations

import pytest

from companion.channels.discord import DiscordCompanion, _matches
from companion.config import load_config
from companion.tools.registry import Registry

CFG = load_config()


class FakeDialogue:
    """Диалог-заглушка: видно, дошло ли сообщение до неё."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, str]] = []

    async def handle(
        self,
        channel: str,
        chat_id: str,
        text: str,
        *,
        mention: str = "",
        author_id: str = "",
        picture: dict | None = None,
        may_silence: bool = False,
        owner: bool = True,
    ):  # noqa: ANN201
        from companion.core.bus import DialogueStream

        self.calls.append((channel, chat_id, text))
        stream = DialogueStream()
        await stream.emit("done", text="Я здесь")
        return stream


class FakeGuildBrowser:
    """Окно с серверами: видно, куда она смотрела и что туда написала."""

    def __init__(self) -> None:
        self.logged_in = True
        self.guilds = [{"id": "111", "name": "Дом"}]
        self.channels = {"111": [{"id": "222", "name": "общий"}]}
        self.opened: list[tuple[str, str]] = []
        self.written: list[tuple[str, str, list[str]]] = []
        self.messages = [{"author": "он", "text": "привет"}]
        self.sent: list[tuple[str, list[str]]] = []

    # --- обычное окно ---

    async def start(self) -> bool:
        return True

    async def close(self) -> None:
        return None

    async def token(self) -> str:
        return ""

    async def check_login(self) -> bool:
        return True

    async def ensure_ready(self) -> bool:
        """Готово ли окно к отправке: проверяется на живо, как в настоящем."""
        return True

    async def wait_for_login(self, wait_seconds: float = 300.0) -> bool:
        return True

    async def watch_messages(self, handler) -> None:
        self.handler = handler

    async def install_watch(self) -> None:
        return None

    async def arm_watch(self, settle_ms: int = 1200) -> None:
        return None

    async def open_chat(self, channel_id: str) -> bool:
        return True

    def set_last_seen(self, lookup) -> None:
        self.last_seen = lookup

    @property
    def main_chat(self) -> str:
        return ""

    async def open_main_chat(self, user_id: str) -> str:
        return ""

    async def show_typing(self, channel_id: str) -> bool:
        return True

    async def send(self, channel_id: str, chunks: list[str], dedupe: bool = False) -> dict:
        self.sent.append((channel_id, list(chunks)))
        return {"id": "1", "chunks": list(chunks)}

    def status(self) -> dict:
        return {"running": True, "logged_in": True}

    # --- серверы ---

    async def list_guilds(self) -> list[dict]:
        return list(self.guilds)

    async def list_channels(self, guild_id: str) -> list[dict]:
        return list(self.channels.get(guild_id, []))

    async def open_server_channel(self, guild_id: str, channel_id: str) -> bool:
        self.opened.append((guild_id, channel_id))
        return True

    async def read_messages(self, limit: int = 20) -> list[dict]:
        return list(self.messages)

    async def send_to(
        self, guild_id: str, channel_id: str, chunks: list[str], dedupe: bool = False
    ) -> dict:
        self.written.append((guild_id, channel_id, list(chunks)))
        return {"id": "999"}


def make_bot(browser: FakeGuildBrowser | None = None) -> DiscordCompanion:
    bot = DiscordCompanion(
        CFG,
        FakeDialogue(),
        token="",
        browser=browser if browser is not None else FakeGuildBrowser(),
        allowed_user_names=("notzer0puck",),
        self_name="Zera",
    )
    # Ожидание тишины в тестах не ждём: сборку сообщений проверяют отдельно.
    bot.bundle_wait_seconds = 0.0
    return bot


def browser_message(guild: str = "", channel_id: str = "42") -> dict:
    """Сообщение, прочитанное из окна."""
    return {
        "id": "1561790000000000001",
        "channel_id": channel_id,
        "author": "notzer0puck",
        "content": "привет",
        "ts": "2026-10-19T20:00:00.000Z",
        "guild": guild,
    }


# --- в чат идёт только личка ----------------------------------------------------


@pytest.mark.asyncio()
async def test_server_message_does_not_reach_the_dialogue():
    """Сообщение из серверного канала — не повод для разговора с ним."""
    browser = FakeGuildBrowser()
    bot = make_bot(browser)
    await bot._handle_browser_message(browser_message(guild="111"))
    assert bot.dialogue.calls == []
    assert browser.sent == []


@pytest.mark.asyncio()
async def test_private_message_is_answered():
    """Личка — как прежде: доходит до диалога и получает ответ."""
    browser = FakeGuildBrowser()
    bot = make_bot(browser)
    await bot._handle_browser_message(browser_message())
    assert bot.dialogue.calls == [("discord", "discord:42", "привет")]
    assert browser.sent == [("42", ["Я здесь"])]


@pytest.mark.asyncio()
async def test_gateway_server_message_is_ignored():
    """Через шлюз то же самое: серверный канал не превращается в диалог."""
    browser = FakeGuildBrowser()
    bot = make_bot(browser)
    await bot._handle_message(
        {
            "id": "999",
            "channel_id": "222",
            "guild_id": "111",
            "content": "привет",
            "author": {"id": "1495427472257454110", "bot": False, "username": "он"},
        }
    )
    assert bot.dialogue.calls == []
    assert browser.sent == []


@pytest.mark.asyncio()
async def test_gateway_message_from_another_private_chat_is_heard():
    """Групповая личка — тоже личка: её нельзя отбрасывать.

    Раньше шлюз отбрасывал всё, кроме последней беседы, и группа молчала.
    """
    browser = FakeGuildBrowser()
    bot = make_bot(browser)
    bot._last_chat = ("42", 0.0)
    await bot._handle_message(
        {
            "id": "999",
            "channel_id": "222",
            "content": "привет",
            "author": {"id": "1495427472257454110", "bot": False, "username": "он"},
        }
    )
    assert bot.dialogue.calls == [("discord", "discord:222", "привет")]


# --- серверы: список, чтение, запись ---------------------------------------------


@pytest.mark.asyncio()
async def test_list_servers_shows_guilds_and_channels():
    bot = make_bot()
    result = await bot.list_servers()
    assert result["ok"] is True
    server = result["servers"][0]
    assert server["server"] == "Дом"
    assert server["channels"][0]["channel"] == "общий"


@pytest.mark.asyncio()
async def test_read_server_channel_opens_it_and_returns_messages():
    """Чтение сервера: сначала открыть канал, потом взять из него сообщения."""
    browser = FakeGuildBrowser()
    bot = make_bot(browser)
    result = await bot.read_server_channel(server="Дом", channel="общий")
    assert browser.opened == [("111", "222")]
    assert result["items"] == ["он: привет"]


@pytest.mark.asyncio()
async def test_write_server_channel_sends_text():
    """Запись в сервер: текст уходит посимвольно, как от человека."""
    browser = FakeGuildBrowser()
    bot = make_bot(browser)
    result = await bot.write_server_channel(server="Дом", channel="общий", text="привет")
    assert result["ok"] is True
    assert browser.written == [("111", "222", ["привет"])]


@pytest.mark.asyncio()
async def test_unknown_channel_is_reported():
    """Канала нет — она говорит об этом, а не пишет куда попало."""
    browser = FakeGuildBrowser()
    bot = make_bot(browser)
    result = await bot.write_server_channel(server="Дом", channel="нет-такого", text="привет")
    assert result["ok"] is False
    assert browser.written == []


@pytest.mark.asyncio()
async def test_empty_text_is_not_sent():
    bot = make_bot()
    result = await bot.write_server_channel(server="Дом", channel="общий", text="   ")
    assert result["ok"] is False


def test_channel_is_found_by_a_word():
    """Она говорит по-человечески («общий»), а не по идентификаторам."""
    assert _matches("общий", "общий") is True
    assert _matches("про обновления", "обновления") is True
    assert _matches("", "общий") is True
    assert _matches("другое", "общий") is False


# --- инструменты -----------------------------------------------------------------


def _registry() -> Registry:
    from companion.tools.builtin import _register_discord

    registry = Registry()
    _register_discord(registry)
    return registry


def test_server_tools_are_registered():
    registry = _registry()
    assert registry.get("discord.servers") is not None
    assert registry.get("discord.read_channel") is not None
    assert registry.get("discord.write_channel") is not None


async def test_server_tools_call_the_bot():
    """Инструменты работают через окно: бот лежит в контексте вызова."""
    registry = _registry()
    bot = make_bot()
    ctx = {"discord": bot}
    result = await registry.get("discord.servers").handler(ctx=ctx)
    assert result["ok"] is True
    result = await registry.get("discord.read_channel").handler(
        server="Дом", channel="общий", ctx=ctx
    )
    assert result["items"] == ["он: привет"]
    result = await registry.get("discord.write_channel").handler(
        server="Дом", channel="общий", text="привет", ctx=ctx
    )
    assert result["ok"] is True


async def test_server_tools_without_discord_say_so():
    """Без Discord инструмент не выдумывает серверы, а говорит, что их нет."""
    registry = _registry()
    result = await registry.get("discord.servers").handler(ctx={})
    assert result["ok"] is False
    assert result["reason"]


def test_writing_to_server_is_not_autonomous():
    """Писать в сервер она может только по просьбе: самовольная запись — это спам."""
    from companion.autonomy.activities import SELF_ACTIVITY

    policy = CFG.tool_policy.get("autonomy") or {}
    assert "discord.write_channel" not in SELF_ACTIVITY
    assert "discord.write_channel" in (policy.get("forbidden_self_activity") or [])
