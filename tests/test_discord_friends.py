"""Друзья в Discord: кого она знает и кому может написать в личку.

Панель «Друзья» — это окно в настоящем веб-клиенте, а не список из
конфига: друзья живут в аккаунте. Поэтому проверяем не разметку Discord, а
то, что она делает с тем, что прочитала: называет друзей по именам, пишет
им в личку и не начинает писать никому сама.
"""

from __future__ import annotations

import pytest

from companion.channels.discord import DiscordCompanion
from companion.config import load_config
from companion.tools.registry import Registry

CFG = load_config()


class FakeDialogue:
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
    ):  # noqa: ANN201
        from companion.core.bus import DialogueStream

        stream = DialogueStream()
        await stream.emit("done", text="Я здесь")
        return stream


class FakeFriendsBrowser:
    """Окно с панелью друзей: видно, кого она прочитала и кому написала."""

    def __init__(self) -> None:
        self.logged_in = True
        self.friends = [
            {"id": "111", "name": "notzer0puck", "status": "В сети"},
            {"id": "222", "name": "Nozeru", "status": "Не в сети"},
        ]
        self.written: list[tuple[str, list[str]]] = []
        self.reads = 0

    async def start(self) -> bool:
        return True

    async def close(self) -> None:
        return None

    async def token(self) -> str:
        return ""

    async def check_login(self) -> bool:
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

    async def send(self, channel_id: str, chunks: list[str]) -> dict:
        return {"id": "1", "chunks": list(chunks)}

    def status(self) -> dict:
        return {"running": True, "logged_in": True}

    # --- друзья ---

    async def list_friends(self) -> list[dict]:
        self.reads += 1
        return [dict(friend) for friend in self.friends]

    async def send_to_friend(self, name: str, chunks: list[str]) -> dict:
        self.written.append((name, list(chunks)))
        return {"id": "999"}


def make_bot(browser: FakeFriendsBrowser | None = None) -> DiscordCompanion:
    return DiscordCompanion(
        CFG,
        FakeDialogue(),
        token="",
        browser=browser if browser is not None else FakeFriendsBrowser(),
        allowed_user_names=("notzer0puck",),
        self_name="Zera",
    )


def _registry() -> Registry:
    from companion.tools.builtin import _register_discord

    registry = Registry()
    _register_discord(registry)
    return registry


# --- бот ----------------------------------------------------------------------


async def test_bot_lists_friends_by_name():
    bot = make_bot()
    result = await bot.list_friends()
    assert result["ok"] is True
    names = [friend["name"] for friend in result["friends"]]
    assert names == ["notzer0puck", "Nozeru"]


async def test_bot_writes_dm_to_friend():
    browser = FakeFriendsBrowser()
    bot = make_bot(browser)
    result = await bot.write_dm(user="Nozeru", text="привет")
    assert result["ok"] is True
    assert browser.written == [("Nozeru", ["привет"])]


async def test_bot_says_so_without_discord():
    bot = make_bot()
    bot.browser = None
    assert (await bot.list_friends())["ok"] is False
    assert (await bot.write_dm(user="Nozeru", text="привет"))["ok"] is False


async def test_bot_needs_name_and_text():
    bot = make_bot()
    assert (await bot.write_dm(user="", text="привет"))["reason"] == "не указано, кому писать"
    assert (await bot.write_dm(user="Nozeru", text="  "))["reason"] == "нечего писать"


# --- инструменты ---------------------------------------------------------------


def test_friend_tools_are_registered():
    registry = _registry()
    assert registry.get("discord.friends") is not None
    assert registry.get("discord.write_dm") is not None


async def test_friend_tools_call_the_bot():
    registry = _registry()
    browser = FakeFriendsBrowser()
    ctx = {"discord": make_bot(browser)}
    result = await registry.get("discord.friends").handler(ctx=ctx)
    assert result["ok"] is True
    result = await registry.get("discord.write_dm").handler(
        friend="Nozeru", text="привет", ctx=ctx
    )
    assert result["ok"] is True
    assert browser.written == [("Nozeru", ["привет"])]


async def test_friend_tools_without_discord_say_so():
    registry = _registry()
    result = await registry.get("discord.friends").handler(ctx={})
    assert result["ok"] is False
    assert result["reason"]
    result = await registry.get("discord.write_dm").handler(friend="Nozeru", text="при", ctx={})
    assert result["ok"] is False


# --- политика ------------------------------------------------------------------


def test_reading_friends_is_allowed_but_writing_is_not():
    """Смотреть список друзей можно самой, писать им — только по просьбе."""
    from companion.autonomy.activities import SELF_ACTIVITY

    policy = CFG.tool_policy.get("autonomy") or {}
    assert "discord.friends" in SELF_ACTIVITY
    assert "discord.friends" in (policy.get("allowed_self_activity") or [])
    assert "discord.write_dm" not in SELF_ACTIVITY
    assert "discord.write_dm" in (policy.get("forbidden_self_activity") or [])


@pytest.mark.parametrize("tool", ["discord.friends", "discord.write_dm"])
def test_friend_tools_have_a_policy(tool: str):
    registry = _registry()
    assert registry.get(tool).policy in {"read", "write"}
