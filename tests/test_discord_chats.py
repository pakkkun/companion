"""Переключение между беседами: одна вкладка на его личку, другая на остальное.

Окно показывает одну переписку, поэтому беседа, которую она слушает, живёт в
той вкладке, которую она открыла. Его личка обязана слышаться всегда — даже
пока она читает сервер или чью-то личку, — поэтому за ней закреплена первая
вкладка. Остальные беседы живут в рабочей вкладке и слушаются по очереди.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from companion.channels.discord import DiscordCompanion
from companion.channels.discord_browser import (
    DMS_JS,
    MESSAGES_JS,
    SCROLL_UP_JS,
    WATCH_SCRIPT,
    DiscordBrowser,
    _pick_chat,
)
from companion.config import load_config
from companion.tools.registry import Registry

CFG = load_config()


# --- фейки окна ----------------------------------------------------------------


class FakeWatchPage:
    """Страница, в которой можно повесить наблюдение и прочитать список бесед."""

    def __init__(self, url: str = "https://discord.com/channels/@me/1") -> None:
        self.url = url
        self.closed = False
        self.watching = False
        self.armed = False
        self.count = 3  # сообщений на экране: столько и есть «история»
        self.gotoes: list[str] = []
        self.focused = 0
        # Беседы в боковой полосе.
        self.dms: list[dict[str, str]] = [{"id": "9", "name": "Nozeru", "note": ""}]
        # Чем было взведено наблюдение: какой номер прочитанного ушло в страницу.
        self.arm_arg = ""
        # Сообщения на экране: снизу вверх, как в разметке.
        self.messages: list[dict[str, str]] = []
        # Сколько раз поднимали переписку.
        self.scrolls = 0
        # Кого страница должна замечать как упоминание.
        self.mentions: object = None

    def is_closed(self) -> bool:
        return self.closed

    async def expose_function(self, name: str, handler) -> None:
        self.exposed = name

    async def goto(self, url: str, **_: object) -> None:
        self.gotoes.append(url)
        self.url = url
        self.watching = False
        self.armed = False

    async def wait_for_selector(self, selector: str, timeout: int = 0) -> None:  # noqa: ASYNC109
        return None

    async def bring_to_front(self) -> None:
        self.focused += 1

    async def wait_for_timeout(self, ms: int) -> None:
        return None

    async def evaluate(self, script: str, arg: object = None) -> object:
        if script == WATCH_SCRIPT:
            self.watching = True
            return "ставлю"
        if "window.__companionWatch.arm(" in script:
            self.armed = True
            self.arm_arg = script
            return True
        if "Boolean(window.__companionWatch)" in script:
            return self.watching
        if "window.__companionMentions" in script:
            self.mentions = arg
            return None
        if script == SCROLL_UP_JS:
            self.scrolls += 1
            # Поднялись выше: сверху появились более старые сообщения.
            older = {"author": "он", "text": f"было выше {self.scrolls}", "ts": ""}
            self.messages = [older, *self.messages]
            return {"ok": True, "moved": 700}
        if script == MESSAGES_JS:
            return list(self.messages)
        if "chat-messages-" in script and ".length" in script:
            return self.count
        if script == DMS_JS:
            return self.dms
        return None


class FakeContext:
    """Контекст окна: умеет открывать новые вкладки."""

    def __init__(self) -> None:
        self.pages: list[FakeWatchPage] = []

    async def new_page(self) -> FakeWatchPage:
        page = FakeWatchPage()
        self.pages.append(page)
        return page


def make_browser(tmp_path: Path, page: FakeWatchPage | None = None) -> DiscordBrowser:
    browser = DiscordBrowser(profile_dir=tmp_path, typing_delay_ms=1, word_pause_ms=0)
    browser.logged_in = True
    browser._page = page if page is not None else FakeWatchPage()
    browser._context = FakeContext()
    browser._message_handler = lambda *a, **k: None
    return browser


# --- какая вкладка держит какую беседу ----------------------------------------


async def test_private_chat_stays_in_the_first_tab(tmp_path):
    """Его личка — в первой вкладке: её слушают всегда, куда бы она ни пошла."""
    page = FakeWatchPage("https://discord.com/channels/@me/1")
    browser = make_browser(tmp_path, page)
    assert await browser.chat_page("1") is page


async def test_other_chats_use_the_working_tab(tmp_path):
    """Чужая беседа — в рабочей вкладке, а его личку она не сдвигает."""
    page = FakeWatchPage("https://discord.com/channels/@me/1")
    browser = make_browser(tmp_path, page)
    other = FakeWatchPage()
    browser._free_page = other
    assert await browser.chat_page("2") is other
    assert page.gotoes == []  # первая вкладка не тронута


async def test_working_tab_is_created_when_there_is_none(tmp_path):
    """Если рабочей вкладки нет — она открывается."""
    page = FakeWatchPage("https://discord.com/channels/@me/1")
    browser = make_browser(tmp_path, page)
    assert await browser.chat_page("2") is not None


async def test_main_chat_is_pinned_to_the_first_tab(tmp_path):
    """Личка с ним закрепляется за первой вкладкой и слушается всегда."""
    page = FakeWatchPage("https://discord.com/channels/@me/1")
    page.dms = [{"id": "42", "name": "notzer0puck", "note": ""}]
    browser = make_browser(tmp_path, page)
    browser._friend_names["1495427472257454110"] = "notzer0puck"
    assert await browser.open_main_chat("1495427472257454110") == "42"
    assert browser.main_chat == "42"
    assert page.watching is True  # входящие в личку не должны потеряться
    assert page.gotoes == ["https://discord.com/channels/@me/42"]


async def test_main_chat_does_not_fall_to_the_working_tab(tmp_path):
    """Закреплённая личка остаётся в первой вкладке: её не вытеснит другая."""
    page = FakeWatchPage("https://discord.com/channels/@me/1")
    browser = make_browser(tmp_path, page)
    browser._main_chat = "42"
    other = FakeWatchPage()
    browser._free_page = other
    assert await browser.chat_page("42") is page
    assert await browser.chat_page("7") is other  # остальное — в рабочей


# --- слушатель беседы ----------------------------------------------------------


async def test_one_chat_has_only_one_listener(tmp_path):
    """Вторая вкладка на ту же беседу не слушает: это дубликат в диалоге."""
    browser = make_browser(tmp_path)
    first = FakeWatchPage("https://discord.com/channels/@me/5")
    second = FakeWatchPage("https://discord.com/channels/@me/5")
    await browser.watch_chat(first, "5")
    await browser.watch_chat(second, "5")
    assert first.watching is True
    assert second.watching is False


async def test_listener_passes_the_chat_on_when_it_moves_away(tmp_path):
    """Вкладка ушла в другую переписку — прежняя беседа слушателя уже не имеет."""
    browser = make_browser(tmp_path)
    first, second = FakeWatchPage(), FakeWatchPage()
    await browser.watch_chat(first, "5")
    first.url = "https://discord.com/channels/@me/7"  # ушла в другую беседу
    await browser.watch_chat(second, "5")
    assert second.watching is True


async def test_same_tab_is_rearmed_because_watch_may_have_died(tmp_path):
    """Та же вкладка на ту же беседу: наблюдение переставляется заново.

    Наблюдение живёт в самой странице и умирает при переходе на другой адрес,
    поэтому повторный вызов обязан его взвести — иначе входящие потеряются.
    """
    browser = make_browser(tmp_path)
    page = FakeWatchPage("https://discord.com/channels/@me/5")
    await browser.watch_chat(page, "5")
    page.armed = False
    await browser.watch_chat(page, "5")
    assert page.watching is True
    assert page.armed is True  # взводим заново: наблюдение могло умереть


async def test_watch_is_armed_with_the_last_read_message(tmp_path):
    """Наблюдение взводится с номером прочитанного — пришедшее мимо не теряется.

    Без этого номера всё, что видно на экране, помечается как история, и
    сообщения, пришедшие пока никто не смотрел, пропадают.
    """
    browser = make_browser(tmp_path)
    browser.set_last_seen(lambda channel_id: 1000)
    page = FakeWatchPage("https://discord.com/channels/@me/5")
    await browser.watch_chat(page, "5")
    assert "arm(1000)" in page.arm_arg


async def test_watch_without_history_marks_everything_as_read(tmp_path):
    """Если прочитанного ничего нет — взводим с нулём: экран и есть история."""
    browser = make_browser(tmp_path)
    page = FakeWatchPage("https://discord.com/channels/@me/5")
    await browser.watch_chat(page, "5")
    assert "arm(0)" in page.arm_arg


# --- переключение ---------------------------------------------------------------


async def test_open_chat_opens_it_in_the_working_tab_and_listens(tmp_path):
    """Переключилась на беседу: вкладка открыта, наблюдение поставлено."""
    page = FakeWatchPage("https://discord.com/channels/@me/1")
    browser = make_browser(tmp_path, page)
    assert await browser.open_chat("5") is True
    working = browser._free_page
    assert working is not None
    assert working.gotoes == ["https://discord.com/channels/@me/5"]
    assert working.watching is True
    assert working.armed is True
    assert working.focused >= 1  # человек должен увидеть, где она сейчас


async def test_open_chat_on_his_private_shows_her_the_first_tab(tmp_path):
    """Его личка уже слушается первой вкладкой — просто показываем её."""
    page = FakeWatchPage("https://discord.com/channels/@me/1")
    browser = make_browser(tmp_path, page)
    assert await browser.open_chat("1") is True
    assert page.gotoes == []  # никуда не переключали
    assert page.focused >= 1


async def test_list_dms_reads_the_sidebar(tmp_path):
    """Список бесед — из боковой полосы окна."""
    page = FakeWatchPage("https://discord.com/channels/@me/1")
    browser = make_browser(tmp_path, page)
    assert [chat["name"] for chat in await browser.list_dms()] == ["Nozeru"]


async def test_adopt_takes_the_open_chats(tmp_path):
    """Подхватываются все открытые беседы, включая серверный канал.

    Из серверного канала в чат идёт только призыв по имени, но если вкладка
    уже открыта, упоминание в ней должно её дозвать. Опрос по API, который
    раньше приносил такие призывы, теперь выключен.
    """
    browser = make_browser(tmp_path)
    personal = FakeWatchPage("https://discord.com/channels/@me/5")
    server = FakeWatchPage("https://discord.com/channels/777/888")
    browser._context.pages = [personal, server]
    await browser.adopt_pages()
    assert personal.watching is True
    assert server.watching is True


# --- упоминания и переписка выше -------------------------------------------------


async def test_window_is_told_who_to_notice(tmp_path):
    """Странице говорим, кого замечать: по id и по имени.

    По id — надёжно (у упоминания в разметке есть data-id), по имени — запасной
    путь: «@Zera» может быть и без привязки к аккаунту.
    """
    page = FakeWatchPage("https://discord.com/channels/@me/1")
    browser = make_browser(tmp_path, page)
    await browser.set_mentions(ids=["1561779228293333156"], names=["Zera"])
    assert page.mentions == {
        "ids": ["1561779228293333156"],
        "names": ["zera"],
    }


async def test_read_above_scrolls_up_and_returns_what_was_above(tmp_path):
    """Подняться выше по переписке и вернуть то, чего раньше не было видно."""
    page = FakeWatchPage("https://discord.com/channels/@me/5")
    page.messages = [{"author": "он", "text": "последнее", "ts": ""}]
    browser = make_browser(tmp_path, page)
    browser._watched["5"] = page
    found = await browser.read_above(limit=5, channel_id="5")
    assert page.scrolls == 1
    assert found == [{"author": "он", "text": "было выше 1", "ts": ""}]


async def test_read_above_reads_the_tab_where_the_chat_is(tmp_path):
    """Читать выше надо в той вкладке, где висит беседа с призывом."""
    page = FakeWatchPage("https://discord.com/channels/@me/5")
    working = FakeWatchPage("https://discord.com/channels/@me/9")
    browser = make_browser(tmp_path, page)
    browser._free_page = working
    browser._watched["9"] = working
    await browser.read_above(limit=3, channel_id="9")
    assert working.scrolls == 1
    assert page.scrolls == 0


# --- выбор беседы по имени ------------------------------------------------------


def test_exact_name_beats_substring():
    """«Nozeru» — это переписка с ним, а не групповая «Nozeru, notzer0puck»."""
    chats = [
        {"id": "1", "name": "Nozeru, notzer0puck", "note": "3 участника"},
        {"id": "2", "name": "Nozeru", "note": ""},
    ]
    assert _pick_chat(chats, "Nozeru")["id"] == "2"


def test_substring_finds_group_chat():
    chats = [{"id": "1", "name": "Nozeru, notzer0puck", "note": "3 участника"}]
    assert _pick_chat(chats, "nozeru, notz")["id"] == "1"


def test_unknown_name_finds_nothing():
    assert _pick_chat([{"id": "1", "name": "Nozeru", "note": ""}], "кто-то") is None


# --- уровень канала ---------------------------------------------------------------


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
        owner: bool = True,
    ):  # noqa: ANN201
        from companion.core.bus import DialogueStream

        stream = DialogueStream()
        await stream.emit("done", text="Я здесь")
        return stream


class FakeChatsBrowser:
    """Окно с беседами: видно, какие читала и куда переключалась."""

    def __init__(self) -> None:
        self.logged_in = True
        self.dms = [
            {"id": "111", "name": "notzer0puck", "note": ""},
            {"id": "222", "name": "Nozeru", "note": ""},
            {"id": "333", "name": "Nozeru, notzer0puck", "note": "3 участника"},
        ]
        self.opened: list[str] = []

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

    async def list_dms(self) -> list[dict]:
        return [dict(chat) for chat in self.dms]

    async def open_chat(self, channel_id: str) -> bool:
        self.opened.append(channel_id)
        return channel_id == "222"

    def set_last_seen(self, lookup) -> None:
        self.last_seen = lookup

    @property
    def main_chat(self) -> str:
        return ""

    async def open_main_chat(self, user_id: str) -> str:
        return ""

    async def open_server_channel(self, guild_id: str, channel_id: str) -> bool:
        self.opened.append(channel_id)
        return True

    async def list_guilds(self) -> list[dict]:
        return [{"id": "7", "name": "Сервер Zera"}]

    async def list_channels(self, guild_id: str) -> list[dict]:
        return [{"id": "8", "name": "основной"}]


def make_bot(browser: FakeChatsBrowser) -> DiscordCompanion:
    return DiscordCompanion(
        CFG,
        FakeDialogue(),
        token="",
        browser=browser,
        allowed_user_names=("notzer0puck",),
        self_name="Zera",
    )


def _registry() -> Registry:
    from companion.tools.builtin import _register_discord

    registry = Registry()
    _register_discord(registry)
    return registry


async def test_bot_lists_chats():
    browser = FakeChatsBrowser()
    result = await make_bot(browser).list_chats()
    assert result["ok"] is True
    assert [chat["name"] for chat in result["chats"]] == [
        "notzer0puck",
        "Nozeru",
        "Nozeru, notzer0puck",
    ]


async def test_bot_opens_chat_by_name():
    browser = FakeChatsBrowser()
    result = await make_bot(browser).open_chat(chat="Nozeru")
    assert result == {"ok": True, "chat": "Nozeru"}
    assert browser.opened == ["222"]


async def test_bot_opens_server_channel_too():
    """Беседой может быть и канал сервера: имя узнаётся по названию."""
    browser = FakeChatsBrowser()
    result = await make_bot(browser).open_chat(chat="основной")
    assert result["ok"] is True
    assert browser.opened == ["8"]


async def test_bot_says_so_for_unknown_chat():
    browser = FakeChatsBrowser()
    result = await make_bot(browser).open_chat(chat="нет такого")
    assert result["ok"] is False
    assert result["reason"] == "не нашла такой беседы"


async def test_bot_says_so_without_discord():
    browser = FakeChatsBrowser()
    bot = make_bot(browser)
    bot.browser = None
    assert (await bot.list_chats())["ok"] is False
    assert (await bot.open_chat(chat="Nozeru"))["ok"] is False


# --- инструменты ------------------------------------------------------------------


def test_chat_tools_are_registered():
    registry = _registry()
    assert registry.get("discord.chats") is not None
    assert registry.get("discord.open_chat") is not None


async def test_chat_tools_call_the_bot():
    registry = _registry()
    browser = FakeChatsBrowser()
    ctx = {"discord": make_bot(browser)}
    result = await registry.get("discord.chats").handler(ctx=ctx)
    assert result["ok"] is True
    result = await registry.get("discord.open_chat").handler(chat="Nozeru", ctx=ctx)
    assert result["ok"] is True


async def test_chat_tools_without_discord_say_so():
    registry = _registry()
    result = await registry.get("discord.open_chat").handler(chat="Nozeru", ctx={})
    assert result["ok"] is False


@pytest.mark.parametrize("tool", ["discord.chats", "discord.open_chat"])
def test_chat_tools_are_reading(tool: str):
    registry = _registry()
    assert registry.get(tool).policy == "read"


def test_switching_chats_is_allowed_but_writing_is_not():
    """Переключаться между беседами может сама, писать в них — только по просьбе."""
    from companion.autonomy.activities import SELF_ACTIVITY

    policy = CFG.tool_policy.get("autonomy") or {}
    for tool in ("discord.chats", "discord.open_chat"):
        assert tool in SELF_ACTIVITY
        assert tool in (policy.get("allowed_self_activity") or [])
    assert "discord.write_dm" not in SELF_ACTIVITY
