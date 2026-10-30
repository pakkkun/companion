"""Discord-канал: та же личность, другая доставка.

Канал не должен менять её: тот же диалог, та же память. Проверяем, что
реплика доехала, чужого не слушаем, а подтверждение спрашивается честно.
"""

from __future__ import annotations

import asyncio
import json
import time
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from companion.channels.discord import DiscordCompanion, split_message
from companion.channels.discord_api import (
    DiscordApi,
    DiscordApiError,
    DiscordCaptchaRequired,
    DiscordPrivateMessagesRestricted,
)
from companion.config import load_config
from companion.core.bus import DialogueStream
from companion.db.db import connect, get_kv, init_db, set_kv
from companion.memory import store

CFG = load_config()


class FakeApi:
    """REST-заглушка: ответы и отправленные сообщения видны в тесте."""

    def __init__(self, me: dict | None = None, fail_login: bool = False) -> None:
        self.me_data = me or {"id": "42", "username": "nika", "global_name": "Ника"}
        self.fail_login = fail_login
        self.sent: list[tuple[str, str]] = []
        self.typed: list[str] = []
        self.closed = False
        self.messages: list[dict] = []
        # Личные беседы: id -> номер последнего сообщения.
        self.dm_channels_data: list[dict] = []
        # Серверы и их каналы: где она состоит.
        self.guilds_data: list[dict] = []
        self.guild_channels_data: dict[str, list[dict]] = {}
        # Сообщения бесед: id -> список сообщений (новые сначала).
        self.recent: dict[str, list[dict]] = {}

    async def me(self) -> dict:
        if self.fail_login:
            raise DiscordApiError("Discord отвечает 401")
        return self.me_data

    async def send_message(self, channel_id: str, content: str) -> dict:
        self.sent.append((channel_id, content))
        message = {"id": str(1000 + len(self.messages)), "content": content}
        self.messages.append(message)
        return message

    async def start_typing(self, channel_id: str) -> None:
        self.typed.append(channel_id)

    async def close(self) -> None:
        self.closed = True

    async def dm_channels(self) -> list[dict]:
        return list(self.dm_channels_data)

    async def guilds(self) -> list[dict]:
        return list(self.guilds_data)

    async def guild_channels(self, guild_id: str) -> list[dict]:
        return list(self.guild_channels_data.get(guild_id, []))

    async def recent_messages(self, channel_id: str, limit: int = 20) -> list[dict]:
        return list(self.recent.get(channel_id, []))


class FakeConnection:
    """Шлюз-заглушка: только факт подъёма и остановки."""

    def __init__(self) -> None:
        self.started = False
        self.stopped = False

    async def start(self) -> None:
        self.started = True

    async def stop(self) -> None:
        self.stopped = True


class FakeDialogue:
    """Диалог-заглушка: отдаёт заранее заданные события потока."""

    def __init__(self, events: list[tuple[str, dict]] | None = None) -> None:
        self.events = events or [("done", {"text": "Привет"})]
        self.calls: list[tuple[str, str, str]] = []
        # Кого она остановила и где: «стоп» должен гасить ход.
        self.stops: list[tuple[str, str]] = []
        # Что пришло к ней «о позыве»: контекст до тега.
        self.mentions: list[str] = []
        # Кто написал: по этому видно, может ли она решить промолчать.
        self.authors: list[str] = []
        # Картинка из сообщения: она должна увидеть её сама.
        self.pictures: list[dict | None] = []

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
    ) -> DialogueStream:
        self.calls.append((channel, chat_id, text))
        self.mentions.append(mention)
        self.authors.append(author_id)
        self.pictures.append(picture)
        stream = DialogueStream()
        for kind, data in self.events:
            await stream.emit(kind, **data)
        return stream

    def stop(self, channel: str, chat_id: str) -> bool:
        """Остановить ход: как у живого диалога."""
        self.stops.append((channel, chat_id))
        return True


class FakeBrowser:
    """Окно браузера-заглушка: видно, что она туда отправила."""

    def __init__(self, logged_in: bool = True) -> None:
        self.logged_in = logged_in
        self.sent: list[tuple[str, list[str]]] = []
        self.opened: list[str] = []
        self.typing: list[str] = []
        # Кого она замечает как упоминание.
        self.mention_ids: list[str] = []
        self.mention_names: list[str] = []
        # Как её просили читать выше.
        self.above_reads: list[tuple[int, str]] = []
        # В каком сервере читать выше: серверный канал открывается отдельно.
        self.above_guilds: list[str] = []
        # Куда писали в серверный канал: сервер, канал, текст.
        self.sent_to: list[tuple[str, str, list[str]]] = []
        # Какие сообщения добирали через API, когда в окне не было адреса.
        self.api_messages: list[tuple[str, str]] = []
        # Что API вернёт на такой запрос.
        self.api_message_data: dict | None = None

    async def start(self) -> bool:
        return True

    async def close(self) -> None:
        return None

    async def token(self) -> str:
        return ""

    async def check_login(self) -> bool:
        return self.logged_in

    async def ensure_ready(self) -> bool:
        """Готово ли окно к отправке: проверяется на живо, как в настоящем."""
        return self.logged_in

    async def wait_for_login(self, wait_seconds: float = 300.0) -> bool:
        return self.logged_in

    async def watch_messages(self, handler) -> None:
        self.handler = handler

    async def install_watch(self) -> None:
        return None

    async def arm_watch(self, settle_ms: int = 1200) -> None:
        return None

    async def open_chat(self, channel_id: str) -> bool:
        self.opened.append(channel_id)
        return True

    def set_last_seen(self, lookup) -> None:
        self.last_seen = lookup

    @property
    def main_chat(self) -> str:
        return ""

    async def open_main_chat(self, user_id: str) -> str:
        return ""

    async def show_typing(self, channel_id: str) -> bool:
        self.typing.append(channel_id)
        return True

    async def send(self, channel_id: str, chunks: list[str], dedupe: bool = False) -> dict:
        self.sent.append((channel_id, list(chunks)))
        return {"id": "9001", "chunks": list(chunks)}

    async def send_to(
        self, guild_id: str, channel_id: str, chunks: list[str], dedupe: bool = False
    ) -> dict:
        self.sent_to.append((guild_id, channel_id, list(chunks)))
        return {"id": "9002", "chunks": list(chunks)}

    async def set_mentions(self, ids=(), names=()) -> None:
        self.mention_ids = list(ids)
        self.mention_names = list(names)

    async def read_above(
        self, limit: int = 10, channel_id: str = "", guild_id: str = ""
    ) -> list[dict]:
        self.above_reads.append((limit, channel_id))
        self.above_guilds.append(guild_id)
        return [{"author": "он", "text": "то, что было выше"}]

    async def message_from_api(
        self, channel_id: str, message_id: str
    ) -> dict | None:
        self.api_messages.append((channel_id, message_id))
        return self.api_message_data

    def status(self) -> dict:
        return {"running": True, "logged_in": self.logged_in}


class ClosedWindowBrowser(FakeBrowser):
    """Окно закрыли посреди отправки: страницы больше нет."""

    async def send(self, channel_id: str, chunks: list[str], dedupe: bool = False) -> dict:
        raise RuntimeError("Target page, context or browser has been closed")


def make_bot(dialogue: FakeDialogue | None = None, **kwargs) -> DiscordCompanion:
    api = kwargs.pop("api", None) or FakeApi()
    connection = kwargs.pop("connection", None) or FakeConnection()
    token = kwargs.pop("token", "test-token")
    bot = DiscordCompanion(CFG, dialogue or FakeDialogue(), token=token, **kwargs)
    bot.api = api
    bot.connection = connection
    # Паузу между сообщениями в тестах не ждём: она проверяется отдельно.
    bot.min_send_interval_seconds = 0.0
    # Ожидание тишины тоже: сборку сообщений проверяют отдельные тесты.
    bot.bundle_wait_seconds = 0.0
    return bot


def incoming(
    content: str,
    author_id: str = "7",
    channel_id: str = "42",
    bot: bool = False,
) -> dict:
    return {
        "id": "999",
        "channel_id": channel_id,
        "content": content,
        "author": {"id": author_id, "bot": bot, "username": "он"},
    }


# --- его слова: только его --------------------------------------------------------


@pytest.mark.asyncio
async def test_only_his_nick_and_avatar_are_his_words():
    """Опознание человека — по нику и по аватарке.

    Ник можно сменить, аватарку — нет. Чужое сообщение, даже с его ником,
    разрешением не является.
    """
    bot = make_bot()
    bot.owner_names = {"notzer0puck"}
    bot.owner_avatar = "a_1234567890"
    assert await bot.is_owner(
        "notzer0puck", "https://cdn.discordapp.com/avatars/1/a_1234567890.png"
    )
    # Тот же ник, но другая аватарка — это другой человек.
    assert not await bot.is_owner(
        "notzer0puck", "https://cdn.discordapp.com/avatars/2/b_9876543210.png"
    )
    # Чужой ник — не он.
    assert not await bot.is_owner(
        "кто-то ещё", "https://cdn.discordapp.com/avatars/1/a_1234567890.png"
    )


@pytest.mark.asyncio
async def test_without_an_avatar_the_nick_is_enough():
    """У сообщений в группе аватарки нет — сверяем по нику."""
    bot = make_bot()
    bot.owner_names = {"notzer0puck"}
    bot.owner_avatar = ""
    assert await bot.is_owner("notzer0puck", "")
    assert not await bot.is_owner("кто-то ещё", "")


@pytest.mark.asyncio
async def test_without_known_nicks_nobody_is_identified():
    """Нет ников — опознавать нечем, и ошибаться опаснее, чем промолчать."""
    bot = make_bot()
    bot.owner_names = set()
    assert not await bot.is_owner("notzer0puck", "")


@pytest.mark.asyncio
async def test_the_friends_are_the_second_chance():
    """Не вышло сразу — спрашиваем друзей: там оба его аккаунта.

    Список друзей — запасной путь, а не первый: сначала ник и аватарка.
    """

    class B:
        async def list_friends(self):
            return [{"id": "1495427472257454110", "name": "notzer0puck"}]

    bot = make_bot()
    bot.owner_names = {"notzer0puck"}
    bot.owner_avatar = "a_1234567890"
    bot.browser = B()
    # Ник и аватарка не совпали, а он — в друзьях: узнали по друзьям.
    assert await bot.is_owner("Nozeru", "", "1495427472257454110")
    # А постороннего в друзьях нет.
    assert not await bot.is_owner("посторонний", "", "999")


@pytest.mark.asyncio
async def test_the_friends_list_is_not_read_on_every_message():
    """Список друзей кэшируется: на каждую чужую реплику в окно не ходим."""
    calls = []

    class B:
        async def list_friends(self):
            calls.append(1)
            return [{"id": "1", "name": "не он"}]

    bot = make_bot()
    bot.owner_names = {"notzer0puck"}
    bot.browser = B()
    for _ in range(5):
        await bot.is_owner("посторонний", "")
    assert len(calls) == 1


# --- разбиение длинных сообщений ----------------------------------------------


def test_split_message_keeps_all_text():
    text = "строка\n" * 500
    chunks = split_message(text, limit=100)
    assert all(len(chunk) <= 100 for chunk in chunks)
    assert "".join(chunks) == text


def test_split_message_cuts_long_word():
    text = "я" * 250
    chunks = split_message(text, limit=100)
    assert all(len(chunk) <= 100 for chunk in chunks)
    assert "".join(chunks) == text


# --- ошибки Discord ------------------------------------------------------------


def api_with_response(response: httpx.Response) -> DiscordApi:
    """API, который отвечает заранее заданным ответом."""
    api = DiscordApi("test-token", rest_base="https://example.test")
    api._client = httpx.AsyncClient(transport=httpx.MockTransport(lambda request: response))
    return api


@pytest.mark.asyncio()
async def test_captcha_is_reported_honestly():
    """Discord требует капчу — это не «ошибка отправки», а конкретная причина."""
    api = api_with_response(
        httpx.Response(
            400,
            json={"captcha_key": ["captcha-required"], "captcha_sitekey": "sitekey"},
        )
    )
    with pytest.raises(DiscordCaptchaRequired):
        await api.send_message("42", "привет")
    await api.close()


@pytest.mark.asyncio()
async def test_private_messages_restriction_is_named():
    """Код 340002 — ограничение аккаунта, а не «сообщение потерялось»."""
    api = api_with_response(
        httpx.Response(403, json={"message": "Send private messages restricted", "code": 340002})
    )
    with pytest.raises(DiscordPrivateMessagesRestricted):
        await api.send_message("42", "привет")
    await api.close()


@pytest.mark.asyncio()
async def test_dead_token_is_named():
    """401 — это «токен отозван», а не загадочное «Discord отвечает 401»."""
    api = api_with_response(httpx.Response(401, json={"message": "401: Unauthorized"}))
    with pytest.raises(DiscordApiError) as err:
        await api.me()
    assert "токен" in str(err.value)
    await api.close()


@pytest.mark.asyncio()
async def test_guild_channels_keep_only_where_people_write():
    """Список каналов сервера: только текстовые, с номером последнего сообщения.

    Номер последнего сообщения — это признак нового, по нему опрос понимает,
    что канал пора перечитать.
    """
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/guilds"):
            return httpx.Response(200, json=[{"id": "g1", "name": "Сервер"}])
        return httpx.Response(
            200,
            json=[
                {
                    "id": "c1",
                    "name": "основной",
                    "type": 0,
                    "last_message_id": "150",
                },
                {"id": "v1", "name": "Голосовая", "type": 2},
            ],
        )

    api = DiscordApi("test-token", rest_base="https://example.test")
    api._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    guilds = await api.guilds()
    assert guilds == [{"id": "g1", "name": "Сервер"}]
    channels = await api.guild_channels("g1")
    assert channels == [
        {
            "id": "c1",
            "guild_id": "g1",
            "name": "основной",
            "last_message_id": "150",
        }
    ]
    await api.close()


# --- доставка: честно и без настойчивости --------------------------------------


class RestrictedApi(FakeApi):
    """Discord отклоняет отправку личных сообщений."""

    def __init__(self) -> None:
        super().__init__()
        self.attempts = 0

    async def send_message(self, channel_id: str, content: str) -> dict:
        self.attempts += 1
        raise DiscordPrivateMessagesRestricted()


class DialogueWithMemory(FakeDialogue):
    """Диалог, у которого есть настоящая память — как у живого сервиса."""

    def __init__(self, conn, events=None) -> None:  # noqa: ANN001
        super().__init__(events)
        self.conn = conn


@pytest.fixture()
def db(tmp_path):
    conn = connect(tmp_path / "discord.db")
    init_db(conn)
    yield conn
    conn.close()


@pytest.mark.asyncio()
async def test_failed_delivery_is_marked_in_memory(db):
    """Ответ не дошёл — панель не должна показывать его как доставленный."""
    dialogue = DialogueWithMemory(db, [("done", {"text": "Я здесь"})])
    bot = make_bot(dialogue, api=RestrictedApi())
    store.save_message(db, channel="discord", chat_id="discord:42", role="her", text="Я здесь")
    await bot._handle_event("MESSAGE_CREATE", incoming("привет"))
    rows = store.recent_messages(db, "discord", "discord:42", limit=5)
    meta = json.loads(rows[-1]["meta"] or "{}")
    assert meta.get("delivery") == "failed"
    assert "личных сообщений" in meta.get("delivery_reason", "")


@pytest.mark.asyncio()
async def test_restricted_account_is_not_hammered(db):
    """После ограничения Discord она не долбит отправку: ждёт и пробует позже."""
    api = RestrictedApi()
    bot = make_bot(FakeDialogue(), api=api)
    await bot._send("42", "первая попытка")
    assert api.attempts == 1
    await bot._send("42", "вторая попытка")
    assert api.attempts == 1  # вторую даже не пробовали
    assert bot.status()["restricted"] is True


@pytest.mark.asyncio()
async def test_status_reports_last_chat():
    bot = make_bot()
    assert bot.status()["chat_id"] == ""
    await bot._handle_event("MESSAGE_CREATE", incoming("привет"))
    assert bot.status()["chat_id"] == "discord:42"


# --- чтение входящих из окна браузера -------------------------------------------


def browser_message(
    author: str = "notzer0puck",
    content: str = "привет",
    channel_id: str = "42",
    message_id: str = "1561790000000000000",
    mentioned: bool = False,
    guild: str = "",
    before: list[dict] | None = None,
    images: list[str] | None = None,
    has_media: bool = False,
) -> dict:
    """Сообщение, прочитанное из окна: там видно имя, а не id."""
    return {
        "id": message_id,
        "channel_id": channel_id,
        "author": author,
        "content": content,
        "images": images or [],
        "has_media": has_media,
        "ts": "2026-10-19T20:00:00.000Z",
        "mentioned": mentioned,
        "guild": guild,
        "before": before or [],
    }


def fake_picture(description: str = "бинго-лист") -> dict:
    """Разгляденная картинка: слова о ней и сама картинка."""
    return {
        "label": "image.png",
        "note": f"[картинка image.png: {description}]",
        "mark": "[картинка image.png]",
        "data": b"\x89PNG\r\n\x1a\n" + b"\x00" * 8,
        "path": "data/attachments/image.png",
    }


@pytest.mark.asyncio()
async def test_picture_without_words_reaches_the_dialogue(monkeypatch):
    """Картинка без слов — тоже сообщение.

    Без этого она видела бы пустое сообщение и отвечала «не понимаю, что
    прислали».
    """
    seen: list[list] = []

    async def fake_describe(router, items, **kwargs):  # noqa: ANN001, ANN202
        seen.append(list(items))
        return [fake_picture()]

    monkeypatch.setattr("companion.channels.discord.describe_attachments", fake_describe)
    browser = FakeBrowser()
    bot = make_bot(
        FakeDialogue([("done", {"text": "Вижу"})]),
        browser=browser,
        allowed_user_names=("notzer0puck",),
        self_name="Zera",
    )
    message = browser_message(content="")
    message["images"] = ["https://cdn.discordapp.com/attachments/42/77/image.png"]
    await bot._handle_browser_message(message)

    assert seen, "картинку должны были разглядеть"
    assert bot.dialogue.calls, "сообщение с картинкой должно дойти до диалога"
    picture = bot.dialogue.pictures[0]
    assert picture is not None, "картинка должна дойти до неё целиком"
    assert picture["data"], "она должна увидеть картинку своими глазами"
    assert "бинго-лист" in picture["note"]
    assert browser.sent == [("42", ["Вижу"])]


@pytest.mark.asyncio()
async def test_picture_without_address_is_taken_from_api(monkeypatch):
    """Адрес картинки не подставился — сообщение не теряется, его доберут из API.

    В окне Discord картинка может быть ещё не загружена. Тогда в разметке
    видно только место под неё, а настоящий адрес вложения знает API.
    """
    seen: list[list] = []

    async def fake_describe(router, items, **kwargs):  # noqa: ANN001, ANN202
        seen.append(list(items))
        return [fake_picture()]

    monkeypatch.setattr("companion.channels.discord.describe_attachments", fake_describe)
    browser = FakeBrowser()
    browser.api_message_data = {
        "attachments": [
            {
                "url": "https://media.discordapp.net/attachments/42/77/image.png",
                "filename": "image.png",
                "content_type": "image/png",
            }
        ]
    }
    bot = make_bot(
        FakeDialogue([("done", {"text": "Вижу"})]),
        browser=browser,
        allowed_user_names=("notzer0puck",),
        self_name="Zera",
    )
    await bot._handle_browser_message(
        browser_message(content="", images=[], has_media=True)
    )

    assert browser.api_messages == [("42", "1561790000000000000")]
    assert seen, "картинку из API должны были разглядеть"
    assert bot.dialogue.calls, "сообщение с картинкой должно дойти до диалога"
    assert bot.dialogue.pictures[0] is not None
    assert browser.sent == [("42", ["Вижу"])]


@pytest.mark.asyncio()
async def test_media_hint_does_not_swallow_the_text():
    """Картинка не досталась, но слова есть — на слова всё равно отвечаем."""
    browser = FakeBrowser()
    bot = make_bot(
        FakeDialogue([("done", {"text": "Слышу"})]),
        browser=browser,
        allowed_user_names=("notzer0puck",),
        self_name="Zera",
    )
    await bot._handle_browser_message(
        browser_message(content="посмотри", images=[], has_media=True)
    )

    assert browser.api_messages == [
        ("42", "1561790000000000000"),
        ("42", "1561790000000000000"),
    ]
    assert bot.dialogue.calls, "текст должен дойти до диалога"
    assert browser.sent == [("42", ["Слышу"])]


@pytest.mark.asyncio()
async def test_empty_message_with_broken_media_is_not_answered():
    """Картинка не досталась и слов нет — молчим, а не отвечаем в пустоту."""
    browser = FakeBrowser()
    bot = make_bot(
        FakeDialogue([("done", {"text": "Что?"})]),
        browser=browser,
        allowed_user_names=("notzer0puck",),
        self_name="Zera",
    )
    await bot._handle_browser_message(
        browser_message(content="", images=[], has_media=True)
    )

    assert browser.api_messages == [
        ("42", "1561790000000000000"),
        ("42", "1561790000000000000"),
    ]
    assert bot.dialogue.calls == []
    assert browser.sent == []


@pytest.mark.asyncio()
async def test_picture_comes_to_the_dialogue_with_the_picture(monkeypatch):
    """К тексту картинка не приклеивается словами: она уходит в модель сама.

    Описание остаётся в истории разговора, а в сообщении, которое читает
    модель, — короткая пометка и сама картинка.
    """

    async def fake_describe(router, items, **kwargs):  # noqa: ANN001, ANN202
        return [fake_picture()]

    monkeypatch.setattr("companion.channels.discord.describe_attachments", fake_describe)
    bot = make_bot(
        FakeDialogue([("done", {"text": "Вижу"})]),
        browser=FakeBrowser(),
        allowed_user_names=("notzer0puck",),
        self_name="Zera",
    )
    message = browser_message(content="посмотри")
    message["images"] = ["https://cdn.discordapp.com/attachments/42/77/image.png"]
    await bot._handle_browser_message(message)

    text = bot.dialogue.calls[0][2]
    assert "посмотри" in text
    picture = bot.dialogue.pictures[0]
    assert picture is not None
    assert picture["mark"] == "[картинка image.png]"
    assert picture["data"]


@pytest.mark.asyncio()
async def test_silent_picture_model_does_not_stop_the_dialogue(monkeypatch):
    """Если модель не разглядела картинку — разговор всё равно идёт."""

    async def fake_describe(router, items, **kwargs):  # noqa: ANN001, ANN202
        return [
            {
                "label": "image.png",
                "note": "[картинка image.png: не разглядела]",
                "mark": "[картинка image.png]",
                "data": b"",
                "path": "",
            }
        ]

    monkeypatch.setattr("companion.channels.discord.describe_attachments", fake_describe)
    bot = make_bot(
        FakeDialogue([("done", {"text": "Понял"})]),
        browser=FakeBrowser(),
        allowed_user_names=("notzer0puck",),
        self_name="Zera",
    )
    message = browser_message(content="привет")
    message["images"] = ["https://cdn.discordapp.com/attachments/42/77/image.png"]
    await bot._handle_browser_message(message)
    assert bot.dialogue.calls
    assert bot.browser.sent == [("42", ["Понял"])]


@pytest.mark.asyncio()
async def test_message_from_window_is_answered():
    """Окно — источник входящих: сообщение от него доходит до диалога и ответа."""
    browser = FakeBrowser()
    bot = make_bot(
        FakeDialogue([("done", {"text": "Я здесь"})]),
        browser=browser,
        allowed_user_names=("notzer0puck",),
        self_name="Zera",
    )
    await bot._handle_browser_message(browser_message())
    assert bot.dialogue.calls == [("discord", "discord:42", "привет")]
    assert browser.sent == [("42", ["Я здесь"])]


@pytest.mark.asyncio()
async def test_picture_from_api_poll_is_not_dropped(monkeypatch):
    """Картинка из опроса Discord — тоже сообщение.

    Опрос идёт через API: там у сообщения есть вложения. Без их разбора
    сообщение выглядит пустым и теряется.
    """

    async def fake_describe(router, items, **kwargs):  # noqa: ANN001, ANN202
        return [fake_picture()]

    monkeypatch.setattr("companion.channels.discord.describe_attachments", fake_describe)
    api = FakeApi()
    api.recent["42"] = [
        {
            "id": "1561790000000000001",
            "author": {"id": "1495427472257454110", "username": "notzer0puck"},
            "content": "",
            "attachments": [
                {
                    "url": "https://cdn.discordapp.com/attachments/42/77/image.png",
                    "filename": "image.png",
                    "content_type": "image/png",
                }
            ],
        }
    ]
    bot = make_bot(
        FakeDialogue([("done", {"text": "Вижу"})]),
        api=api,
        browser=FakeBrowser(),
        allowed_user_ids=("1495427472257454110",),
        self_name="Zera",
    )
    await bot._read_new_messages("42")
    assert bot.dialogue.calls, "сообщение с картинкой не должно теряться"
    picture = bot.dialogue.pictures[0]
    assert picture is not None
    assert picture["data"], "картинка должна дойти до неё целиком"


@pytest.mark.asyncio()
async def test_own_message_from_window_is_ignored():
    """Она не отвечает сама себе, даже если окно показало её сообщение."""
    browser = FakeBrowser()
    bot = make_bot(
        FakeDialogue(),
        browser=browser,
        allowed_user_names=("notzer0puck",),
        self_name="Zera",
    )
    await bot._handle_browser_message(browser_message(author="Zera"))
    assert bot.dialogue.calls == []
    assert browser.sent == []


@pytest.mark.asyncio()
async def test_stranger_from_window_is_ignored():
    """В окне видно имя: чужие сообщения она не слушает."""
    browser = FakeBrowser()
    bot = make_bot(
        FakeDialogue(),
        browser=browser,
        allowed_user_names=("notzer0puck",),
        self_name="Zera",
    )
    await bot._handle_browser_message(browser_message(author="кто-то ещё"))
    assert bot.dialogue.calls == []
    assert browser.sent == []


@pytest.mark.asyncio()
async def test_seen_message_is_not_answered_twice(db):
    """Одно и то же сообщение не должно уйти в диалог дважды.

    Иначе переписка после перезапуска окна приходит заново, и она отвечает
    на каждое старое сообщение.
    """
    dialogue = DialogueWithMemory(db, [("done", {"text": "Я здесь"})])
    bot = make_bot(
        dialogue,
        browser=FakeBrowser(),
        allowed_user_names=("notzer0puck",),
        self_name="Zera",
    )
    await bot._handle_browser_message(browser_message())
    await bot._handle_browser_message(browser_message())
    assert len(dialogue.calls) == 1


@pytest.mark.asyncio()
async def test_older_message_is_skipped(db):
    """Всё, что не новее последнего прочитанного, — уже виденная переписка."""
    dialogue = DialogueWithMemory(db)
    bot = make_bot(dialogue, browser=FakeBrowser(), allowed_user_names=("notzer0puck",))
    await bot._remember_id("42", "1561790000000000009")
    assert await bot._seen_message("42", "1561790000000000008")
    assert not await bot._seen_message("42", "1561790000000000010")
    assert not await bot._seen_message("43", "1561790000000000008")


def test_allowed_names_check():
    """Пустой список имён при заданных id — не пропускаем никого."""
    bot = make_bot(allowed_user_ids=("7",))
    assert bot._is_allowed_name("кто угодно") is False
    bot = make_bot(allowed_user_names=("notzer0puck",))
    assert bot._is_allowed_name("Notzer0puck") is True
    assert bot._is_allowed_name("другой") is False


@pytest.mark.asyncio()
async def test_without_token_nothing_goes_to_api():
    """Без токена путь через API закрыт: Discord считает его самостоятельной отправкой."""
    browser = FakeBrowser()
    api = FakeApi()
    bot = make_bot(FakeDialogue(), browser=browser, api=api)
    bot.token = ""
    assert await bot._send("42", "привет") is True
    assert browser.sent == [("42", ["привет"])]
    assert api.sent == []


class NotDeliveredBrowser(FakeBrowser):
    """Окно, в котором Discord показал сообщение, но не отправил его."""

    async def send(self, channel_id: str, chunks: list[str], dedupe: bool = False) -> dict:
        from companion.channels.discord_browser import DiscordMessageNotDelivered

        raise DiscordMessageNotDelivered("Discord не доставил сообщение: аккаунт ограничен")


@pytest.mark.asyncio()
async def test_not_delivered_waits_and_does_not_lie(db):
    """Сообщение показано, но не ушло: она ждёт долго и не врёт про доставку."""
    browser = NotDeliveredBrowser()
    bot = make_bot(
        DialogueWithMemory(db, [("done", {"text": "Я здесь"})]),
        browser=browser,
    )
    bot.token = ""
    store.save_message(db, channel="discord", chat_id="discord:42", role="her", text="Я здесь")
    await bot._handle_event("MESSAGE_CREATE", incoming("привет"))
    rows = store.recent_messages(db, "discord", "discord:42", limit=5)
    meta = json.loads(rows[-1]["meta"] or "{}")
    assert meta.get("delivery") == "failed"
    assert bot.status()["restricted"] is True
    # Пока аккаунт ограничен, она не стучится снова.
    assert await bot._send("42", "ещё раз") is False
    assert browser.sent == []


def test_channel_note_tells_her_about_restriction():
    """Она знает, что её канал ограничен: иначе удивляется, что реплики пропали."""
    bot = make_bot()
    assert bot.channel_note("discord", "discord:42") == ""
    bot._restricted_until = time.time() + 3600
    note = bot.channel_note("discord", "discord:42")
    assert "не даёт" in note
    assert bot.channel_note("web", "local") == ""


@pytest.mark.asyncio()
async def test_closed_window_marks_message_as_not_delivered(db):
    """Окно закрыли посреди отправки: реплика не дошла, и панель это знает."""
    dialogue = DialogueWithMemory(db, [("done", {"text": "Я здесь"})])
    bot = make_bot(dialogue, browser=ClosedWindowBrowser(), token="")
    store.save_message(db, channel="discord", chat_id="discord:42", role="her", text="Я здесь")

    await bot._handle_event("MESSAGE_CREATE", incoming("привет"))
    rows = store.recent_messages(db, "discord", "discord:42", limit=5)
    meta = json.loads(rows[-1]["meta"] or "{}")
    assert meta.get("delivery") == "failed"


@pytest.mark.asyncio()
async def test_not_ready_window_does_not_lose_the_message(db):
    """Окно ещё не готово: реплика не дошла — и об этом известно, а не тишина."""
    dialogue = DialogueWithMemory(db, [("done", {"text": "Я здесь"})])
    browser = FakeBrowser(logged_in=False)
    bot = make_bot(dialogue, browser=browser, token="")
    store.save_message(db, channel="discord", chat_id="discord:42", role="her", text="Я здесь")

    await bot._handle_event("MESSAGE_CREATE", incoming("привет"))
    assert browser.sent == []
    rows = store.recent_messages(db, "discord", "discord:42", limit=5)
    meta = json.loads(rows[-1]["meta"] or "{}")
    assert meta.get("delivery") == "failed"
    # И реплика ждёт своего часа: окно вернётся — и она уйдёт.
    assert len(bot._pending) == 1
    assert bot._pending[0]["text"] == "Я здесь"


@pytest.mark.asyncio()
async def test_pending_message_goes_out_when_the_window_is_ready(db):
    """Окно ожило: отложенная реплика уходит, и панель перестаёт врать."""
    dialogue = DialogueWithMemory(db, [("done", {"text": "Я здесь"})])
    browser = FakeBrowser(logged_in=False)
    bot = make_bot(dialogue, browser=browser, token="")
    store.save_message(db, channel="discord", chat_id="discord:42", role="her", text="Я здесь")

    await bot._handle_event("MESSAGE_CREATE", incoming("привет"))
    assert browser.sent == []

    browser.logged_in = True
    assert await bot._retry_pending_once() is True
    assert browser.sent == [("42", ["Я здесь"])]
    assert bot._pending == []
    rows = store.recent_messages(db, "discord", "discord:42", limit=5)
    meta = json.loads(rows[-1]["meta"] or "{}")
    assert "delivery" not in meta


@pytest.mark.asyncio()
async def test_pending_message_is_not_sent_twice(db):
    """Одна и та же реплика не должна копиться в очереди и не уйти дважды."""
    dialogue = DialogueWithMemory(db, [("done", {"text": "Я здесь"})])
    bot = make_bot(dialogue, browser=FakeBrowser(logged_in=False), token="")
    store.save_message(db, channel="discord", chat_id="discord:42", role="her", text="Я здесь")

    await bot._handle_event("MESSAGE_CREATE", incoming("привет"))
    await bot._handle_event("MESSAGE_CREATE", incoming("привет ещё"))
    assert len(bot._pending) == 1


def test_closed_window_is_told_out_loud():
    """Окно закрыли — она знает, что в Discord не напишет, и говорит об этом."""
    bot = make_bot(browser=FakeBrowser())
    bot.browser.status = lambda: {"running": False, "error": "окно браузера закрыто"}
    note = bot.channel_note("discord", "discord:42")
    assert "окно" in note.lower()
    # И в панели тоже: спрашивают её там, а ответ в Discord всё равно не уйдёт.
    assert "окно" in bot.channel_note("web", "local").lower()


@pytest.mark.asyncio()
async def test_restriction_survives_restart(db):
    """После перезапуска она не должна снова ломиться в закрытый аккаунт."""
    dialogue = DialogueWithMemory(db)
    bot = make_bot(dialogue)
    await bot._restrict_until(time.time() + 3600)
    # Перезапуск сервиса: новый канал, та же база.
    fresh = make_bot(dialogue)
    fresh._restore_restriction()
    assert fresh.status()["restricted"] is True
    assert await fresh._send("42", "привет") is False


@pytest.mark.asyncio()
async def test_manual_check_ignores_the_wait():
    """Ручная проверка связи не ждёт: человек сам просит попробовать."""
    bot = make_bot()
    await bot._restrict_until(time.time() + 3600)
    assert await bot._send("42", "привет") is False
    assert await bot._send("42", "привет", force=True) is True


@pytest.mark.asyncio()
async def test_pause_between_her_messages():
    """Серия реплик подряд — это то, за что Discord метит аккаунт."""
    bot = make_bot()
    bot.min_send_interval_seconds = 0.5
    bot._last_sent_at = time.time()
    started = time.monotonic()
    await bot._wait_send_slot()
    assert time.monotonic() - started >= 0.4


@pytest.mark.asyncio()
async def test_no_pause_when_long_enough_passed():
    """Пауза не должна задерживать обычную переписку."""
    bot = make_bot()
    bot.min_send_interval_seconds = 0.5
    bot._last_sent_at = time.time() - 10
    started = time.monotonic()
    await bot._wait_send_slot()
    assert time.monotonic() - started < 0.2


# --- приём сообщений ----------------------------------------------------------


@pytest.mark.asyncio()
async def test_reply_reaches_channel():
    bot = make_bot(FakeDialogue([("done", {"text": "Я здесь"})]))
    await bot._handle_event("MESSAGE_CREATE", incoming("привет"))
    assert bot.api.sent == [("42", "Я здесь")]
    assert bot.dialogue.calls == [("discord", "discord:42", "привет")]


@pytest.mark.asyncio()
async def test_typing_indicator_is_shown():
    bot = make_bot()
    await bot._handle_event("MESSAGE_CREATE", incoming("привет"))
    assert "42" in bot.api.typed


@pytest.mark.asyncio()
async def test_error_is_sent_honestly():
    """Если модель недоступна — она говорит об этом, а не молчит."""
    bot = make_bot(
        FakeDialogue([("error", {"reason": "модель недоступна, я не смогла ответить"})])
    )
    await bot._handle_event("MESSAGE_CREATE", incoming("привет"))
    assert bot.api.sent == [("42", "модель недоступна, я не смогла ответить")]


@pytest.mark.asyncio()
async def test_bot_messages_ignored():
    dialogue = FakeDialogue()
    bot = make_bot(dialogue)
    await bot._handle_event("MESSAGE_CREATE", incoming("привет", bot=True))
    assert bot.api.sent == []
    assert dialogue.calls == []


@pytest.mark.asyncio()
async def test_own_messages_ignored():
    """Она не отвечает сама себе."""
    bot = make_bot()
    await bot.start()
    await bot._handle_event("MESSAGE_CREATE", incoming("привет", author_id="42"))
    assert bot.api.sent == []
    assert bot.dialogue.calls == []


@pytest.mark.asyncio()
async def test_strangers_are_ignored_when_list_given():
    dialogue = FakeDialogue()
    bot = make_bot(dialogue, allowed_user_ids=("7",))
    await bot._handle_event("MESSAGE_CREATE", incoming("привет", author_id="1"))
    assert bot.api.sent == []
    assert dialogue.calls == []

    await bot._handle_event("MESSAGE_CREATE", incoming("привет", author_id="7"))
    assert bot.api.sent == [("42", "Привет")]


@pytest.mark.asyncio()
async def test_stop_word_does_not_call_model():
    dialogue = FakeDialogue()
    bot = make_bot(dialogue)
    await bot._handle_event("MESSAGE_CREATE", incoming("стоп"))
    assert dialogue.calls == []
    assert bot.api.sent == [("42", "Остановилась.")]


@pytest.mark.asyncio()
async def test_stop_word_interrupts_the_running_turn():
    """«Стоп» гасит текущий ход и не ждёт тишины в канале."""
    dialogue = FakeDialogue()
    bot = make_bot(dialogue)
    bot.bundle_wait_seconds = 30.0
    await bot._handle_event("MESSAGE_CREATE", incoming("стоп"))
    # Ход остановлен сразу, без ожидания паузы перед ответом.
    assert dialogue.stops == [("discord", "discord:42")]
    assert dialogue.calls == []


# --- сообщения подряд ------------------------------------------------------------


@pytest.mark.asyncio()
async def test_messages_in_a_row_are_answered_once():
    """Несколько сообщений подряд — один ответ.

    Он пишет по частям («ты там за книгами?», «может дать твиттер-аккаунт?»).
    Ответ на каждое отдельно — это повторы и вид «она не поняла вопрос».
    """
    dialogue = FakeDialogue()
    bot = make_bot(dialogue)
    bot.bundle_wait_seconds = 0.05
    await bot._handle_event("MESSAGE_CREATE", incoming("ты там за книгами?"))
    await bot._handle_event("MESSAGE_CREATE", incoming("может дать твиттер-аккаунт?"))
    assert dialogue.calls == []  # ждём, пока он закончит писать
    await asyncio.sleep(0.3)
    assert len(dialogue.calls) == 1
    assert "ты там за книгами?" in dialogue.calls[0][2]
    assert "может дать твиттер-аккаунт?" in dialogue.calls[0][2]


@pytest.mark.asyncio()
async def test_later_message_starts_a_new_turn():
    """Ответила — и следующее сообщение снова ждёт своего ответа."""
    dialogue = FakeDialogue()
    bot = make_bot(dialogue)
    bot.bundle_wait_seconds = 0.05
    await bot._handle_event("MESSAGE_CREATE", incoming("первое"))
    await asyncio.sleep(0.3)
    await bot._handle_event("MESSAGE_CREATE", incoming("второе"))
    await asyncio.sleep(0.3)
    assert [call[2] for call in dialogue.calls] == ["первое", "второе"]


# --- личные беседы мимо окна ---------------------------------------------------


@pytest.mark.asyncio()
async def test_new_message_in_another_chat_is_noticed(db):
    """Новое в беседе, на которую окно не смотрит, — тоже доходит.

    Окно слышит одну переписку, а личных бесед больше. Поэтому она ещё и
    спрашивает у Discord, где вообще есть новое.
    """
    api = FakeApi()
    api.dm_channels_data = [{"id": "99", "last_message_id": "150"}]
    api.recent = {
        "99": [
            {
                "id": "150",
                "channel_id": "99",
                "content": "ты где вообще сейчас?",
                "author": {"id": "7", "bot": False},
            }
        ]
    }
    dialogue = DialogueWithMemory(db)
    bot = make_bot(dialogue, api=api, allowed_user_ids=("7",))
    bot.token = "test-token"
    set_kv(db, "discord:last_id:99", "100")
    await bot._check_dms()
    assert dialogue.calls == [("discord", "discord:99", "ты где вообще сейчас?")]


@pytest.mark.asyncio()
async def test_own_messages_are_not_treated_as_incoming(db):
    """Её собственные сообщения она за свои не считает."""
    api = FakeApi()
    api.dm_channels_data = [{"id": "99", "last_message_id": "150"}]
    api.recent = {
        "99": [
            {
                "id": "150",
                "channel_id": "99",
                "content": "я сама себе",
                "author": {"id": "42", "bot": False},
            }
        ]
    }
    dialogue = DialogueWithMemory(db)
    bot = make_bot(dialogue, api=api, allowed_user_ids=("7", "42"))
    bot.token = "test-token"
    bot._user_id = "42"
    set_kv(db, "discord:last_id:99", "100")
    await bot._check_dms()
    assert dialogue.calls == []


@pytest.mark.asyncio()
async def test_unread_chat_is_taken_as_history(db):
    """Беседа, которую она ещё не читала, — это просто история."""
    api = FakeApi()
    api.dm_channels_data = [{"id": "99", "last_message_id": "150"}]
    dialogue = DialogueWithMemory(db)
    bot = make_bot(dialogue, api=api)
    bot.token = "test-token"
    await bot._check_dms()
    assert dialogue.calls == []
    assert get_kv(db, "discord:last_id:99", "0") == "150"


# --- упоминания -----------------------------------------------------------------


@pytest.mark.asyncio()
async def test_mention_is_answered_with_the_context_before_it():
    """Позвали — значит ответить, и с тем, что было до тега.

    Без того, что было до тега, она не понимает, к кому вообще обратились.
    Контекст уходит отдельной строкой, а текст остаётся его собственным.
    """
    browser = FakeBrowser()
    dialogue = FakeDialogue([("done", {"text": "Слушаю"})])
    bot = make_bot(
        dialogue,
        browser=browser,
        allowed_user_names=("notzer0puck",),
        self_name="Zera",
    )
    await bot._handle_browser_message(
        browser_message(
            content="@Zera что скажешь?",
            mentioned=True,
            before=[
                {"author": "он", "content": "ты тут?"},
                {"author": "она", "content": "да, я тут"},
            ],
        )
    )
    assert len(dialogue.calls) == 1
    assert dialogue.calls[0][2] == "@Zera что скажешь?"
    note = dialogue.mentions[0]
    assert "Тебя позвали" in note
    assert "ты тут?" in note
    assert "да, я тут" in note


@pytest.mark.asyncio()
async def test_mention_from_a_server_channel_is_answered():
    """В серверном канале сообщения в чат не идут — но призыв это адрес ей."""
    browser = FakeBrowser()
    dialogue = FakeDialogue([("done", {"text": "Слушаю"})])
    bot = make_bot(
        dialogue,
        browser=browser,
        allowed_user_names=("notzer0puck",),
        self_name="Zera",
    )
    await bot._handle_browser_message(
        browser_message(
            author="кто-то ещё",
            content="@Zera вы тут?",
            channel_id="77",
            mentioned=True,
            guild="1561863508713283626",
        )
    )
    assert len(dialogue.calls) == 1
    # Ответ идёт туда же, где её позвали, — в серверный канал, а не в личку.
    assert browser.sent_to == [("1561863508713283626", "77", ["Слушаю"])]
    assert browser.sent == []


@pytest.mark.asyncio()
async def test_server_message_without_mention_stays_out_of_chat():
    """Обычное сообщение сервера в беседу не превращается."""
    browser = FakeBrowser()
    dialogue = FakeDialogue()
    bot = make_bot(
        dialogue,
        browser=browser,
        allowed_user_names=("notzer0puck",),
        self_name="Zera",
    )
    await bot._handle_browser_message(
        browser_message(
            author="кто-то ещё",
            content="просто пишут в канале",
            channel_id="77",
            guild="1561863508713283626",
        )
    )
    assert dialogue.calls == []
    assert browser.sent == []


@pytest.mark.asyncio()
async def test_own_messages_advance_the_watermark(db):
    """Свои сообщения тоже считаются прочитанными.

    Иначе опрос всё время перечитывал бы одну и ту же пачку и зря долбил
    Discord запросами.
    """
    api = FakeApi()
    api.dm_channels_data = [{"id": "99", "last_message_id": "150"}]
    api.recent = {
        "99": [
            {
                "id": "150",
                "channel_id": "99",
                "content": "я сама себе",
                "author": {"id": "42", "bot": False},
            }
        ]
    }
    dialogue = DialogueWithMemory(db)
    bot = make_bot(dialogue, api=api, allowed_user_ids=("7", "42"))
    bot.token = "test-token"
    bot._user_id = "42"
    set_kv(db, "discord:last_id:99", "148")
    await bot._check_dms()
    assert dialogue.calls == []
    assert get_kv(db, "discord:last_id:99", "0") == "150"


@pytest.mark.asyncio()
async def test_mention_in_polled_chat_carries_context(db):
    """Позвали в беседе, которую окно не показывает, — тоже услышно.

    Опрос спрашивает Discord напрямую, поэтому упоминание он видит сам.
    """
    api = FakeApi()
    api.dm_channels_data = [{"id": "99", "last_message_id": "150"}]
    api.recent = {
        "99": [
            {
                "id": "150",
                "channel_id": "99",
                "content": "<@42> ты тут?",
                "author": {"id": "7", "bot": False, "username": "он"},
            },
            {
                "id": "149",
                "channel_id": "99",
                "content": "кто-нибудь тут?",
                "author": {"id": "8", "bot": False, "username": "она"},
            },
        ]
    }
    dialogue = DialogueWithMemory(db)
    bot = make_bot(dialogue, api=api, allowed_user_ids=("7",))
    bot.token = "test-token"
    bot._user_id = "42"
    set_kv(db, "discord:last_id:99", "148")
    await bot._check_dms()
    assert len(dialogue.calls) == 1
    assert dialogue.calls[0][2] == "@Zera ты тут?"
    note = dialogue.mentions[0]
    assert "Тебя позвали" in note
    assert "кто-нибудь тут?" in note


# --- серверные каналы ----------------------------------------------------------


def fresh_stamp(minutes_ago: int = 1) -> str:
    """Метка времени сообщения: как её отдаёт Discord."""
    when = datetime.now(UTC) - timedelta(minutes=minutes_ago)
    return when.isoformat().replace("+00:00", "Z")


def old_stamp(days_ago: int = 3) -> str:
    """Метка времени давнего сообщения."""
    when = datetime.now(UTC) - timedelta(days=days_ago)
    return when.isoformat().replace("+00:00", "Z")


def guild_api() -> FakeApi:
    """REST-заглушка с одним сервером и одним каналом в нём."""
    api = FakeApi()
    api.guilds_data = [{"id": "g1", "name": "Сервер"}]
    api.guild_channels_data = {
        "g1": [{"id": "c1", "guild_id": "g1", "name": "основной", "last_message_id": "150"}]
    }
    return api


@pytest.mark.asyncio()
async def test_mention_in_guild_channel_is_answered_there(db):
    """Позвали на сервере — отвечает там же, а не в личку.

    Серверные сообщения в беседу не идут, но призыв — это адрес ей, и ответ
    должен уйти туда, откуда позвали.
    """
    api = guild_api()
    api.recent = {
        "c1": [
            {
                "id": "150",
                "channel_id": "c1",
                "content": "<@42> ты тут?",
                "author": {"id": "9", "bot": False, "username": "кто-то"},
            }
        ]
    }
    browser = FakeBrowser()
    dialogue = DialogueWithMemory(db)
    bot = make_bot(dialogue, api=api, browser=browser, allowed_user_ids=("7",))
    bot.token = "test-token"
    bot._user_id = "42"
    set_kv(db, "discord:last_id:c1", "149")
    await bot._check_guilds()
    assert len(dialogue.calls) == 1
    assert dialogue.calls[0][2] == "@Zera ты тут?"
    # Ответ уходит в серверный канал, а не в личку.
    assert browser.sent_to == [("g1", "c1", ["Привет"])]
    assert browser.sent == []


@pytest.mark.asyncio()
async def test_picture_above_the_mention_reaches_her(db, monkeypatch):
    """Картинка выше призыва — тоже к ней.

    В серверном канале картинка и призыв — разные сообщения: «посмотри
    картинку» без самой картинки она разглядеть не могла, только гадала по
    слову «вложение».
    """

    async def fake_describe(router, items, **kwargs):  # noqa: ANN001, ANN202
        return [fake_picture()]

    monkeypatch.setattr("companion.channels.discord.describe_attachments", fake_describe)
    api = guild_api()
    api.recent = {
        "c1": [
            {
                "id": "149",
                "channel_id": "c1",
                "content": "",
                "author": {"id": "9", "bot": False, "username": "кто-то"},
                "attachments": [
                    {
                        "url": "https://cdn.discordapp.com/attachments/42/77/image.png",
                        "filename": "image.png",
                        "content_type": "image/png",
                    }
                ],
            },
            {
                "id": "150",
                "channel_id": "c1",
                "content": "<@42> посмотри картинку",
                "author": {"id": "9", "bot": False, "username": "кто-то"},
            },
        ]
    }
    dialogue = DialogueWithMemory(db)
    bot = make_bot(dialogue, api=api, browser=FakeBrowser(), allowed_user_ids=("7",))
    bot.token = "test-token"
    bot._user_id = "42"
    set_kv(db, "discord:last_id:c1", "148")
    await bot._check_guilds()

    assert len(dialogue.calls) == 1
    picture = dialogue.pictures[0]
    assert picture is not None, "картинка выше призыва должна дойти до неё"
    assert picture["data"], "она должна увидеть картинку своими глазами"


@pytest.mark.asyncio()
async def test_plain_guild_message_stays_out_of_chat(db):
    """Обычная болтовня в серверном канале в беседу не превращается."""
    api = guild_api()
    api.recent = {
        "c1": [
            {
                "id": "150",
                "channel_id": "c1",
                "content": "кто-нибудь тут?",
                "author": {"id": "9", "bot": False, "username": "кто-то"},
            }
        ]
    }
    dialogue = DialogueWithMemory(db)
    bot = make_bot(dialogue, api=api, allowed_user_ids=("7",))
    bot.token = "test-token"
    bot._user_id = "42"
    set_kv(db, "discord:last_id:c1", "149")
    await bot._check_guilds()
    assert dialogue.calls == []
    # Но прочитанным оно считается: второй раз перебирать не надо.
    assert get_kv(db, "discord:last_id:c1", "0") == "150"


@pytest.mark.asyncio()
async def test_guild_channel_seen_first_time_is_only_history(db):
    """Канал, который она видит впервые, — это история, а не призыв.

    Иначе она отвечала бы на всё, что в сервере было написано за недели.
    """
    api = guild_api()
    api.recent = {
        "c1": [
            {
                "id": "150",
                "channel_id": "c1",
                "content": "<@42> ты тут?",
                "author": {"id": "9", "bot": False, "username": "кто-то"},
            }
        ]
    }
    dialogue = DialogueWithMemory(db)
    bot = make_bot(dialogue, api=api, allowed_user_ids=("7",))
    bot.token = "test-token"
    bot._user_id = "42"
    await bot._check_guilds()
    assert dialogue.calls == []
    assert get_kv(db, "discord:last_id:c1", "0") == "150"


@pytest.mark.asyncio()
async def test_fresh_mention_in_new_guild_channel_is_answered(db):
    """Позвали только что — это уже к ней, даже если канал она видит впервые.

    Иначе призыв, случившийся, пока она была не в сети, потерялся бы.
    """
    api = guild_api()
    api.recent = {
        "c1": [
            {
                "id": "150",
                "channel_id": "c1",
                "content": "<@42> ты тут?",
                "timestamp": fresh_stamp(),
                "author": {"id": "9", "bot": False, "username": "кто-то"},
            }
        ]
    }
    dialogue = DialogueWithMemory(db)
    bot = make_bot(dialogue, api=api, allowed_user_ids=("7",))
    bot.token = "test-token"
    bot._user_id = "42"
    await bot._check_guilds()
    assert len(dialogue.calls) == 1
    assert dialogue.calls[0][2] == "@Zera ты тут?"


@pytest.mark.asyncio()
async def test_old_mention_in_new_guild_channel_is_history(db):
    """Старый призыв — это история: на него не отвечают."""
    api = guild_api()
    api.recent = {
        "c1": [
            {
                "id": "150",
                "channel_id": "c1",
                "content": "<@42> ты тут?",
                "timestamp": old_stamp(),
                "author": {"id": "9", "bot": False, "username": "кто-то"},
            }
        ]
    }
    dialogue = DialogueWithMemory(db)
    bot = make_bot(dialogue, api=api, allowed_user_ids=("7",))
    bot.token = "test-token"
    bot._user_id = "42"
    await bot._check_guilds()
    assert dialogue.calls == []


@pytest.mark.asyncio()
async def test_read_above_in_guild_channel_opens_that_channel(db):
    """Читать выше в серверном канале — там, а не в личной переписке."""
    browser = FakeBrowser()
    bot = make_bot(FakeDialogue(), browser=browser, self_name="Zera")
    bot._channel_guild["77"] = "g1"
    bot._mention_channel = "77"
    await bot.read_above(limit=5)
    assert browser.above_reads == [(5, "77")]
    assert browser.above_guilds == ["g1"]


@pytest.mark.asyncio()
async def test_read_above_looks_in_the_chat_where_she_was_called():
    """Читать выше надо там, где позвали: в другой беседе переписки нет."""
    browser = FakeBrowser()
    bot = make_bot(FakeDialogue(), browser=browser, self_name="Zera")
    await bot._handle_browser_message(
        browser_message(content="@Zera", channel_id="77", mentioned=True)
    )
    result = await bot.read_above(limit=5)
    assert result["ok"] is True
    assert browser.above_reads == [(5, "77")]
    assert result["messages"] == [{"author": "он", "text": "то, что было выше"}]


@pytest.mark.asyncio()
async def test_window_is_told_who_to_notice():
    """Окно должно знать, кого замечать: по id и по имени."""
    browser = FakeBrowser()
    bot = make_bot(FakeDialogue(), browser=browser, self_name="Zera")
    bot._user_id = "1561779228293333156"
    bot._username = "whoeveritmightbehmmm"
    await bot._refresh_mentions()
    assert browser.mention_ids == ["1561779228293333156"]
    assert "Zera" in browser.mention_names
    assert "whoeveritmightbehmmm" in browser.mention_names


def test_mention_is_recognised_by_id_and_by_name():
    """Упоминание — это «@Имя» или «<@id>», а не любое слово с буквой @."""
    bot = make_bot(self_name="Zera")
    bot._user_id = "1561779228293333156"
    assert bot._is_mention("<@1561779228293333156> привет")
    assert bot._is_mention("<@!1561779228293333156> привет")
    assert bot._is_mention("@Zera привет")
    assert bot._is_mention("@zera")
    assert not bot._is_mention("@Zeratov привет")
    assert not bot._is_mention("просто текст")


def test_mention_reads_like_a_person_wrote_it():
    """Тег для модели — это «@Zera», а не «<@1561779228293333156>»."""
    bot = make_bot(self_name="Zera")
    bot._user_id = "1561779228293333156"
    assert bot._readable("<@1561779228293333156> ты тут?") == "@Zera ты тут?"
    assert bot._readable("<@!1561779228293333156>") == "@Zera"
    assert bot._readable("просто текст") == "просто текст"


# --- куда она пишет первой ------------------------------------------------------


@pytest.mark.asyncio()
async def test_initiative_target_follows_last_chat():
    bot = make_bot()
    assert bot.initiative_target() is None
    await bot._handle_event("MESSAGE_CREATE", incoming("привет"))
    assert bot.initiative_target() == ("discord", "discord:42")


@pytest.mark.asyncio()
async def test_initiative_target_forgets_old_chat():
    bot = make_bot()
    bot._last_chat = ("42", time.time() - 10 * 3600)
    assert bot.initiative_target() is None


# --- подтверждения ------------------------------------------------------------


@pytest.mark.asyncio()
async def test_there_are_no_approval_buttons():
    """Кнопок подтверждения нет: разрешение дают его слова."""
    events = [
        (
            "tool_result",
            {
                "tool": "fs.write",
                "args": {"path": "C:/tmp/a.txt"},
                "result": {"ok": False, "reason": "«fs.write» — только если он сам попросит"},
            },
        ),
        ("done", {"text": "…"}),
    ]
    bot = make_bot(FakeDialogue(events))
    await bot._handle_event("MESSAGE_CREATE", incoming("запиши файл"))
    assert bot.api.sent == [("42", "…")]
    assert not hasattr(bot, "_ask_approval")
    assert not hasattr(bot, "_approvals")


# --- запуск -------------------------------------------------------------------


@pytest.mark.asyncio()
async def test_start_logs_in_and_opens_gateway():
    """Шлюз по умолчанию выключен: входящие она берёт из окна."""
    connection = FakeConnection()
    bot = make_bot(connection=connection)
    bot.use_gateway = True
    await bot.start()
    assert connection.started is True
    assert bot._user_id == "42"


@pytest.mark.asyncio()
async def test_without_the_gateway_the_window_carries_the_incoming():
    """Без шлюза канал всё равно живой: сообщения приходят из окна."""
    connection = FakeConnection()
    bot = make_bot(connection=connection)
    bot.use_gateway = False
    await bot.start()
    assert connection.started is False


@pytest.mark.asyncio()
async def test_start_survives_bad_token():
    connection = FakeConnection()
    bot = make_bot(api=FakeApi(fail_login=True), connection=connection)
    await bot.start()
    assert connection.started is False


@pytest.mark.asyncio()
async def test_stop_closes_gateway_and_api():
    connection = FakeConnection()
    api = FakeApi()
    bot = make_bot(api=api, connection=connection)
    await bot.start()
    await bot.stop()
    assert connection.stopped is True
    assert api.closed is True
