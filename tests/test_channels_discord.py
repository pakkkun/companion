"""Discord-канал: та же личность, другая доставка.

Канал не должен менять её: тот же диалог, та же память. Проверяем, что
реплика доехала, чужого не слушаем, а подтверждение спрашивается честно.
"""

from __future__ import annotations

import json
import time

import httpx
import pytest

from companion.channels.discord import DiscordCompanion, split_message, tool_phrase
from companion.channels.discord_api import (
    DiscordApi,
    DiscordApiError,
    DiscordCaptchaRequired,
    DiscordPrivateMessagesRestricted,
)
from companion.config import load_config
from companion.core.bus import DialogueStream
from companion.db.db import connect, init_db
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

    async def handle(self, channel: str, chat_id: str, text: str) -> DialogueStream:
        self.calls.append((channel, chat_id, text))
        stream = DialogueStream()
        for kind, data in self.events:
            await stream.emit(kind, **data)
        return stream


class FakeBrowser:
    """Окно браузера-заглушка: видно, что она туда отправила."""

    def __init__(self, logged_in: bool = True) -> None:
        self.logged_in = logged_in
        self.sent: list[tuple[str, list[str]]] = []
        self.opened: list[str] = []
        self.typing: list[str] = []

    async def start(self) -> bool:
        return True

    async def close(self) -> None:
        return None

    async def token(self) -> str:
        return ""

    async def check_login(self) -> bool:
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

    async def show_typing(self, channel_id: str) -> bool:
        self.typing.append(channel_id)
        return True

    async def send(self, channel_id: str, chunks: list[str]) -> dict:
        self.sent.append((channel_id, list(chunks)))
        return {"id": "9001", "chunks": list(chunks)}

    def status(self) -> dict:
        return {"running": True, "logged_in": self.logged_in}


class ClosedWindowBrowser(FakeBrowser):
    """Окно закрыли посреди отправки: страницы больше нет."""

    async def send(self, channel_id: str, chunks: list[str]) -> dict:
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


def test_tool_phrase_is_human():
    assert tool_phrase("fs.write") == "записать файл"
    assert tool_phrase("что-то неизвестное") == "что-то неизвестное"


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
) -> dict:
    """Сообщение, прочитанное из окна: там видно имя, а не id."""
    return {
        "id": message_id,
        "channel_id": channel_id,
        "author": author,
        "content": content,
        "ts": "2026-10-19T20:00:00.000Z",
    }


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
    bot._remember_id("42", "1561790000000000009")
    assert bot._already_seen("42", "1561790000000000008")
    assert not bot._already_seen("42", "1561790000000000010")
    assert not bot._already_seen("43", "1561790000000000008")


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

    async def send(self, channel_id: str, chunks: list[str]) -> dict:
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
    bot._restrict_until(time.time() + 3600)
    # Перезапуск сервиса: новый канал, та же база.
    fresh = make_bot(dialogue)
    fresh._restore_restriction()
    assert fresh.status()["restricted"] is True
    assert await fresh._send("42", "привет") is False


@pytest.mark.asyncio()
async def test_manual_check_ignores_the_wait():
    """Ручная проверка связи не ждёт: человек сам просит попробовать."""
    bot = make_bot()
    bot._restrict_until(time.time() + 3600)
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
async def test_approval_is_asked():
    events = [
        (
            "tool_result",
            {
                "tool": "fs.write",
                "args": {"path": "C:/tmp/a.txt"},
                "result": {"ok": False, "needs_approval": True, "approval_id": 12},
            },
        ),
        ("done", {"text": "…"}),
    ]
    bot = make_bot(FakeDialogue(events))
    await bot._handle_event("MESSAGE_CREATE", incoming("запиши файл"))
    assert "подтверждение" in bot.api.sent[0][1]
    assert "записать файл" in bot.api.sent[0][1]
    assert "нужно твоё подтверждение" in bot.api.sent[1][1].lower()
    assert bot._approvals == {"1000": 12}


@pytest.mark.asyncio()
async def test_reaction_resolves_approval():
    class FakeTools:
        def __init__(self) -> None:
            self.resolved: list[tuple[int, bool]] = []

        def resolve_approval(self, approval_id: int, approved: bool) -> None:
            self.resolved.append((approval_id, approved))

    tools = FakeTools()
    bot = make_bot(tools=tools)
    bot._approvals["1000"] = 12
    await bot._handle_event(
        "MESSAGE_REACTION_ADD",
        {"message_id": "1000", "channel_id": "42", "user_id": "7", "emoji": {"name": "✅"}},
    )
    assert tools.resolved == [(12, True)]
    assert bot._approvals == {}
    assert bot.api.sent == [("42", "Принято.")]


# --- запуск -------------------------------------------------------------------


@pytest.mark.asyncio()
async def test_start_logs_in_and_opens_gateway():
    connection = FakeConnection()
    bot = make_bot(connection=connection)
    await bot.start()
    assert connection.started is True
    assert bot._user_id == "42"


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
