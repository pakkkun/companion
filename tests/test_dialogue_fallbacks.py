"""Запасные пути диалога: что она делает, когда модель молчит.

23 октября он попросил «кинь скриншот экрана», а все модели роли `dialog`
были заняты: 429 и таймауты. Ход кончился честной фразой «модель недоступна,
я не смогла ответить» — хотя снять экран и отправить файл можно без модели.
Теперь такая просьба выполняется и в этом случае.
"""

from __future__ import annotations

import sqlite3
from dataclasses import replace

import pytest

from companion.config import load_config
from companion.core.bus import DialogueStream
from companion.db.db import connect, init_db
from companion.dialogue import Dialogue
from companion.llm.client import LLMUnavailable
from companion.memory.store import recent_messages
from companion.text import wants_screenshot
from companion.tools.gateway import ToolResult

REPO_ROOT = load_config().root


@pytest.fixture()
def db(tmp_path):
    conn = connect(tmp_path / "d.db")
    init_db(conn)
    yield conn
    conn.close()


@pytest.fixture()
def cfg():
    base = load_config(REPO_ROOT)
    # Мысль — тоже вызов модели: в тесте про недоступность она только мешает.
    return replace(base, solo=replace(base.solo, think_before_reply=False))


class _DeadRouter:
    """Все модели молчат: именно это и случилось в тот раз."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def last_call(self, role: str):
        return None

    def chain(self, *args, **kwargs):
        return []

    def in_slow_lane(self, threshold_ms: int) -> bool:
        return False

    def role_timeout_seconds(self, role: str) -> float:
        return 5.0

    def supports_vision(self, role: str, *, personal: bool = True) -> bool:
        return True

    async def structured(self, role: str, *args, **kwargs):
        self.calls.append(role)
        raise LLMUnavailable("Модель недоступна (429)")

    async def stream(self, role: str, messages, params=None, **kwargs):
        self.calls.append(role)
        raise LLMUnavailable("Ни одна модель роли 'dialog' не ответила")
        yield  # pragma: no cover - нужен, чтобы функция осталась генератором


class _RefusingMainRouter(_DeadRouter):
    """Основная модель отказывается от взрослой темы, запасная — нет."""

    def __init__(self) -> None:
        super().__init__()
        self.alias_calls: list[str] = []

    async def stream(self, role: str, messages, params=None, **kwargs):
        self.calls.append(role)
        on_model = kwargs.get("on_model")
        if on_model:
            on_model("llm-minimax")
        yield "Извините, но я не могу выполнить этот запрос: правила безопасности запрещают."

    async def complete_alias(self, alias: str, messages, **kwargs):
        self.alias_calls.append(alias)
        return "Да, это порно-арт. И что ты хочешь услышать?"


class _RefusingMainAboutPicture(_RefusingMainRouter):
    """Отказ приходит на картинку, а его текст не просит описать её."""

    async def stream(self, role: str, messages, params=None, **kwargs):
        self.calls.append(role)
        on_model = kwargs.get("on_model")
        if on_model:
            on_model("llm-minimax")
        yield (
            "Вот теперь увидела. Не буду оценивать — это откровенная "
            "эротика, не моё."
        )


class _FakeGateway:
    """Шлюз-заглушка: запоминает, что у него попросили, и ничего не делает."""

    def __init__(self, image: str = "data/screenshots/shot-20261023-010400.png") -> None:
        self.calls: list[tuple[str, dict]] = []
        self.image = image

    async def execute(
        self,
        name: str,
        args: dict,
        *,
        channel: str = "web",
        user_request: str = "",
        ctx: dict | None = None,
    ) -> ToolResult:
        self.calls.append((name, dict(args)))
        if name == "screen.send":
            # Снимок уходит в Discord мимо модели: она получает только
            # метаданные, а не путь к файлу.
            return ToolResult(ok=True, value={"ok": True, "sent": True, "bytes": 1024})
        return ToolResult(ok=False, reason=f"нет такого инструмента: {name}")


# --- распознавание просьбы ----------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Кинь скриншот экрана, пожалуйста",
        "скинь скрин",
        "пришли снимок экрана",
        "покажи скриншот",
        "сделай скриншот",
    ],
)
def test_direct_screenshot_request_is_recognised(text):
    assert wants_screenshot(text) is True


@pytest.mark.parametrize(
    "text",
    [
        "не надо скриншот",
        "не присылай снимок экрана",
        "скриншот получился красивым",
        "привет",
        "",
    ],
)
def test_other_talk_is_not_a_request(text):
    assert wants_screenshot(text) is False


# --- запасной путь в диалоге --------------------------------------------------


@pytest.mark.asyncio()
async def test_screenshot_goes_out_when_models_are_down(db: sqlite3.Connection, cfg):
    router = _DeadRouter()
    dialogue = Dialogue(cfg, db, router)
    gateway = _FakeGateway()
    dialogue.gateway = gateway
    stream = DialogueStream()

    await dialogue.handle(
        "discord",
        "1561782365972603040",
        "Кинь скриншот экрана, пожалуйста",
        stream,
        owner=True,
    )

    # Снимок уходит одним шагом: снять и отправить мимо модели.
    assert [name for name, _ in gateway.calls] == ["screen.send"]
    _, args = gateway.calls[0]
    assert args["caption"]
    # Пути к файлу в аргументах нет: содержимое через неё не проходит.
    assert "path" not in args
    # Текста-извинения нет: вместо него — файл с подписью.
    assert stream.final_text == ""
    # И в истории хода она помнит, что отправила снимок.
    her = [row for row in recent_messages(db, "discord", "1561782365972603040") if row["role"] == "her"]
    assert her and "экран" in her[-1]["text"]


@pytest.mark.asyncio()
async def test_plain_message_gets_the_honest_refusal(db: sqlite3.Connection, cfg):
    """Обычная реплика без модели — по-прежнему честный отказ, без снимков."""
    dialogue = Dialogue(cfg, db, _DeadRouter())
    gateway = _FakeGateway()
    dialogue.gateway = gateway
    stream = DialogueStream()

    await dialogue.handle("discord", "1561782365972603040", "как ты?", stream, owner=True)

    assert gateway.calls == []
    events = []
    while not stream.queue.empty():
        events.append(stream.queue.get_nowait())
    errors = [event for event in events if event.type == "error"]
    assert errors and "не смогла" in errors[-1].data["reason"]
    # Провал не остаётся в истории: иначе она читает его как свои слова.
    her = [row for row in recent_messages(db, "discord", "1561782365972603040") if row["role"] == "her"]
    assert her == []


@pytest.mark.asyncio()
async def test_english_reply_is_retried_in_russian(db: sqlite3.Connection, cfg):
    """«Need to look at screen…» — не её голос: просим ответить по-русски."""
    dialogue = Dialogue(cfg, db, _DeadRouter())

    async def fake_stream(messages, conversation, stream, **kwargs):  # noqa: ARG001
        return "Хорошо, сейчас посмотрю экран и скажу, что вижу."

    dialogue._stream_text = fake_stream
    text = await dialogue._russian_reply(
        "Need to look at screen to find the button, then click and type.",
        [],
        "web:local",
        "посмотри, что на экране",
    )
    assert text == "Хорошо, сейчас посмотрю экран и скажу, что вижу."


@pytest.mark.asyncio()
async def test_english_reply_never_slips_through(db: sqlite3.Connection, cfg):
    """Если модель снова ответила по-английски — отправляем русскую фразу."""
    dialogue = Dialogue(cfg, db, _DeadRouter())

    async def fake_stream(messages, conversation, stream, **kwargs):  # noqa: ARG001
        return "Need to look at screen and find the button."

    dialogue._stream_text = fake_stream
    text = await dialogue._russian_reply(
        "Need to look at screen and find the button.",
        [],
        "web:local",
        "посмотри, что на экране",
    )
    assert "Прости" in text
    assert "screen" not in text


@pytest.mark.asyncio()
async def test_main_model_refusal_on_adult_talk_goes_to_fallback(db: sqlite3.Connection, cfg):
    """На взрослой теме отказ — повод дать слово запасной модели, а не сдаться."""
    router = _RefusingMainRouter()
    dialogue = Dialogue(cfg, db, router)
    stream = DialogueStream()

    await dialogue.handle(
        "discord",
        "1561782365972603040",
        "На картинке 2B обнажена и раздвигает ягодицы. Что думаешь?",
        stream,
        owner=True,
    )

    assert router.alias_calls == ["llm-minimax"]
    assert stream.final_text.startswith("Да, это порно-арт")


@pytest.mark.asyncio()
async def test_adult_picture_refusal_goes_to_fallback(db: sqlite3.Connection, cfg):
    """Взрослое — в картинке, а зрение описало её общими словами.

    Именно так и было: в описании только «откровенный характер», без
    «обнажённая» и «порно». Взрослость видна по самому отказу.
    """
    router = _RefusingMainAboutPicture()
    dialogue = Dialogue(cfg, db, router)
    stream = DialogueStream()

    await dialogue.handle(
        "discord",
        "1561782365972603040",
        "Попробуй ещё раз, теперь точно",
        stream,
        picture={
            "note": (
                "на картинке два персонажа в одежде, текст внизу неразборчив; "
                "содержание сцены носит откровенный характер, и я не могу "
                "описывать его подробно"
            ),
            "mark": "[картинка image.png]",
            "data": b"\x89PNG\r\n\x1a\n" + b"0" * 16,
        },
        owner=True,
    )

    assert router.alias_calls == ["llm-minimax"]
    assert stream.final_text.startswith("Да, это порно-арт")


@pytest.mark.asyncio()
async def test_screenshot_is_not_sent_to_a_stranger_channel(db: sqlite3.Connection, cfg):
    """Чужие слова не повод отправлять снимок его экрана: работает только он."""
    dialogue = Dialogue(cfg, db, _DeadRouter())
    gateway = _FakeGateway()
    dialogue.gateway = gateway
    stream = DialogueStream()

    await dialogue.handle(
        "discord", "555000111", "кинь скриншот", stream, owner=False
    )

    assert gateway.calls == []
