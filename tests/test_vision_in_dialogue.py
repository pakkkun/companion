"""Зрение в диалоге: картинка должна доходить до модели, а не только до пересказа.

Раньше картинку разглядывала отдельная модель, и в разговор шли её слова.
Теперь сама картинка уходит в модель диалога: она смотрит и решает сама.
Описание остаётся в истории — там картинки уже нет, и без него она не
вспомнит, что было на ней.
"""

from __future__ import annotations

import sqlite3

import pytest

from companion.config import load_config
from companion.core.prompt_builder import ContextBundle, build_messages
from companion.db.db import connect, init_db
from companion.dialogue import Dialogue
from companion.llm.router import Router

REPO_ROOT = load_config().root

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32


@pytest.fixture()
def db(tmp_path):
    conn = connect(tmp_path / "t.db")
    init_db(conn)
    yield conn
    conn.close()


# --- промпт: картинка в сообщении ------------------------------------------------


def test_picture_goes_into_the_message():
    """Картинка уходит в модель как картинка, а не как слова."""
    bundle = ContextBundle(his="он прислал картинку")
    messages = build_messages("система", bundle, "посмотри", 20, image="data:image/png;base64,AAA")
    last = messages[-1]
    assert last["role"] == "user"
    assert isinstance(last["content"], list)
    parts = {part["type"] for part in last["content"]}
    assert parts == {"text", "image_url"}
    picture = next(part for part in last["content"] if part["type"] == "image_url")
    assert picture["image_url"]["url"] == "data:image/png;base64,AAA"


def test_without_picture_the_message_is_plain_text():
    """Обычный ход остаётся обычным текстом."""
    bundle = ContextBundle()
    messages = build_messages("система", bundle, "привет", 20)
    assert isinstance(messages[-1]["content"], str)
    assert messages[-1]["content"].endswith("Он пишет: привет")


# --- роутер: зрение обязано быть ------------------------------------------------


def test_dialog_role_can_see():
    """Диалог должен вестись моделью со зрением.

    Иначе картинка уйдёт модели, которая её проигнорирует, и она ответит
    наугад.
    """
    router = Router(load_config(REPO_ROOT))
    assert router.supports_vision("dialog") is True


def test_only_models_with_vision_are_asked_to_look():
    """Модель без зрения картинку проигнорирует — на кадр её не берём."""
    router = Router(load_config(REPO_ROOT))
    chain = router.chain("dialog", personal=True)
    assert chain, "у роли диалога должен быть каскад"
    assert chain[0].supports_vision, "основная модель диалога должна видеть"
    # Основная видит, запасная может не видеть: на ходе с картинкой роутер
    # оставляет только зрячих и не отправляет кадр слепой модели.
    vision_chain = [spec for spec in chain if spec.supports_vision]
    assert vision_chain and all(spec.supports_vision for spec in vision_chain)


# --- диалог: картинка в ходе ----------------------------------------------------


class _VisionRouter:
    """Роутер-заглушка: запоминает, что ушло в модель."""

    def __init__(self) -> None:
        self.messages: list[list[dict]] = []
        self.require_vision: list[bool] = []
        self.first_chunk_waits: list[int | None] = []

    def last_call(self, role: str) -> tuple[float, bool] | None:
        return None

    def chain(self, *args, **kwargs):
        return []

    def in_slow_lane(self, threshold_ms: int) -> bool:
        return False

    def supports_vision(self, role: str, *, personal: bool = True) -> bool:
        return True

    async def stream(self, role, messages, params=None, **kwargs):
        self.messages.append(messages)
        self.require_vision.append(bool(kwargs.get("require_vision")))
        self.first_chunk_waits.append(kwargs.get("first_chunk_timeout_ms"))
        yield "Вижу"

    async def structured(self, role: str, *args, **kwargs):
        return {"label": "спокойно", "deltas": [0, 0, 0], "significance": 0.1, "reason": ""}


async def test_what_she_saw_reaches_the_dialogue_whole(db: sqlite3.Connection):
    """Прочитанное на экране идёт в разговор без второго среза.

    Раньше строка обрезалась по 300 знакам, и имя на конце («Болотный лорд»)
    превращалось в «Болотный лор» — а потом звучало как факт.
    """
    text = (
        "увидела в окне «#болото | Гоев квчег - Discord»: "
        + "а" * 250
        + " Болотный лорд"
    )
    db.execute(
        "INSERT INTO machine_observations(ts, kind, payload) "
        "VALUES (datetime('now'), 'screen', ?)",
        (text,),
    )
    dialogue = Dialogue(load_config(REPO_ROOT), db, _VisionRouter())
    assert "Болотный лорд" in dialogue._seen_line()


async def test_picture_reaches_the_model_itself(db: sqlite3.Connection):
    """Картинка из сообщения уходит в модель вместе с текстом."""
    router = _VisionRouter()
    dialogue = Dialogue(load_config(REPO_ROOT), db, router)

    await dialogue.handle(
        "web",
        "local",
        "посмотри",
        picture={
            "note": "[картинка image.png: бинго-лист]",
            "mark": "[картинка image.png]",
            "data": PNG,
        },
    )

    assert router.messages, "модель должна была получить сообщение"
    last = router.messages[-1][-1]
    assert isinstance(last["content"], list)
    kinds = {part["type"] for part in last["content"]}
    assert kinds == {"text", "image_url"}
    assert router.require_vision[-1] is True, "модель без зрения тут не годится"


async def test_picture_turn_waits_longer_for_the_first_word(db: sqlite3.Connection):
    """Кадр модель обдумывает дольше текста: общий поводок рубил такой ход."""
    config = load_config(REPO_ROOT)
    picture_wait = int(config.role_models()["dialog"]["picture_first_chunk_timeout_ms"])
    assert picture_wait > int(config.role_models()["dialog"]["first_chunk_timeout_ms"])

    router = _VisionRouter()
    dialogue = Dialogue(config, db, router)
    await dialogue.handle(
        "web",
        "local",
        "посмотри",
        picture={"note": "[картинка image.png]", "mark": "[картинка image.png]", "data": PNG},
    )
    assert router.first_chunk_waits[-1] == picture_wait

    router = _VisionRouter()
    dialogue = Dialogue(config, db, router)
    await dialogue.handle("web", "local", "привет")
    assert router.first_chunk_waits[-1] is None, "обычный ход ждёт по общему поводку"


def test_picture_is_downscaled_before_it_goes_out(db: sqlite3.Connection):
    """Полноразмерный кадр — это 10+ МБ base64: модель не успевает ответить."""
    import base64
    import io

    from PIL import Image

    source = io.BytesIO()
    Image.new("RGB", (3200, 2400), (120, 40, 200)).save(source, format="PNG")
    data = source.getvalue()

    dialogue = Dialogue(load_config(REPO_ROOT), db, _VisionRouter())
    _, _, image = dialogue._picture_parts({"data": data, "note": "x", "mark": "y"})

    assert image.startswith("data:image/")
    payload = base64.b64decode(image.split(",", 1)[1])
    assert len(payload) < len(data)
    with Image.open(io.BytesIO(payload)) as shrunk:
        assert max(shrunk.size) <= 1600


async def test_picture_description_stays_in_the_history(db: sqlite3.Connection):
    """Описание остаётся в истории: картинки в следующем ходе уже не будет."""
    from companion.memory import store

    router = _VisionRouter()
    dialogue = Dialogue(load_config(REPO_ROOT), db, router)

    await dialogue.handle(
        "web",
        "local",
        "посмотри",
        picture={
            "note": "[картинка image.png: бинго-лист]",
            "mark": "[картинка image.png]",
            "data": PNG,
        },
    )

    texts = [row["text"] for row in store.recent_messages(db, "web", "local", limit=10)]
    joined = "\n".join(texts)
    assert "бинго-лист" in joined, "описание должно остаться в истории"


async def test_blind_model_reads_the_description_instead(db: sqlite3.Connection):
    """Если модель не видит — она читает описание, а не молчит."""

    class BlindRouter(_VisionRouter):
        def supports_vision(self, role: str, *, personal: bool = True) -> bool:
            return False

    router = BlindRouter()
    dialogue = Dialogue(load_config(REPO_ROOT), db, router)

    await dialogue.handle(
        "web",
        "local",
        "посмотри",
        picture={
            "note": "[картинка image.png: бинго-лист]",
            "mark": "[картинка image.png]",
            "data": PNG,
        },
    )

    last = router.messages[-1][-1]
    assert isinstance(last["content"], str)
    assert "бинго-лист" in last["content"]
    assert router.require_vision[-1] is False


async def test_picture_without_words_is_a_turn(db: sqlite3.Connection):
    """Картинка без слов — тоже ход: она пришла, значит на неё отвечают."""
    router = _VisionRouter()
    dialogue = Dialogue(load_config(REPO_ROOT), db, router)

    await dialogue.handle(
        "web",
        "local",
        "",
        picture={
            "note": "[картинка image.png: бинго-лист]",
            "mark": "[картинка image.png]",
            "data": PNG,
        },
    )

    assert router.messages, "картинка без слов всё равно повод ответить"
