"""Одиночный чат: её собственные мысли.

Проверяем то, что важно: мысль не выдумывается при отказе модели, решение
«промолчать» не действует на главного собеседника, а снимок экрана берётся
только если это разрешено политикой.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import replace

import pytest

from companion.config import load_config
from companion.db.db import connect, init_db
from companion.dialogue import Dialogue
from companion.solo import (
    VERDICT_ANSWER,
    VERDICT_SKIP,
    SoloChat,
    last_thought,
    recent_thoughts,
    save_thought,
    screenshot_allowed,
    thought_texts,
)
from companion.tools.builtin import register_all
from companion.tools.registry import Registry

REPO_ROOT = load_config().root


@pytest.fixture()
def db(tmp_path):
    conn = connect(tmp_path / "s.db")
    init_db(conn)
    yield conn
    conn.close()


@pytest.fixture()
def cfg():
    return load_config(REPO_ROOT)


class FakeRouter:
    """Роутер, который отвечает заранее придуманной мыслью."""

    def __init__(self, payload: dict | None = None) -> None:
        self.payload = payload or {
            "thought": "он снова не спит. наверное, опять залип в свою работу",
            "verdict": VERDICT_ANSWER,
            "place": "в личку, когда он отвлечётся",
        }
        self.calls: list[str] = []

    async def structured(self, role: str, messages, schema=None, params=None):
        self.calls.append(role)
        return dict(self.payload)


class BrokenRouter:
    async def structured(self, role: str, messages, schema=None, params=None):
        raise RuntimeError("квота кончилась")


async def test_she_names_the_topic_of_her_own_thought(db, cfg):
    """Тему мысли выбирает она: в панели видно, над чем она думает."""
    chat = SoloChat(cfg, db, FakeRouter({"thought": "хочу нарисовать закат", "verdict": "skip", "place": "", "topic": "свой холст"}))
    result = await chat.think(topic="", context="её проекты: холст")
    assert result["ok"] is True
    assert result["topic"] == "свой холст"
    stored = recent_thoughts(db)
    assert stored[0]["topic"] == "свой холст"


async def test_the_prompt_asks_her_to_choose_the_topic(db, cfg):
    """Темы нет — значит, выбирает она, а не зашитая строка про него."""
    chat = SoloChat(cfg, db, FakeRouter())
    prompt = chat._think_prompt("", "её проекты: холст")
    assert "Выбери сама" in prompt
    assert "Подумать о нём" not in prompt
    # С заданной темой — просто думает о ней.
    given = chat._think_prompt("свой проект", "")
    assert "О чём думаешь: свой проект" in given


def test_the_thought_context_has_her_world(db, cfg):
    """В мысли — её проекты и её заметки, а не только его компьютер."""
    from companion.autonomy.loop import AutonomyLoop
    from companion.autonomy.projects import create_project
    from companion.memory.knowledge import ensure_category, write_record

    create_project(db, "разбор его игр", "смотреть и записывать")
    category = ensure_category(db, "Игры / Elden Ring")
    write_record(db, title="Пепельное копьё", text="в руках огненное копьё", category_id=int(category["id"]))
    loop = AutonomyLoop.__new__(AutonomyLoop)
    loop.conn = db
    loop.config = cfg
    loop.last_action = {}
    topic, context = loop._think_topic()
    assert topic == ""
    assert "разбор его игр" in context
    assert "Пепельное копьё" in context


# --- хранение ------------------------------------------------------------------


def test_thought_is_stored_and_read_back(db):
    save_thought(db, "думаю о том, что он опять не спит", topic="он", source="own")
    thoughts = recent_thoughts(db)
    assert len(thoughts) == 1
    assert "не спит" in thoughts[0]["text"]
    assert thoughts[0]["topic"] == "он"


def test_recent_thoughts_are_newest_first(db):
    save_thought(db, "первая")
    save_thought(db, "вторая")
    thoughts = recent_thoughts(db)
    assert [t["text"] for t in thoughts] == ["вторая", "первая"]
    assert last_thought(db)["text"] == "вторая"


def test_empty_thought_is_not_stored(db):
    assert save_thought(db, "   ") == 0
    assert recent_thoughts(db) == []


def test_long_thought_is_clipped_at_a_word_boundary(db):
    """Обрезанная мысль должна читаться как мысль, а не как обрывок."""
    save_thought(db, "слово " * 500)
    text = last_thought(db)["text"]
    assert len(text) < 2000
    assert text.endswith("…")


def test_verdict_outside_the_list_is_not_stored(db):
    """Модель может выдумать вердикт: в базу такое попадать не должно."""
    save_thought(db, "что-то", verdict="выдумка")
    assert last_thought(db)["verdict"] == ""


def test_thought_texts_are_oldest_first(db):
    save_thought(db, "сначала")
    save_thought(db, "потом")
    assert thought_texts(db, limit=2) == ["сначала", "потом"]


# --- мысль ---------------------------------------------------------------------


@pytest.mark.asyncio
async def test_think_saves_the_thought_and_the_verdict(db, cfg):
    router = FakeRouter()
    solo = SoloChat(cfg, db, router)
    result = await solo.think(topic="Он написал: привет", context="он за компьютером")
    assert result["ok"] is True
    assert result["verdict"] == VERDICT_ANSWER
    assert router.calls == ["thinking"]
    stored = last_thought(db)
    assert stored["verdict"] == VERDICT_ANSWER
    assert stored["source"] == "own"


@pytest.mark.asyncio
async def test_think_preserves_basis_doubt_and_next_question(db, cfg):
    router = FakeRouter(
        {
            "thought": "Кажется, холст — это способ спокойно попробовать новое.",
            "verdict": VERDICT_SKIP,
            "place": "",
            "topic": "свой холст",
            "basis": ["её проекты: холст"],
            "confidence": 0.35,
            "question": "Что именно я хочу попробовать?",
        }
    )
    result = await SoloChat(cfg, db, router).think(
        topic="свой холст", context="её проекты: холст"
    )
    assert result["basis"] == ["её проекты: холст"]
    assert result["confidence"] == 0.35
    assert result["question"] == "Что именно я хочу попробовать?"
    payload = json.loads(
        db.execute(
            "SELECT payload FROM machine_observations WHERE kind='deliberation'"
        ).fetchone()["payload"]
    )
    assert payload["thought_id"] == result["id"]
    assert payload["basis"] == result["basis"]
    assert payload["confidence"] == 0.35


@pytest.mark.asyncio
async def test_old_model_without_reflection_gets_honest_defaults(db, cfg):
    result = await SoloChat(cfg, db, FakeRouter()).think(topic="что-то")
    assert result["ok"] is True
    assert result["basis"] == []
    assert result["confidence"] == 0.5
    assert result["question"] == ""


@pytest.mark.asyncio
async def test_question_echo_is_revised_before_it_can_be_learned(db, cfg):
    class RevisionRouter(FakeRouter):
        def __init__(self):
            super().__init__()
            self.responses = iter(
                [
                    {
                        "thought": "Я хочу понять, что такое Стокгольм.",
                        "verdict": "skip",
                        "place": "",
                        "topic": "Стокгольм",
                        "basis": ["Он переехал в Стокгольм"],
                        "confidence": 0.9,
                        "question": "Что такое Стокгольм?",
                    },
                    {
                        "thought": "Кажется, Стокгольм — это город, но как ему там живётся, я не знаю.",
                        "verdict": "skip",
                        "place": "",
                        "topic": "Стокгольм",
                        "basis": ["Он переехал в Стокгольм"],
                        "confidence": 0.45,
                        "question": "Как ему там живётся?",
                    },
                ]
            )

        async def structured(self, role: str, messages, schema=None, params=None):
            self.calls.append(role)
            return next(self.responses)

    router = RevisionRouter()
    result = await SoloChat(cfg, db, router).think(
        topic="Что такое Стокгольм?", context="Он переехал в Стокгольм"
    )
    assert router.calls == ["thinking", "thinking"]
    assert result["revised"] is True
    assert result["learnable"] is True
    assert "город" in result["thought"]
    assert result["confidence"] == 0.45


@pytest.mark.asyncio
async def test_unfixed_echo_is_visible_but_not_learnable(db, cfg):
    router = FakeRouter(
        {
            "thought": "Я хочу понять, что такое Стокгольм.",
            "verdict": "skip",
            "place": "",
            "topic": "Стокгольм",
            "basis": ["Он переехал в Стокгольм"],
            "confidence": 0.9,
            "question": "Что такое Стокгольм?",
        }
    )
    result = await SoloChat(cfg, db, router).think(
        topic="Что такое Стокгольм?", context="Он переехал в Стокгольм"
    )
    assert router.calls == ["thinking", "thinking"]
    assert result["ok"] is True
    assert result["learnable"] is False
    assert last_thought(db)["text"] == result["thought"]
    payload = json.loads(
        db.execute(
            "SELECT payload FROM machine_observations WHERE kind='deliberation'"
        ).fetchone()["payload"]
    )
    assert payload["learnable"] is False
    assert payload["critique"]["problems"]


@pytest.mark.asyncio
async def test_think_does_not_invent_a_thought_when_the_model_fails(db, cfg):
    """Модель не ответила — мысли нет. Выдумывать свои размышления нельзя."""
    solo = SoloChat(cfg, db, BrokenRouter())
    result = await solo.think(topic="Он написал: привет")
    assert result["ok"] is False
    assert recent_thoughts(db) == []


@pytest.mark.asyncio
async def test_think_keeps_the_skip_verdict(db, cfg):
    """Её решение «промолчать» — это решение, а не сбой."""
    router = FakeRouter({"thought": "я пока не буду отвечать", "verdict": VERDICT_SKIP, "place": ""})
    solo = SoloChat(cfg, db, router)
    result = await solo.think(topic="Он написал: ты тут?")
    assert result["verdict"] == VERDICT_SKIP
    assert last_thought(db)["verdict"] == VERDICT_SKIP


@pytest.mark.asyncio
async def test_think_normalizes_an_unknown_verdict(db, cfg):
    router = FakeRouter({"thought": "молчу", "verdict": "как-то", "place": ""})
    solo = SoloChat(cfg, db, router)
    result = await solo.think(topic="что-то")
    assert result["verdict"] == VERDICT_ANSWER


@pytest.mark.asyncio
async def test_note_writes_without_the_model(db, cfg):
    solo = SoloChat(cfg, db, FakeRouter())
    result = solo.note("просто заметка", topic="о работе")
    assert result["ok"] is True
    assert last_thought(db)["text"] == "просто заметка"


# --- политика ------------------------------------------------------------------


def test_screenshot_follows_the_policy(cfg):
    assert screenshot_allowed(cfg) is True


def test_screenshot_can_be_forbidden_by_policy(cfg):
    narrow = replace(
        cfg,
        tool_policy={
            **cfg.tool_policy,
            "machine_observation": {"allowed": ["active_window_title"]},
        },
    )
    assert screenshot_allowed(narrow) is False


@pytest.mark.asyncio
async def test_no_screenshot_when_the_policy_forbids_it(db, cfg):
    narrow = replace(
        cfg,
        tool_policy={
            **cfg.tool_policy,
            "machine_observation": {"allowed": []},
        },
    )
    solo = SoloChat(narrow, db, FakeRouter())
    result = await solo.look_at_screen()
    assert result["ok"] is False
    assert "политикой" in result["reason"]


# --- решение промолчать --------------------------------------------------------


def _dialogue(db: sqlite3.Connection, cfg):  # собираем диалог - собираем диалог
    return Dialogue(cfg, db, None)  # type: ignore[arg-type]


def test_primary_user_is_never_skipped(db, cfg):
    """Главному она отвечает всегда: молчание без объяснения обижает."""
    dialogue = _dialogue(db, cfg)
    primary = cfg.channel("discord").primary_user_id
    assert primary
    assert dialogue._may_skip(primary) is False


def test_other_users_may_be_skipped(db, cfg):
    dialogue = _dialogue(db, cfg)
    assert dialogue._may_skip("1538386690299920438") is True


def test_unknown_author_is_not_skipped(db, cfg):
    """Автор неизвестен — молчать нельзя: лучше лишняя реплика, чем тишина."""
    dialogue = _dialogue(db, cfg)
    assert dialogue._may_skip("") is False


# --- инструменты ----------------------------------------------------------------


def test_solo_and_screen_tools_are_registered():
    registry = register_all(Registry())
    names = {tool.name for tool in registry.all()}
    assert "solo.think" in names
    assert "solo.read" in names
    assert "screen.look" in names
    assert "screen.capture" in names
    assert "apps.windows" in names


@pytest.mark.asyncio
async def test_solo_think_tool_writes_to_the_chat(db):
    registry = register_all(Registry())
    tool = registry.get("solo.think")
    assert tool is not None
    result = await tool.handler(text="мысль из разговора", topic="о нём", conn=db)
    assert result["ok"] is True
    assert last_thought(db)["text"] == "мысль из разговора"


@pytest.mark.asyncio
async def test_solo_read_tool_returns_thoughts(db):
    save_thought(db, "первая мысль")
    registry = register_all(Registry())
    tool = registry.get("solo.read")
    assert tool is not None
    result = await tool.handler(limit=5, conn=db)
    assert result[0]["text"] == "первая мысль"


class VisionRouter:
    """Роутер, который умеет смотреть на картинку."""

    def __init__(self) -> None:
        self.seen: list[bytes] = []

    async def describe_image(self, role: str, image: bytes, prompt: str, params=None) -> str:
        self.seen.append(image)
        return "на экране Discord и GIMP"


@pytest.mark.asyncio
async def test_screen_look_tool_describes_the_screen(db, cfg, monkeypatch, tmp_path):
    """Инструмент смотрит на экран и возвращает то, что разглядела."""
    import companion.machine.screen as screen_module

    shot = tmp_path / "shot.png"
    shot.write_bytes(b"\x89PNG\r\n\x1a\n")

    monkeypatch.setattr(screen_module, "capture_screen", lambda dest, **kwargs: shot)

    registry = register_all(Registry())
    tool = registry.get("screen.look")
    assert tool is not None
    router = VisionRouter()
    result = await tool.handler(
        question="что открыто?",
        conn=db,
        ctx={"router": router, "policy": cfg.tool_policy},
    )
    assert result["ok"] is True
    assert result["description"] == "на экране Discord и GIMP"
    assert router.seen == [b"\x89PNG\r\n\x1a\n"]


@pytest.mark.asyncio
async def test_screen_look_tool_obeys_the_policy(db, cfg, monkeypatch, tmp_path):
    """Политика запрещает снимки — инструмент не снимает экран."""
    import companion.machine.screen as screen_module

    def _boom(dest, **kwargs):  # снимка быть не должно - снимка быть не должно
        raise AssertionError("снимок экрана не разрешён")

    monkeypatch.setattr(screen_module, "capture_screen", _boom)
    narrow = {
        **cfg.tool_policy,
        "machine_observation": {"allowed": ["active_window_title"]},
    }
    registry = register_all(Registry())
    tool = registry.get("screen.look")
    assert tool is not None
    result = await tool.handler(conn=db, ctx={"router": VisionRouter(), "policy": narrow})
    assert result["ok"] is False
    assert "политикой" in result["reason"]


@pytest.mark.asyncio
async def test_screen_look_can_capture_one_window(db, cfg, monkeypatch, tmp_path):
    """Окно снимается в натуральную величину: так мелкий текст читается."""
    import companion.machine.screen as screen_module

    shot = tmp_path / "shot.png"
    shot.write_bytes(b"\x89PNG\r\n\x1a\n")
    seen: dict[str, object] = {}

    def _capture(dest, **kwargs):  # подмена снимка - подмена снимка
        seen.update(kwargs)
        return shot

    monkeypatch.setattr(screen_module, "capture_screen", _capture)
    monkeypatch.setattr(screen_module, "find_window", lambda needle: (42, "Гоев ковчег - Discord"))
    monkeypatch.setattr(screen_module, "window_rect", lambda hwnd: (10, 20, 800, 600))

    registry = register_all(Registry())
    tool = registry.get("screen.look")
    assert tool is not None
    result = await tool.handler(
        window="Discord",
        conn=db,
        ctx={"router": VisionRouter(), "policy": cfg.tool_policy},
    )
    assert result["ok"] is True
    assert seen["region"] == (10, 20, 800, 600)
    assert result["screen"]["window"] == "Гоев ковчег - Discord"
    assert result["screen"]["origin"] == [10, 20]


@pytest.mark.asyncio
async def test_screen_look_says_when_the_window_is_not_found(db, cfg, monkeypatch):
    """Нет окна — честно об этом, а не снимок всего экрана вместо него."""
    import companion.machine.screen as screen_module

    monkeypatch.setattr(screen_module, "find_window", lambda needle: None)
    registry = register_all(Registry())
    tool = registry.get("screen.look")
    assert tool is not None
    result = await tool.handler(
        window="НетТакого",
        conn=db,
        ctx={"router": VisionRouter(), "policy": cfg.tool_policy},
    )
    assert result["ok"] is False
    assert "не нашлось" in result["reason"]


@pytest.mark.asyncio
async def test_screen_look_asks_the_model_to_be_honest(db, cfg, monkeypatch, tmp_path):
    """В просьбе модели есть запрет додумывать неразборчивый текст."""
    import companion.machine.screen as screen_module

    shot = tmp_path / "shot.png"
    shot.write_bytes(b"\x89PNG\r\n\x1a\n")
    monkeypatch.setattr(screen_module, "capture_screen", lambda dest, **kwargs: shot)

    class _Router:
        prompt = ""

        async def describe_image(self, role: str, image: bytes, prompt: str, params=None) -> str:
            self.prompt = prompt
            return "окно"

    router = _Router()
    registry = register_all(Registry())
    tool = registry.get("screen.look")
    assert tool is not None
    await tool.handler(
        question="что написано?",
        conn=db,
        ctx={"router": router, "policy": cfg.tool_policy},
    )
    assert "неразборчиво" in router.prompt


@pytest.mark.asyncio
async def test_apps_windows_tool_lists_titles(db, monkeypatch):
    import companion.machine.screen as screen_module

    monkeypatch.setattr(
        screen_module,
        "list_windows",
        lambda limit=20: [{"title": "Discord", "class": "Chrome_WidgetWin_1", "hwnd": 1}],
    )
    registry = register_all(Registry())
    tool = registry.get("apps.windows")
    assert tool is not None
    result = await tool.handler(conn=db)
    assert result["windows"] == ["Discord"]
