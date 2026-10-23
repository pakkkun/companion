"""Чтение экрана: чтобы она не выдумывала то, чего не разобрала.

Проверяем главное: по умолчанию снимается активное окно в натуральную
величину, широкий снимок помечается как ненадёжный, а в память не попадает
то, что прочитано с экрана.
"""

from __future__ import annotations

import pytest

from companion.memory.extract import _is_transient
from companion.tools.builtin import _named_block, register_all
from companion.tools.registry import Registry


@pytest.fixture()
def db(tmp_path):
    from companion.db.db import connect, init_db

    conn = connect(tmp_path / "screen.db")
    init_db(conn)
    yield conn
    conn.close()


@pytest.fixture()
def cfg(tmp_path):
    from companion.config import load_config

    return load_config()


class _Router:
    """Роутер, который смотрит на картинку и запоминает просьбу."""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    async def describe_image(self, role: str, image: bytes, prompt: str, params=None) -> str:  # noqa: ANN001
        self.prompts.append(prompt)
        return "окно"


def _patch_capture(monkeypatch, tmp_path):
    """Снимок экрана заменяем заглушкой и запоминаем её аргументы."""
    import companion.machine.screen as screen_module

    shot = tmp_path / "shot.png"
    shot.write_bytes(b"\x89PNG\r\n\x1a\n")
    seen: dict[str, object] = {}

    def _capture(dest, **kwargs):  # noqa: ANN001, ANN202 - подмена снимка
        seen.update(kwargs)
        seen["dest"] = dest
        return shot

    monkeypatch.setattr(screen_module, "capture_screen", _capture)
    return seen


@pytest.mark.asyncio
async def test_look_shoots_the_active_window_by_default(db, cfg, monkeypatch, tmp_path):
    """Без указания окна снимается то, в котором человек работает."""
    import companion.machine.screen as screen_module

    seen = _patch_capture(monkeypatch, tmp_path)
    monkeypatch.setattr(
        screen_module, "active_window_region", lambda: ((10, 20, 800, 600), "Discord")
    )

    registry = register_all(Registry())
    tool = registry.get("screen.look")
    assert tool is not None
    result = await tool.handler(conn=db, ctx={"router": _Router(), "policy": cfg.tool_policy})

    assert result["ok"] is True
    assert seen["region"] == (10, 20, 800, 600)
    assert result["screen"]["window"] == "Discord"
    assert result["unverified"] is False


@pytest.mark.asyncio
async def test_whole_screen_is_marked_as_unreliable(db, cfg, monkeypatch, tmp_path):
    """Весь рабочий стол: мелкий текст на нём нечитаем, и это видно в ответе."""
    import companion.machine.screen as screen_module

    seen = _patch_capture(monkeypatch, tmp_path)
    monkeypatch.setattr(screen_module, "active_window_region", lambda: None)

    registry = register_all(Registry())
    tool = registry.get("screen.look")
    assert tool is not None
    router = _Router()
    result = await tool.handler(
        window="весь экран", conn=db, ctx={"router": router, "policy": cfg.tool_policy}
    )

    assert result["ok"] is True
    assert seen["region"] is None
    assert result["unverified"] is True
    assert "неразборчиво" in router.prompts[0]


@pytest.mark.asyncio
async def test_without_an_active_window_the_whole_screen_is_shot(db, cfg, monkeypatch, tmp_path):
    """Активного окна нет — снимаем весь экран и честно это помечаем."""
    import companion.machine.screen as screen_module

    _patch_capture(monkeypatch, tmp_path)
    monkeypatch.setattr(screen_module, "active_window_region", lambda: None)

    registry = register_all(Registry())
    tool = registry.get("screen.look")
    assert tool is not None
    result = await tool.handler(conn=db, ctx={"router": _Router(), "policy": cfg.tool_policy})

    assert result["ok"] is True
    assert result["unverified"] is True


@pytest.mark.asyncio
async def test_look_lists_open_windows(db, cfg, monkeypatch, tmp_path):
    """Заголовки открытых окон — настоящие данные, а не догадка по картинке."""
    import companion.machine.screen as screen_module

    _patch_capture(monkeypatch, tmp_path)
    monkeypatch.setattr(
        screen_module, "active_window_region", lambda: ((0, 0, 800, 600), "Discord")
    )
    monkeypatch.setattr(
        screen_module,
        "list_windows",
        lambda limit=20: [{"title": "Discord"}, {"title": "CLIP STUDIO PAINT EX"}],
    )

    registry = register_all(Registry())
    tool = registry.get("screen.look")
    assert tool is not None
    result = await tool.handler(conn=db, ctx={"router": _Router(), "policy": cfg.tool_policy})

    assert result["windows"] == ["Discord", "CLIP STUDIO PAINT EX"]


@pytest.mark.asyncio
async def test_solo_look_also_shoots_the_active_window(db, cfg, monkeypatch, tmp_path):
    """Она и наедине с собой смотрит на активное окно, а не на весь стол."""
    import companion.machine.screen as screen_module
    from companion.solo import SoloChat

    seen = _patch_capture(monkeypatch, tmp_path)
    monkeypatch.setattr(
        screen_module, "active_window_region", lambda: ((5, 5, 640, 480), "Discord")
    )

    solo = SoloChat(cfg, db, _Router())
    result = await solo.look_at_screen()

    assert result["ok"] is True
    assert seen["region"] == (5, 5, 640, 480)
    assert result["unverified"] is False


# --- память --------------------------------------------------------------------


def test_names_read_off_the_screen_do_not_become_facts():
    """Сервер и канал, прочитанные с экрана, — не факт о человеке."""
    assert _is_transient("В Discord сидит на сервере «Your Know» в канале #сверо") is True
    assert _is_transient("Он переписывается с @MythicMythCat в переписке") is True
    assert _is_transient("Бинго-лист лежит на сервере «Zeta» в канале «botbot»") is True


def test_real_facts_are_not_mistaken_for_screen_state():
    """Настоящий факт о нём не должен выпадать из-за новых слов."""
    assert _is_transient("Предложил завести ей твиттер-аккаунт") is False
    assert _is_transient("Его зовут Пак") is False


def test_the_rubric_tells_her_not_to_store_what_she_read():
    """Рубрика извлечения запрещает класть в память то, что прочитано с экрана."""
    from companion.memory.extract import RUBRIC

    assert "прочитала на снимке экрана" in RUBRIC


def test_scene_blocks_split_fact_from_fiction():
    """Сцену нельзя выдать за увиденное: блоки разбираются отдельно."""
    text = "ОПИСАНИЕ:\nНа экране окно игры.\n\nСЦЕНА:\nОна только что вошла в игру."
    assert _named_block(text, "ОПИСАНИЕ") == "На экране окно игры."
    assert _named_block(text, "СЦЕНА") == "Она только что вошла в игру."
