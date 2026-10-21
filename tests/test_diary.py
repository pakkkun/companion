"""Дневник: записи остаются, но их можно перечеркнуть — как ручкой.

Удалять нельзя: вычеркнутое в дневнике — тоже часть её истории.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from companion.autonomy.activities import cross_out_note, daily_note
from companion.tools.builtin import register_all
from companion.tools.registry import Registry


@pytest.fixture()
def notes_dir(tmp_path: Path, monkeypatch):
    """Дневник в отдельной папке, чтобы тест не трогал живой."""
    from dataclasses import replace

    from companion.config import load_config

    real = load_config()
    fake = replace(real, paths=replace(real.paths, data_dir=tmp_path))
    monkeypatch.setattr("companion.config.load_config", lambda *a, **k: fake)
    return tmp_path / "notes"


@pytest.fixture()
def db(tmp_path: Path):
    """Пустая база: дневник и мысли пишутся в неё."""
    from companion.db.db import connect, init_db

    conn = connect(tmp_path / "n.db")
    init_db(conn)
    yield conn
    conn.close()


def test_a_record_is_crossed_out_and_kept(notes_dir):
    """Запись остаётся на месте, но помечена как перечёркнутая."""
    daily_note(None, ["мысль: сегодня он опять сидел до ночи"])
    result = cross_out_note("сегодня он опять", "обиделась: он не ответил")
    assert result["ok"] is True
    text = Path(result["file"]).read_text(encoding="utf-8")
    assert "~~мысль: сегодня он опять сидел до ночи~~" in text
    assert "перечёркнула: обиделась" in text
    # Запись не исчезла — она вычеркнута.
    assert "мысль: сегодня он опять сидел до ночи" in text


def test_crossing_out_twice_is_refused(notes_dir):
    """Второй раз перечеркнуть нельзя — иначе поверх старого пишется новое."""
    daily_note(None, ["мысль: задумка"])
    assert cross_out_note("задумка", "передумала")["ok"] is True
    again = cross_out_note("задумка", "и ещё раз")
    assert again["ok"] is False


def test_an_unknown_record_is_not_crossed_out(notes_dir):
    """Чего нет — того и не вычеркнуть."""
    daily_note(None, ["мысль: одно"])
    assert cross_out_note("такой записи нет")["ok"] is False


def test_she_has_no_way_to_delete_a_record():
    """Инструмента удаления нет: только запись и перечёркивание."""
    names = {tool.name for tool in register_all(Registry()).all()}
    assert "notes.write" in names
    assert "notes.cross_out" in names
    assert not any("notes" in name and ("delete" in name or "remove" in name) for name in names)


async def test_the_same_thought_is_not_written_twice(db, notes_dir, tmp_path, monkeypatch):
    """Повтор в дневнике — шум, а не запись.

    Реальный случай: модель в разговоре дёргала `self.reflect` несколько раз
    подряд и писала одно и то же («день был обычный»).
    """
    from dataclasses import replace

    from companion.config import load_config

    real = load_config()
    fake = replace(real, paths=replace(real.paths, data_dir=tmp_path))
    monkeypatch.setattr("companion.config.load_config", lambda *a, **k: fake)

    class Router:
        async def complete(self, role, messages, params=None):  # noqa: ANN001
            return "день был обычный"

    tool = register_all(Registry()).get("self.reflect")
    first = await tool.handler(conn=db, ctx={"router": Router()})
    assert first["ok"] is False  # слишком коротко, чтобы быть мыслью
    assert "коротко" in first["reason"]

    class LongRouter:
        async def complete(self, role, messages, params=None):  # noqa: ANN001
            return "День был обычный: я читала новости и ни о чём не жалела."

    tool = register_all(Registry()).get("self.reflect")
    ok = await tool.handler(conn=db, ctx={"router": LongRouter()})
    assert ok["ok"] is True
    again = await tool.handler(conn=db, ctx={"router": LongRouter()})
    assert again["ok"] is False
    assert "уже записана" in again["reason"]
