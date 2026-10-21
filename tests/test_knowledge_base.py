"""База знаний: вкладки-дерево, записи и её собственный разбор."""

from __future__ import annotations

from pathlib import Path

import pytest

from companion.db.db import connect, init_db
from companion.memory import knowledge


@pytest.fixture()
def db(tmp_path: Path):
    conn = connect(tmp_path / "n.db")
    init_db(conn)
    yield conn
    conn.close()


def test_a_category_is_created_with_its_parents(db):
    """Путь «Игры / Elden Ring» создаёт обе папки."""
    category = knowledge.ensure_category(db, "Игры / Elden Ring")
    assert category is not None
    paths = [item["path"] for item in knowledge.list_categories(db)]
    assert "Игры" in paths
    assert "Игры / Elden Ring" in paths


def test_a_category_is_found_by_its_path(db):
    """Найти вкладку можно по полному пути."""
    knowledge.ensure_category(db, "Игры / Elden Ring")
    found = knowledge.find_category(db, "Игры / Elden Ring")
    assert found is not None
    assert found["path"] == "Игры / Elden Ring"


def test_a_record_goes_into_its_category(db):
    """Запись лежит в своей вкладке."""
    category = knowledge.ensure_category(db, "Игры")
    knowledge.write_record(
        db, title="Пепельное копьё", text="в руках огненное копьё", category_id=int(category["id"])
    )
    records = knowledge.list_records(db, category_id=int(category["id"]))
    assert len(records) == 1
    assert records[0]["category_path"] == "Игры"


def test_a_record_can_be_moved_between_categories(db):
    """Запись переезжает, как файл между папками."""
    first = knowledge.ensure_category(db, "Игры")
    second = knowledge.ensure_category(db, "Оружие")
    record = knowledge.write_record(
        db, title="Копьё", text="огненное копьё", category_id=int(first["id"])
    )
    assert knowledge.move_record(db, int(record["id"]), int(second["id"]))
    records = knowledge.list_records(db, category_id=int(second["id"]))
    assert len(records) == 1


def test_a_category_can_be_moved_into_another_one(db):
    """Папка переезжает в папку."""
    first = knowledge.ensure_category(db, "Игры")
    second = knowledge.ensure_category(db, "Арт")
    assert knowledge.move_category(db, int(first["id"]), int(second["id"]))
    paths = [item["path"] for item in knowledge.list_categories(db)]
    assert "Арт / Игры" in paths


def test_the_same_record_is_not_written_twice(db):
    """Такая запись уже есть — она обновляется, а не задваивается."""
    knowledge.write_record(db, title="Копьё", text="огненное копьё в руках")
    again = knowledge.write_record(db, title="Копьё", text="огненное копьё в руках")
    assert again["updated"] is True
    assert len(knowledge.list_records(db)) == 1


def test_a_record_can_be_dropped(db):
    """Знание больше не верно — оно снимается."""
    record = knowledge.write_record(db, title="Копьё", text="огненное копьё")
    assert knowledge.delete_record(db, int(record["id"]))
    assert knowledge.list_records(db) == []


def test_the_digest_shows_the_whole_base(db):
    """Разбору нужен весь база: вкладки и записи."""
    category = knowledge.ensure_category(db, "Игры")
    knowledge.write_record(
        db, title="Копьё", text="огненное копьё", category_id=int(category["id"])
    )
    digest = knowledge.digest(db)
    assert "Игры" in digest
    assert "огненное копьё" in digest


async def test_organize_applies_what_the_model_decides(db):
    """Модель предлагает, код применяет: запись переносится и обновляется."""
    category = knowledge.ensure_category(db, "Игры")
    other = knowledge.ensure_category(db, "Оружие")
    record = knowledge.write_record(
        db, title="Копьё", text="огненное копьё", category_id=int(category["id"])
    )

    class FakeRouter:
        async def structured(self, role, messages, schema, params=None):
            return {
                "updates": [],
                "moves": [{"id": int(record["id"]), "category": "Оружие"}],
                "new_categories": [{"name": "Снаряжение", "parent": "Оружие"}],
                "deletes": [],
            }

    report = await knowledge.organize(db, FakeRouter())
    assert report["moved"] == 1
    assert report["categories"] == 1
    records = knowledge.list_records(db, category_id=int(other["id"]))
    assert len(records) == 1
    paths = [item["path"] for item in knowledge.list_categories(db)]
    assert "Оружие / Снаряжение" in paths


async def test_organize_survives_a_silent_model(db):
    """Модель молчит — база остаётся в покое."""
    class FakeRouter:
        async def structured(self, role, messages, schema, params=None):
            raise RuntimeError("молчание")

    report = await knowledge.organize(db, FakeRouter())
    assert report["ok"] is False


def test_what_she_saw_goes_into_the_base(db):
    """Увиденное в режиме слежения ложится в базу знаний.

    Так через неделю она отвечает «что он играл» по записям, а не по памяти.
    """
    from companion.autonomy.loop import AutonomyLoop

    loop = AutonomyLoop.__new__(AutonomyLoop)
    loop.conn = db
    loop._remember_look({"window": "Darkest Dungeon II", "text": "идёт бой, отряд против босса"})
    records = knowledge.list_records(db)
    assert records
    assert any("босса" in str(item["text"]) for item in records)
    assert any("На его экране" in str(item["category_path"]) for item in records)


def test_the_screen_does_not_fill_the_base(db):
    """Кадры идут каждые пол-минуты: запись должна обновляться, а не множиться."""
    from companion.autonomy.loop import AutonomyLoop

    loop = AutonomyLoop.__new__(AutonomyLoop)
    loop.conn = db
    for round_no in range(5):
        loop._remember_look(
            {"window": "Darkest Dungeon II", "text": f"раунд {round_no}, отряд против босса"}
        )
    records = knowledge.list_records(db)
    assert len(records) == 1
    assert "раунд 4" in str(records[0]["text"])
