"""Отпечатки картинок: «я такое уже видела» без словесного описания.

CLIP в тестах не поднимается — весит он сотни мегабайт. Вместо него
подставляется своя функция отпечатка: проверяется не модель, а память вокруг
неё — что отпечаток сохраняется, что похожее находится, а разное — нет.
"""

from __future__ import annotations

import sqlite3

import pytest

from companion.db.db import connect, init_db
from companion.memory import clip, images, vectors


def _unit(values: list[float]) -> list[float]:
    norm = sum(value * value for value in values) ** 0.5
    return [value / norm for value in values]


# Похожие картинки: тот же кадр и его обрезка. Разная — совсем другая сцена.
FAKE = {
    b"cat": _unit([1.0, 0.0, 0.0, 0.0]),
    b"cat-crop": _unit([0.98, 0.2, 0.0, 0.0]),
    b"dog": _unit([0.0, 1.0, 0.0, 0.0]),
}


@pytest.fixture()
def db(tmp_path):
    conn = connect(tmp_path / "v.db")
    init_db(conn)
    yield conn
    conn.close()


@pytest.fixture()
def fake_clip(monkeypatch):
    """CLIP, который узнаёт картинку по её байтам."""
    monkeypatch.setattr(clip, "model_key", lambda: "fake/model")
    monkeypatch.setattr(clip, "available", lambda: True)
    monkeypatch.setattr(clip, "embed_image", lambda data: FAKE.get(bytes(data)))


def _picture(data: bytes, description: str) -> dict:
    return {"data": data, "label": "shot.png", "description": description}


def test_the_fingerprint_is_kept_with_the_picture(db: sqlite3.Connection, fake_clip):
    saved = images.remember_pictures(db, [_picture(b"cat", "рыжий кот")], source="web")[0]
    assert vectors.get(db, int(saved["id"])) == FAKE[b"cat"]
    row = db.execute("SELECT model, dim FROM image_vectors WHERE image_id = ?", (saved["id"],)).fetchone()
    assert row["model"] == "fake/model"
    assert row["dim"] == 4


def test_a_similar_picture_is_linked_to_the_known_one(db: sqlite3.Connection, fake_clip):
    """Кадр и его обрезка — одно и то же, и это видно без описания."""
    first = images.remember_pictures(db, [_picture(b"cat", "рыжий кот")], source="web")[0]
    second = images.remember_pictures(db, [_picture(b"cat-crop", "кот крупнее")], source="web")[0]

    found = images.similar_images(db, int(second["id"]))
    assert [item["id"] for item in found] == [first["id"]]
    assert found[0]["score"] > 0.9
    assert found[0]["relation"] == "тот же кадр"

    links = db.execute(
        "SELECT kind, target_id FROM image_links WHERE image_id = ?", (second["id"],)
    ).fetchall()
    assert ("similar", int(first["id"])) in [(row["kind"], row["target_id"]) for row in links]


def test_different_pictures_are_not_called_alike(db: sqlite3.Connection, fake_clip):
    images.remember_pictures(db, [_picture(b"cat", "рыжий кот")], source="web")
    second = images.remember_pictures(db, [_picture(b"dog", "собака во дворе")], source="web")[0]
    assert images.similar_images(db, int(second["id"])) == []


def test_a_repeat_does_not_pay_for_a_second_fingerprint(db: sqlite3.Connection, fake_clip, monkeypatch):
    """Та же картинка второй раз — это не новая работа."""
    calls = {"count": 0}

    def counting(data: bytes):
        calls["count"] += 1
        return FAKE.get(bytes(data))

    monkeypatch.setattr(clip, "embed_image", counting)
    images.remember_pictures(db, [_picture(b"cat", "рыжий кот")], source="web")
    images.remember_pictures(db, [_picture(b"cat", "рыжий кот")], source="web")
    assert calls["count"] == 1


def test_a_fingerprint_of_another_model_is_not_compared(db: sqlite3.Connection, fake_clip):
    """Отпечатки разных моделей несравнимы — их нельзя смешивать."""
    saved = images.remember_pictures(db, [_picture(b"cat", "рыжий кот")], source="web")[0]
    db.execute("UPDATE image_vectors SET model = 'other/model'")
    assert vectors.get(db, int(saved["id"])) is None
    assert vectors.nearest(db, FAKE[b"cat"]) == []


def test_clip_can_be_turned_off(monkeypatch):
    """Выключили — память работает на словах, а не падает."""
    monkeypatch.setenv("COMPANION_CLIP", "off")
    assert clip.available() is False
    assert clip.embed_image(b"cat") is None


def test_without_clip_a_picture_is_still_remembered(db: sqlite3.Connection):
    """Без CLIP память о картинке не должна ломаться."""
    saved = images.remember_pictures(db, [_picture(b"cat", "рыжий кот")], source="web")[0]
    assert saved["description"] == "рыжий кот"
    assert db.execute("SELECT COUNT(*) AS c FROM image_vectors").fetchone()["c"] == 0


async def test_she_can_ask_what_a_picture_looks_like(db: sqlite3.Connection, fake_clip):
    """Инструмент отдаёт то же, что и память: id, описание, близость."""
    from companion.tools.builtin import register_all
    from companion.tools.registry import Registry

    first = images.remember_pictures(db, [_picture(b"cat", "рыжий кот")], source="web")[0]
    second = images.remember_pictures(db, [_picture(b"cat-crop", "кот крупнее")], source="web")[0]
    tool = register_all(Registry()).get("image.similar")
    result = await tool.handler(image_id=int(second["id"]), conn=db)
    assert result["ok"] is True
    assert [item["id"] for item in result["items"]] == [first["id"]]


# Тот же персонаж, но другая картинка: по CLIP 0.6-0.81, а не 0.9+.
SAME_CHARACTER = {
    b"pose-a": _unit([1.0, 1.0, 0.0, 0.0]),
    b"pose-b": _unit([1.0, 0.0, 0.0, 0.0]),
}


@pytest.fixture()
def fake_character_clip(monkeypatch):
    """CLIP, который узнаёт персонажа, но не кадр."""
    monkeypatch.setattr(clip, "model_key", lambda: "fake/model")
    monkeypatch.setattr(clip, "available", lambda: True)
    monkeypatch.setattr(
        clip, "embed_image", lambda data: SAME_CHARACTER.get(bytes(data))
    )


def test_same_character_is_found_even_when_the_picture_is_different(
    db: sqlite3.Connection, fake_character_clip
):
    """Другой арт того же персонажа — тоже находка: это и есть «знает образ»."""
    first = images.remember_pictures(db, [_picture(b"pose-a", "2B, вид спереди")], source="web")[0]
    second = images.remember_pictures(db, [_picture(b"pose-b", "2B, вид сзади")], source="web")[0]

    found = images.similar_images(db, int(second["id"]))
    assert [item["id"] for item in found] == [first["id"]]
    assert found[0]["relation"] == "тот же образ"
    assert 0.6 < found[0]["score"] < 0.8


def test_the_strict_frame_threshold_does_not_hide_the_character(
    db: sqlite3.Connection, fake_character_clip
):
    """Строгий порог «тот же кадр» не должен закрывать собой порог образа."""
    images.set_similar_threshold(db, 0.9)
    assert images.get_similar_threshold(db) == 0.9
    assert images.get_character_threshold(db) == pytest.approx(0.62)

    images.remember_pictures(db, [_picture(b"pose-a", "2B, вид спереди")], source="web")
    second = images.remember_pictures(db, [_picture(b"pose-b", "2B, вид сзади")], source="web")[0]
    assert images.similar_images(db, int(second["id"]))


def test_the_character_threshold_is_saved_in_the_database(db: sqlite3.Connection):
    """Порог образа меняется из панели и переживает перезапуск."""
    images.set_character_threshold(db, 0.55)
    assert images.get_character_threshold(db) == pytest.approx(0.55)
    assert images.get_similar_threshold(db) == pytest.approx(0.9)


def test_a_character_threshold_can_also_hide_the_character(
    db: sqlite3.Connection, fake_character_clip
):
    """Подняли порог выше похожести — и находки больше нет."""
    images.set_character_threshold(db, 0.95)
    images.remember_pictures(db, [_picture(b"pose-a", "2B, вид спереди")], source="web")
    second = images.remember_pictures(db, [_picture(b"pose-b", "2B, вид сзади")], source="web")[0]
    assert images.similar_images(db, int(second["id"])) == []
