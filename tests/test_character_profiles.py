"""Образ персонажа: набор опор, по которым она узнаёт его снова.

CLIP в тестах не поднимается. Отпечатки подставляются свои: проверяется не
модель, а правило — «картинка принадлежит образу, если она ближе к опорам,
чем к любой другой известной картинке».
"""

from __future__ import annotations

import sqlite3

import pytest

from companion.db.db import connect, init_db
from companion.memory import clip, images, profiles, vectors


def _unit(values: list[float]) -> list[float]:
    norm = sum(value * value for value in values) ** 0.5
    return [value / norm for value in values]


# A — опорный арт персонажа. B — тот же персонаж в другой позе (косинус 0.95).
# C — другая картинка, похожая на B сильнее, чем A (косинус 0.99). D — совсем
# другое (косинус с A ноль).
A = _unit([1.0, 0.0, 0.0, 0.0])
B = _unit([0.95, 0.31, 0.0, 0.0])
C = _unit([0.9, 0.44, 0.0, 0.0])
D = _unit([0.0, 1.0, 0.0, 0.0])

FAKE = {b"a": A, b"b": B, b"c": C, b"d": D}


@pytest.fixture()
def db(tmp_path):
    conn = connect(tmp_path / "p.db")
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


def _remember(db: sqlite3.Connection, data: bytes, description: str) -> int:
    return int(images.remember_pictures(db, [_picture(data, description)], source="web")[0]["id"])


def test_a_profile_is_created_with_a_name(db: sqlite3.Connection):
    """Образ — это имя и набор опор, а не просто картинка."""
    created = profiles.create_profile(db, "2B", "девочка из NieR:Automata")
    assert created["ok"] is True
    listed = profiles.list_profiles(db)
    assert [item["name"] for item in listed] == ["2B"]
    assert listed[0]["references"] == []


def test_a_profile_without_a_name_is_refused(db: sqlite3.Connection):
    """Без имени неясно, чей это образ."""
    assert profiles.create_profile(db, "  ")["ok"] is False


def test_two_profiles_cannot_share_a_name(db: sqlite3.Connection):
    """Имя образа — его адрес, второй такой же только путает."""
    profiles.create_profile(db, "2B")
    again = profiles.create_profile(db, "2B")
    assert again["ok"] is False
    assert len(profiles.list_profiles(db)) == 1


def test_a_reference_is_remembered_with_the_profile(db: sqlite3.Connection, fake_clip):
    """Опорная картинка — из тех, что она и так помнит."""
    image_id = _remember(db, b"a", "2B, вид спереди")
    created = profiles.create_profile(db, "2B")
    added = profiles.add_reference(db, int(created["id"]), image_id)
    assert added["ok"] is True
    assert added["references"] == 1
    profile = profiles.get_profile(db, int(created["id"]))
    assert profile["references"][0]["image_id"] == image_id
    assert profile["references"][0]["has_vector"] is True


def test_a_picture_closer_to_the_profile_than_to_the_rest_is_the_same_character(
    db: sqlite3.Connection, fake_clip
):
    """Главное правило: ближе к опорам, чем ко всему остальному."""
    reference = _remember(db, b"a", "2B, вид спереди")
    _remember(db, b"d", "кот на подоконнике")
    new = _remember(db, b"b", "2B, вид сбоку")
    created = profiles.create_profile(db, "2B")
    profiles.add_reference(db, int(created["id"]), reference)

    result = profiles.check_image(db, new, int(created["id"]))
    assert result["ok"] is True
    assert result["matched"] is True
    assert result["score"] == pytest.approx(0.95, abs=0.01)
    assert result["other_score"] == pytest.approx(0.31, abs=0.01)


def test_a_picture_closer_to_another_known_picture_is_not_the_same_character(
    db: sqlite3.Connection, fake_clip
):
    """Похожесть сама по себе ничего не значит: важно, что ближе к опорам."""
    reference = _remember(db, b"a", "2B, вид спереди")
    _remember(db, b"c", "другая девочка, похожая поза")
    new = _remember(db, b"b", "2B, вид сбоку")
    created = profiles.create_profile(db, "2B")
    profiles.add_reference(db, int(created["id"]), reference)

    result = profiles.check_image(db, new, int(created["id"]))
    assert result["matched"] is False
    assert result["other_score"] > result["score"]


def test_a_picture_far_from_the_references_is_not_the_same_character(
    db: sqlite3.Connection, fake_clip
):
    """Совпадение около нуля — это просто совпадение."""
    reference = _remember(db, b"a", "2B, вид спереди")
    new = _remember(db, b"d", "кот на подоконнике")
    created = profiles.create_profile(db, "2B")
    profiles.add_reference(db, int(created["id"]), reference)

    result = profiles.check_image(db, new, int(created["id"]))
    assert result["matched"] is False
    assert result["score"] < result["min_score"]


def test_a_reference_is_not_blocked_by_itself(db: sqlite3.Connection, fake_clip):
    """Проверяя опорную картинку, нельзя сравнивать её с самой собой."""
    reference = _remember(db, b"a", "2B, вид спереди")
    _remember(db, b"d", "кот на подоконнике")
    created = profiles.create_profile(db, "2B")
    profiles.add_reference(db, int(created["id"]), reference)

    result = profiles.check_image(db, reference, int(created["id"]))
    assert result["matched"] is True
    assert result["score"] == pytest.approx(1.0, abs=0.01)


def test_the_reference_of_another_profile_counts_as_the_rest(
    db: sqlite3.Connection, fake_clip
):
    """Опора чужого образа — это и есть «остальное», а не свой образ."""
    two_b = _remember(db, b"a", "2B, вид спереди")
    other = _remember(db, b"c", "другая девочка, похожая поза")
    new = _remember(db, b"b", "2B, вид сбоку")
    first = profiles.create_profile(db, "2B")
    second = profiles.create_profile(db, "Другая")
    profiles.add_reference(db, int(first["id"]), two_b)
    profiles.add_reference(db, int(second["id"]), other)

    result = profiles.check_image(db, new, int(first["id"]))
    assert result["matched"] is False


def test_without_a_profile_named_the_closest_one_is_answered(
    db: sqlite3.Connection, fake_clip
):
    """Без указания образа проверяются все: отвечает ближайший."""
    two_b = _remember(db, b"a", "2B, вид спереди")
    _remember(db, b"d", "кот на подоконнике")
    new = _remember(db, b"b", "2B, вид сбоку")
    created = profiles.create_profile(db, "2B")
    profiles.add_reference(db, int(created["id"]), two_b)

    result = profiles.check_image(db, new)
    assert result["matched"] is True
    assert result["profile_name"] == "2B"


def test_the_score_is_taken_from_the_centroid_not_from_the_best_reference(
    db: sqlite3.Connection, fake_clip
):
    """Близость считается к среднему по опорам, а не к лучшей опоре.

    Одна опора — это одна поза. Новый арт того же персонажа с другой позой
    может оказаться к ней дальше, чем чужой персонаж в похожей позе, и
    тогда «максимум по опорам» проигрывает. Среднее по опорам усредняет позы.
    """
    first = _remember(db, b"a", "2B, вид спереди")
    second = _remember(db, b"d", "2B, совсем другой ракурс")
    new = _remember(db, b"b", "2B, вид сбоку")
    created = profiles.create_profile(db, "2B")
    profiles.add_reference(db, int(created["id"]), first)
    profiles.add_reference(db, int(created["id"]), second)

    result = profiles.check_image(db, new, int(created["id"]))
    # центроид A и D — это (0.707, 0.707, 0, 0)
    assert result["score"] == pytest.approx(0.891, abs=0.01)
    # «максимум по опорам» дал бы 0.95 — это другое число
    assert result["score"] != pytest.approx(0.95, abs=0.005)


def test_a_profile_without_references_says_so(db: sqlite3.Connection, fake_clip):
    """Пустой образ не должен молча ни о чём утверждать."""
    _remember(db, b"b", "2B, вид сбоку")
    created = profiles.create_profile(db, "2B")
    result = profiles.check_image(db, _remember(db, b"d", "кот"), int(created["id"]))
    assert result["ok"] is False
    assert "опор" in result["reason"]


def test_deleting_a_profile_removes_its_references(db: sqlite3.Connection, fake_clip):
    """Образ, который больше не нужен, не должен тянуть за собой опоры."""
    reference = _remember(db, b"a", "2B, вид спереди")
    created = profiles.create_profile(db, "2B")
    profiles.add_reference(db, int(created["id"]), reference)

    assert profiles.delete_profile(db, int(created["id"])) is True
    assert profiles.list_profiles(db) == []
    assert db.execute("SELECT COUNT(*) AS c FROM character_profile_images").fetchone()["c"] == 0


def test_a_reference_can_be_removed(db: sqlite3.Connection, fake_clip):
    """Опору можно заменить: убрать старую, добавить новую."""
    first = _remember(db, b"a", "2B, вид спереди")
    second = _remember(db, b"b", "2B, вид сбоку")
    created = profiles.create_profile(db, "2B")
    profiles.add_reference(db, int(created["id"]), first)
    profiles.add_reference(db, int(created["id"]), second)

    assert profiles.remove_reference(db, int(created["id"]), first) is True
    profile = profiles.get_profile(db, int(created["id"]))
    assert [item["image_id"] for item in profile["references"]] == [second]


def test_without_clip_a_reference_is_refused_honestly(db: sqlite3.Connection):
    """Нет CLIP — нет отпечатка, и образ об этом говорит, а не молчит."""
    image_id = _remember(db, b"a", "2B, вид спереди")
    created = profiles.create_profile(db, "2B")
    added = profiles.add_reference(db, int(created["id"]), image_id)
    assert added["ok"] is False
    assert "CLIP" in added["reason"]


def test_an_unknown_image_is_refused(db: sqlite3.Connection, fake_clip):
    """Опорой может быть только то, что она действительно помнит."""
    created = profiles.create_profile(db, "2B")
    added = profiles.add_reference(db, int(created["id"]), 4242)
    assert added["ok"] is False


def test_the_profile_survives_a_restart(db: sqlite3.Connection, fake_clip, tmp_path):
    """Образ — это запись в базе, а не переменная в памяти процесса."""
    reference = _remember(db, b"a", "2B, вид спереди")
    created = profiles.create_profile(db, "2B")
    profiles.add_reference(db, int(created["id"]), reference)

    other = connect(tmp_path / "p.db")
    init_db(other)
    listed = profiles.list_profiles(other)
    assert [item["name"] for item in listed] == ["2B"]
    assert len(listed[0]["references"]) == 1
    other.close()


def test_the_fingerprint_survives_a_model_change(db: sqlite3.Connection, fake_clip):
    """Отпечаток чужой модели нельзя использовать: он про другое."""
    reference = _remember(db, b"a", "2B, вид спереди")
    created = profiles.create_profile(db, "2B")
    profiles.add_reference(db, int(created["id"]), reference)
    db.execute("UPDATE image_vectors SET model = 'other/model'")

    assert vectors.get(db, reference) is None
    result = profiles.check_image(db, reference, int(created["id"]))
    assert result["ok"] is False


# --- инструменты ------------------------------------------------------------


def _tools():
    from companion.tools.builtin import register_all
    from companion.tools.registry import Registry

    return register_all(Registry())


async def test_she_can_create_a_profile_and_fill_it(db: sqlite3.Connection, fake_clip):
    """Инструменты: создать образ, добавить в него картинку, проверить."""
    image_id = _remember(db, b"a", "2B, вид спереди")
    new = _remember(db, b"b", "2B, вид сбоку")
    tools = _tools()

    created = await tools.get("image.profile_create").handler(name="2B", conn=db)
    assert created["ok"] is True

    added = await tools.get("image.profile_add").handler(
        profile="2B", image_id=image_id, conn=db
    )
    assert added["ok"] is True
    assert added["references"] == 1

    listed = await tools.get("image.profile_list").handler(conn=db)
    assert [item["name"] for item in listed["items"]] == ["2B"]

    checked = await tools.get("image.profile_check").handler(
        image_id=new, profile="2B", conn=db
    )
    assert checked["matched"] is True


async def test_the_profile_can_be_named_by_its_id(db: sqlite3.Connection, fake_clip):
    """Образа можно назвать и по имени, и по id."""
    image_id = _remember(db, b"a", "2B, вид спереди")
    tools = _tools()
    created = await tools.get("image.profile_create").handler(name="2B", conn=db)

    added = await tools.get("image.profile_add").handler(
        profile=str(created["id"]), image_id=image_id, conn=db
    )
    assert added["ok"] is True
    assert added["profile_id"] == created["id"]


async def test_an_unknown_profile_is_reported_honestly(db: sqlite3.Connection, fake_clip):
    """Нет образа — честное «нет», а не пустой результат."""
    tools = _tools()
    added = await tools.get("image.profile_add").handler(
        profile="несуществующий", image_id=1, conn=db
    )
    assert added["ok"] is False
    assert "не существует" in added["error"] or "нет" in added["error"]
