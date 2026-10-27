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


def test_a_profile_can_be_created_without_a_name(db: sqlite3.Connection):
    """Образ бывает важным раньше, чем названным.

    Увидела аниме-персонажа, имя узнала через месяц — значит, образ живёт
    безымянным, и это не ошибка.
    """
    created = profiles.create_profile(db, "  ")
    assert created["ok"] is True
    assert created["name"] == ""
    assert "Безымянный" in created["display_name"]
    listed = profiles.list_profiles(db)
    assert listed[0]["name"] == ""
    assert listed[0]["display_name"].endswith(f"#{listed[0]['id']}")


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


# --- вид образа, цветовая гамма, автодобавление -------------------------------

# Две гаммы: красная и зелёная. Обе — из 108 корзин, как настоящие.
RED = [1.0] + [0.0] * 107
GREEN = [0.0] * 54 + [1.0] + [0.0] * 53


@pytest.fixture()
def fake_palette(monkeypatch):
    """Палитра по байтам картинки: «a» и «b» красные, «c» и «d» зелёные."""
    from companion.memory import palette

    data = {b"a": RED, b"b": RED, b"c": GREEN, b"d": GREEN}
    monkeypatch.setattr(
        palette,
        "histogram",
        lambda payload: list(data.get(bytes(payload), [])) or None,
    )


def test_the_kind_of_a_profile_is_stored_and_shown(db: sqlite3.Connection):
    """Вид образа — часть его сути: персонаж, локация, стиль или предмет."""
    created = profiles.create_profile(db, "Наш дом", kind="place")
    assert created["ok"] is True
    assert created["kind"] == "place"
    listed = profiles.list_profiles(db)
    assert listed[0]["kind"] == "place"
    assert listed[0]["kind_name"] == "локация"


def test_the_kind_can_be_spelled_in_russian(db: sqlite3.Connection):
    """Модель говорит по-русски: «локация» должна пониматься."""
    created = profiles.create_profile(db, "Двор", kind="локация")
    assert created["kind"] == "place"


def test_an_unknown_kind_is_refused(db: sqlite3.Connection):
    """Вид должен быть из известных, иначе правило узнавания неизвестно."""
    created = profiles.create_profile(db, "Что-то", kind="абстракция")
    assert created["ok"] is False
    assert "вид" in created["reason"]


def test_a_profile_can_be_named_later(db: sqlite3.Connection):
    """Имя приходит позже — образ от этого не меняется."""
    created = profiles.create_profile(db, "", kind="person")
    renamed = profiles.rename_profile(db, int(created["id"]), "2B")
    assert renamed["ok"] is True
    assert renamed["name"] == "2B"
    profile = profiles.get_profile(db, int(created["id"]))
    assert profile["name"] == "2B"
    assert profile["display_name"] == "2B"


def test_two_unnamed_profiles_can_coexist(db: sqlite3.Connection):
    """Два важных, но безымянных образа — не причина путаться."""
    first = profiles.create_profile(db, "")
    second = profiles.create_profile(db, "")
    assert first["ok"] is True
    assert second["ok"] is True
    assert first["id"] != second["id"]
    assert len(profiles.list_profiles(db)) == 2


def test_the_palette_is_remembered_even_without_clip(db: sqlite3.Connection, fake_palette):
    """Гамма считается всегда: CLIP ей не нужен."""
    image_id = _remember(db, b"a", "красный кадр")
    from companion.memory import palette

    values = palette.get(db, image_id)
    assert values is not None
    assert len(values) == len(RED)


def test_a_person_profile_ignores_the_palette(
    db: sqlite3.Connection, fake_clip, fake_palette
):
    """У персонажа гамма бесполезна: замер показал полное перекрытие.

    Поэтому у образа-персонажа палитра не участвует в решении.
    """
    reference = _remember(db, b"a", "2B, вид спереди")
    new = _remember(db, b"b", "2B, вид сбоку")
    created = profiles.create_profile(db, "2B", kind="person")
    profiles.add_reference(db, int(created["id"]), reference)

    result = profiles.check_image(db, new, int(created["id"]))
    assert result["matched"] is True
    assert "palette_score" not in result


def test_a_place_profile_needs_both_meaning_and_palette(
    db: sqlite3.Connection, fake_clip, fake_palette
):
    """Локация узнаётся и по смыслу, и по гамме."""
    reference = _remember(db, b"a", "наш дом, днём")
    new = _remember(db, b"b", "наш дом, вечером")
    created = profiles.create_profile(db, "Наш дом", kind="place")
    profiles.add_reference(db, int(created["id"]), reference)

    result = profiles.check_image(db, new, int(created["id"]))
    assert result["matched"] is True
    assert result["palette_score"] == pytest.approx(1.0, abs=0.01)


def test_a_place_profile_rejects_a_picture_with_another_palette(
    db: sqlite3.Connection, fake_clip, fake_palette
):
    """Похожий смысл, но чужая гамма — это чужая локация."""
    reference = _remember(db, b"a", "наш дом, днём")
    new = _remember(db, b"b", "наш дом, вечером")
    created = profiles.create_profile(db, "Наш дом", kind="place")
    profiles.add_reference(db, int(created["id"]), reference)
    # Гамму новой картинки делаем зелёной: смысл тот же, гамма чужая.
    from companion.memory import palette

    palette.save(db, new, GREEN)

    result = profiles.check_image(db, new, int(created["id"]))
    assert result["matched"] is False
    assert result["palette_score"] == pytest.approx(0.0, abs=0.01)


def test_a_place_profile_rejects_a_picture_with_another_meaning(
    db: sqlite3.Connection, fake_clip, fake_palette
):
    """Та же гамма, но другой смысл — тоже не наш дом."""
    reference = _remember(db, b"a", "наш дом, днём")
    new = _remember(db, b"d", "наш дом, вечером")
    created = profiles.create_profile(db, "Наш дом", kind="place")
    profiles.add_reference(db, int(created["id"]), reference)

    result = profiles.check_image(db, new, int(created["id"]))
    assert result["matched"] is False


def test_a_recognised_picture_joins_the_profile_by_itself(
    db: sqlite3.Connection, fake_clip, fake_palette
):
    """Узнанная картинка попадает в образ сама: опоры растут сами."""
    reference = _remember(db, b"a", "2B, вид спереди")
    created = profiles.create_profile(db, "2B")
    profiles.add_reference(db, int(created["id"]), reference)

    new = _remember(db, b"b", "2B, вид сбоку")
    profile = profiles.get_profile(db, int(created["id"]))
    assert new in [item["image_id"] for item in profile["references"]]


def test_a_foreign_picture_does_not_join_the_profile(
    db: sqlite3.Connection, fake_clip, fake_palette
):
    """Чужая картинка в опоры не попадает: цена ошибки несимметрична."""
    reference = _remember(db, b"a", "2B, вид спереди")
    created = profiles.create_profile(db, "2B")
    profiles.add_reference(db, int(created["id"]), reference)

    foreign = _remember(db, b"d", "кот на подоконнике")
    profile = profiles.get_profile(db, int(created["id"]))
    assert foreign not in [item["image_id"] for item in profile["references"]]


def test_a_recognised_place_joins_the_profile_by_itself(
    db: sqlite3.Connection, fake_clip, fake_palette
):
    """Локация тоже пополняется сама: тот же дом, та же гамма."""
    reference = _remember(db, b"a", "наш дом, днём")
    created = profiles.create_profile(db, "Наш дом", kind="place")
    profiles.add_reference(db, int(created["id"]), reference)

    new = _remember(db, b"b", "наш дом, вечером")
    profile = profiles.get_profile(db, int(created["id"]))
    assert new in [item["image_id"] for item in profile["references"]]


def test_removing_a_reference_removes_its_link(db: sqlite3.Connection, fake_clip):
    """Связь картинки с образом не должна остаться после удаления опоры."""
    reference = _remember(db, b"a", "2B, вид спереди")
    created = profiles.create_profile(db, "2B")
    profiles.add_reference(db, int(created["id"]), reference)
    linked = db.execute(
        "SELECT COUNT(*) AS c FROM image_links WHERE kind = 'profile' AND target_id = ?",
        (int(created["id"]),),
    ).fetchone()["c"]
    assert linked == 1

    assert profiles.remove_reference(db, int(created["id"]), reference) is True
    left = db.execute(
        "SELECT COUNT(*) AS c FROM image_links WHERE kind = 'profile' AND target_id = ?",
        (int(created["id"]),),
    ).fetchone()["c"]
    assert left == 0


def test_deleting_a_profile_removes_its_links(db: sqlite3.Connection, fake_clip):
    """Удалённый образ не должен оставлять связи на картинках."""
    reference = _remember(db, b"a", "2B, вид спереди")
    created = profiles.create_profile(db, "2B")
    profiles.add_reference(db, int(created["id"]), reference)

    assert profiles.delete_profile(db, int(created["id"])) is True
    left = db.execute(
        "SELECT COUNT(*) AS c FROM image_links WHERE kind = 'profile' AND target_id = ?",
        (int(created["id"]),),
    ).fetchone()["c"]
    assert left == 0
    # Сама картинка остаётся в памяти: удаление образа не стирает её.
    assert db.execute(
        "SELECT COUNT(*) AS c FROM attachments WHERE id = ?", (reference,)
    ).fetchone()["c"] == 1


def test_the_whole_set_of_references_can_be_replaced(db: sqlite3.Connection, fake_clip):
    """Опоры можно переложить: старые уходят, новые встают на их место."""
    first = _remember(db, b"a", "2B, вид спереди")
    second = _remember(db, b"b", "2B, вид сбоку")
    third = _remember(db, b"c", "другая девочка")
    created = profiles.create_profile(db, "2B")
    profiles.add_reference(db, int(created["id"]), first)
    profiles.add_reference(db, int(created["id"]), second)

    result = profiles.set_references(db, int(created["id"]), [third])
    assert result["ok"] is True
    profile = profiles.get_profile(db, int(created["id"]))
    assert [item["image_id"] for item in profile["references"]] == [third]


async def test_she_can_rename_a_profile_and_change_its_kind(
    db: sqlite3.Connection, fake_clip
):
    """Инструменты: дать имя позже и понять, что это локация."""
    tools = _tools()
    created = await tools.get("image.profile_create").handler(name="", kind="person", conn=db)

    renamed = await tools.get("image.profile_rename").handler(
        profile=str(created["id"]), name="Наш дом", kind="place", conn=db
    )
    assert renamed["ok"] is True
    listed = await tools.get("image.profile_list").handler(conn=db)
    assert listed["items"][0]["name"] == "Наш дом"
    assert listed["items"][0]["kind"] == "place"


async def test_she_can_clean_a_profile(db: sqlite3.Connection, fake_clip):
    """Инструменты: убрать лишнюю опору и задать набор целиком."""
    first = _remember(db, b"a", "2B, вид спереди")
    second = _remember(db, b"b", "2B, вид сбоку")
    third = _remember(db, b"c", "другая девочка")
    tools = _tools()
    await tools.get("image.profile_create").handler(name="2B", conn=db)
    await tools.get("image.profile_add").handler(
        profile="2B", image_id=first, conn=db
    )
    await tools.get("image.profile_add").handler(
        profile="2B", image_id=second, conn=db
    )

    removed = await tools.get("image.profile_remove").handler(
        profile="2B", image_id=second, conn=db
    )
    assert removed["ok"] is True

    replaced = await tools.get("image.profile_set").handler(
        profile="2B", image_ids=[third], conn=db
    )
    assert replaced["ok"] is True
    listed = await tools.get("image.profile_list").handler(conn=db)
    assert [item["image_id"] for item in listed["items"][0]["references"]] == [third]
