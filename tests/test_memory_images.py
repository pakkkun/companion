"""Память о картинках: разбор без записи, теги, поиск и затухание.

Здесь проверяются функции, у которых раньше не было прямых тестов:
разбор присланных картинок (`plan_pictures`), разбор тегов и описаний,
поиск по памяти (`list_images`, `search_images`, `always_images`) и ночное
затухание (`decay_images`).

Правило простое: база не меняется, пока не сказано, что менять; картинка
тускнеет по порогам, а закреплённая — никогда.
"""

from __future__ import annotations

import sqlite3

import pytest

from companion.db.db import connect, init_db
from companion.memory import images

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 64


@pytest.fixture()
def db(tmp_path):
    conn = connect(tmp_path / "images.db")
    init_db(conn)
    yield conn
    conn.close()


def _picture(**overrides):
    item = {
        "path": "",
        "data": PNG,
        "label": "cat.png",
        "description": "рыжий кот на окне, эльфийский стиль",
    }
    item.update(overrides)
    return item


# --- разбор тегов и описаний -------------------------------------------------


def test_tags_are_read_from_a_json_array():
    """Теги лежат в базе JSON-массивом."""
    assert images.parse_tags('["кот", " окно "]') == ["кот", "окно"]


def test_tags_are_read_from_a_comma_list():
    """Старые записи — обычная строка через запятую."""
    assert images.parse_tags("кот, окно ,, эльф") == ["кот", "окно", "эльф"]


def test_tags_survive_a_broken_json():
    """Битая строка не должна ронять чтение памяти."""
    assert images.parse_tags("[кот, окно") == ["[кот", "окно"]


def test_empty_tags_are_an_empty_list():
    """Пустые теги — это пустой список, а не строка."""
    assert images.parse_tags("") == []
    assert images.parse_tags(None) == []
    assert images.parse_tags([]) == []


def test_tags_from_description_drop_stop_words_and_short_words():
    """Теги — это слова, по которым ищут: служебные слова мешают."""
    tags = images.tags_from_description("это кот и она на окне")
    assert "кот" in tags
    assert "окне" in tags
    assert "это" not in tags
    assert "она" not in tags
    assert "на" not in tags


def test_tags_from_description_keep_the_frequent_words_first():
    """Частое слово важнее редкого: по нему ищут."""
    tags = images.tags_from_description("кот кот кот пёс")
    assert tags[0] == "кот"


def test_tags_from_description_respect_the_limit():
    """Тегов немного: иначе они перестают быть подсказкой."""
    text = " ".join(f"слово{i}" for i in range(30))
    assert len(images.tags_from_description(text, limit=5)) == 5


def test_description_is_taken_from_the_note():
    """Описание лежит внутри служебной строки истории."""
    note = "[картинка cat.png: рыжий кот на окне] (файл: data/attachments/cat.png)"
    assert images.description_from_note(note) == "рыжий кот на окне"


def test_a_plain_note_stays_as_it_is():
    """Обычная строка не должна выдумывать описание."""
    assert images.description_from_note("просто заметка") == "просто заметка"
    assert images.description_from_note("") == ""


# --- разбор присланных картинок ---------------------------------------------


def test_planning_writes_nothing_to_the_database(db: sqlite3.Connection):
    """Разбор идёт до записи: база на этом шаге не трогается."""
    plans = images.plan_pictures(db, [_picture()])
    assert len(plans) == 1
    assert db.execute("SELECT COUNT(*) AS c FROM attachments").fetchone()["c"] == 0


def test_planning_computes_the_digest_and_the_tags(db: sqlite3.Connection):
    """Отпечаток файла и теги считаются на разборе."""
    plan = images.plan_pictures(db, [_picture()])[0]
    assert len(plan.digest) == 64
    assert "кот" in plan.tags
    assert plan.known is False
    assert plan.filename == "cat.png"
    assert plan.mime == "image/png"


def test_planning_knows_a_picture_it_has_already_seen(db: sqlite3.Connection):
    """Повтор не нужно копировать заново: файл уже известен."""
    images.remember_pictures(db, [_picture()], source="web")
    plan = images.plan_pictures(db, [_picture(label="cat-copy.png")])[0]
    assert plan.known is True


def test_a_blurred_picture_is_marked_as_weak(db: sqlite3.Connection):
    """«Не разглядела» — это не полноценное воспоминание."""
    plan = images.plan_pictures(db, [_picture(description="не разглядела, что это")])[0]
    assert plan.weak is True
    assert plan.importance <= 0.35


def test_a_clear_picture_keeps_its_importance(db: sqlite3.Connection):
    """Обычная картинка важна настолько, насколько просили."""
    plan = images.plan_pictures(db, [_picture()], importance=0.7)[0]
    assert plan.weak is False
    assert plan.importance == pytest.approx(0.7)


def test_an_empty_picture_is_skipped(db: sqlite3.Connection):
    """Пустые картинки не разбираются: из них всё равно нечего запомнить."""
    assert images.plan_pictures(db, [_picture(data=b"", path="")]) == []
    assert images.plan_pictures(db, ["не словарь"]) == []


# --- поиск по памяти ---------------------------------------------------------


def test_list_images_returns_what_is_remembered(db: sqlite3.Connection):
    """Список картинок — это то, что она помнит."""
    images.remember_pictures(db, [_picture()], source="web")
    listed = images.list_images(db)
    assert len(listed) == 1
    assert listed[0]["tags"]
    assert listed[0]["seen"]


def test_list_images_finds_by_word(db: sqlite3.Connection):
    """Поиск по панели: слово есть в описании — картинка находится."""
    images.remember_pictures(db, [_picture()], source="web")
    assert len(images.list_images(db, "эльфийский")) == 1
    assert images.list_images(db, "дракон") == []


def test_list_images_skips_what_is_below_the_threshold(db: sqlite3.Connection):
    """Слишком мелкое не показывается: панель не должна лить мусор."""
    saved = images.remember_pictures(db, [_picture()], source="web")[0]
    db.execute("UPDATE attachments SET importance = 0.1 WHERE id = ?", (saved["id"],))
    assert images.list_images(db, min_importance=0.5) == []
    assert len(images.list_images(db, min_importance=0.0)) == 1


def test_search_images_needs_at_least_one_word(db: sqlite3.Connection):
    """Пустой поиск не значит «найди всё»."""
    images.remember_pictures(db, [_picture()], source="web")
    assert images.search_images(db, []) == []


def test_search_images_looks_in_tags_and_names(db: sqlite3.Connection):
    """Ищется не только по описанию, но и по тегам и имени файла."""
    images.remember_pictures(db, [_picture()], source="web")
    assert len(images.search_images(db, ["кот"])) == 1
    assert len(images.search_images(db, ["cat.png"])) == 1


def test_always_images_include_the_pinned_one(db: sqlite3.Connection):
    """Закреплённая картинка показывается всегда, даже если она слабая."""
    saved = images.remember_pictures(db, [_picture()], source="web")[0]
    db.execute("UPDATE attachments SET importance = 0.05, pinned = 1 WHERE id = ?", (saved["id"],))
    found = images.always_images(db, threshold=0.8)
    assert [row["id"] for row in found] == [saved["id"]]


def test_always_images_respect_the_limit(db: sqlite3.Connection):
    """Перед глазами не больше двух картинок: память не должна переполняться."""
    for index in range(3):
        images.remember_pictures(
            db, [_picture(label=f"cat-{index}.png", data=PNG + bytes([index]))], source="web"
        )
    db.execute("UPDATE attachments SET importance = 0.9")
    assert len(images.always_images(db, threshold=0.8, limit=2)) == 2


# --- ночное затухание --------------------------------------------------------


def test_decay_dulls_but_keeps_an_important_picture(db: sqlite3.Connection):
    """Важное тускнеет, но не исчезает: до порога забывания оно остаётся."""
    saved = images.remember_pictures(db, [_picture()], source="web")[0]
    db.execute("UPDATE attachments SET importance = 0.5 WHERE id = ?", (saved["id"],))

    moved = images.decay_images(
        db, factor=0.5, unforgettable=0.8, forget=0.15, trash_dir="data/trash/attachments"
    )
    assert moved == 0
    row = db.execute("SELECT importance FROM attachments WHERE id = ?", (saved["id"],)).fetchone()
    assert float(row["importance"]) == pytest.approx(0.25)


def test_decay_does_not_touch_an_unforgettable_picture(db: sqlite3.Connection):
    """Незабываемое не тускнеет вовсе."""
    saved = images.remember_pictures(db, [_picture()], source="web")[0]
    db.execute("UPDATE attachments SET importance = 0.95 WHERE id = ?", (saved["id"],))

    images.decay_images(
        db, factor=0.1, unforgettable=0.8, forget=0.15, trash_dir="data/trash/attachments"
    )
    row = db.execute("SELECT importance FROM attachments WHERE id = ?", (saved["id"],)).fetchone()
    assert float(row["importance"]) == pytest.approx(0.95)


def test_decay_does_not_touch_a_pinned_picture(db: sqlite3.Connection):
    """Закреплённое не тускнеет: человек сам сказал, что это важно."""
    saved = images.remember_pictures(db, [_picture()], source="web")[0]
    db.execute("UPDATE attachments SET importance = 0.5, pinned = 1 WHERE id = ?", (saved["id"],))

    images.decay_images(
        db, factor=0.1, unforgettable=0.8, forget=0.15, trash_dir="data/trash/attachments"
    )
    row = db.execute("SELECT importance FROM attachments WHERE id = ?", (saved["id"],)).fetchone()
    assert float(row["importance"]) == pytest.approx(0.5)


def test_decay_forgets_what_fell_below_the_threshold(db: sqlite3.Connection):
    """Забытое уходит: запись стирается, а не просто тускнет."""
    saved = images.remember_pictures(db, [_picture()], source="web")[0]
    db.execute("UPDATE attachments SET importance = 0.1 WHERE id = ?", (saved["id"],))

    moved = images.decay_images(
        db, factor=0.5, unforgettable=0.8, forget=0.15, trash_dir="data/trash/attachments"
    )
    assert moved == 1
    assert db.execute("SELECT COUNT(*) AS c FROM attachments").fetchone()["c"] == 0
