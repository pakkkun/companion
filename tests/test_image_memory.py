"""Память о картинках: повтор, теги, важность и эмоции.

Картинка — не просто файл в папке: она должна находиться по слову, помнить,
сколько раз её показывали, и слабее задевать при повторе.
"""

from __future__ import annotations

import sqlite3
from types import SimpleNamespace

import pytest

from companion.db.db import connect, init_db
from companion.memory import images, store

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 64


@pytest.fixture()
def db(tmp_path):
    conn = connect(tmp_path / "t.db")
    init_db(conn)
    yield conn
    conn.close()


def _picture(**overrides):
    item = {
        "path": "",
        "data": PNG,
        "label": "cat.png",
        "description": "рыжий кот на окне, эльфийский стиль",
        "note": "[картинка cat.png: рыжий кот на окне, эльфийский стиль]",
    }
    item.update(overrides)
    return item


def test_picture_is_remembered_with_tags_and_description(db: sqlite3.Connection):
    saved = images.remember_pictures(db, [_picture()], source="web", channel="web", chat_id="local")
    assert len(saved) == 1
    row = db.execute("SELECT * FROM attachments").fetchone()
    assert row is not None
    assert "кот" in row["description"]
    assert "кот" in images.parse_tags(row["tags"])
    assert row["seen_count"] == 1


def test_repeated_picture_does_not_double_but_is_reinforced(db: sqlite3.Connection):
    first = images.remember_pictures(db, [_picture()], source="web")[0]
    second = images.remember_pictures(
        db, [_picture(label="cat-copy.png")], source="web"
    )[0]
    assert first["id"] == second["id"]
    assert second["seen_count"] == 2
    assert db.execute("SELECT COUNT(*) FROM attachments").fetchone()[0] == 1
    again = db.execute("SELECT importance FROM attachments WHERE id = ?", (first["id"],)).fetchone()
    assert float(again["importance"]) > 0.55


def test_picture_is_linked_to_the_message(db: sqlite3.Connection):
    message_id = store.save_message(
        db, channel="web", chat_id="local", role="user", text="смотри"
    )
    saved = images.remember_pictures(
        db, [_picture()], source="web", message_id=message_id
    )[0]
    links = db.execute(
        "SELECT kind, target_id FROM image_links WHERE image_id = ?", (saved["id"],)
    ).fetchall()
    assert [(row["kind"], row["target_id"]) for row in links] == [("message", message_id)]


def test_picture_memory_is_searchable_by_description(db: sqlite3.Connection):
    images.remember_pictures(db, [_picture()], source="web")
    found = images.search_images(db, ["эльфийский"])
    assert len(found) == 1
    assert images.image_fragment(found[0]).kind == "image"


def test_unforgettable_pictures_are_always_in_memory(db: sqlite3.Connection):
    images.remember_pictures(db, [_picture()], source="web")
    db.execute("UPDATE attachments SET importance = 0.9")
    found = images.always_images(db, threshold=0.8)
    assert len(found) == 1


def test_forgotten_picture_goes_to_trash(tmp_path, monkeypatch, db: sqlite3.Connection):
    folder = tmp_path / "attachments"
    folder.mkdir()
    file = folder / "cat.png"
    file.write_bytes(PNG)
    monkeypatch.setattr(images, "ATTACHMENT_DIR", str(folder))
    saved = images.remember_pictures(
        db, [_picture(path=str(file), data=b"")], source="web"
    )[0]
    db.execute("UPDATE attachments SET importance = 0.1 WHERE id = ?", (saved["id"],))

    moved = images.decay_images(
        db,
        factor=0.9,
        unforgettable=0.8,
        forget=0.15,
        trash_dir=str(tmp_path / "trash"),
    )
    assert moved == 1
    assert db.execute("SELECT COUNT(*) FROM attachments").fetchone()[0] == 0
    assert not file.exists()
    assert (tmp_path / "trash" / "cat.png").exists()


def test_repeated_picture_moves_emotions_less():
    appraisal = SimpleNamespace(
        deltas=(0.0, 0.0, 0.0),
        label="спокойно",
        significance=0.1,
        reason="",
        rumination="",
    )
    first = images.apply_image_emotion(
        appraisal,
        [{"description": "откровенный портрет", "tags": [], "seen_count": 1}],
    )
    assert first.label == "смущение"
    assert first.significance > 0.1
    assert first.deltas[1] > 0

    again = images.apply_image_emotion(
        SimpleNamespace(
            deltas=(0.0, 0.0, 0.0),
            label="спокойно",
            significance=0.1,
            reason="",
            rumination="",
        ),
        [{"description": "откровенный портрет", "tags": [], "seen_count": 6}],
    )
    assert again.significance < first.significance


def test_erotic_and_porn_fixtures_move_emotions_without_writing_to_db(
    db: sqlite3.Connection,
):
    """Проверка реакции на взрослые описания — без записи в живую базу.

    Настоящие откровенные картинки для этого не нужны: эмоцию двигает
    описание и теги, а они здесь синтетические. Считаем строки до и после,
    чтобы убедиться, что проверка ничего не оставила в памяти.
    """
    tables = ("attachments", "image_links", "messages", "facts", "activities")
    before = {
        table: db.execute(f"SELECT COUNT(*) AS c FROM {table}").fetchone()["c"]
        for table in tables
    }

    def neutral():
        return SimpleNamespace(
            deltas=(0.0, 0.0, 0.0),
            label="спокойно",
            significance=0.1,
            reason="",
            rumination="",
        )

    for description in ("тестовая эротика", "тестовое порно"):
        first = images.apply_image_emotion(
            neutral(),
            [{"description": description, "tags": [], "seen_count": 1}],
        )
        assert first.label == "смущение"
        assert first.deltas[1] > 0  # возбуждение
        assert first.rumination

        again = images.apply_image_emotion(
            neutral(),
            [{"description": description, "tags": [], "seen_count": 6}],
        )
        assert again.significance < first.significance
        assert again.deltas[1] < first.deltas[1]

    after = {
        table: db.execute(f"SELECT COUNT(*) AS c FROM {table}").fetchone()["c"]
        for table in tables
    }
    assert after == before


def test_picture_importance_can_be_changed(db: sqlite3.Connection):
    saved = images.remember_pictures(db, [_picture()], source="web")[0]
    row = images.set_image_importance(db, saved["id"], importance=0.85, pinned=True)
    assert row is not None
    assert row["importance"] == 0.85
    assert row["pinned"] == 1
