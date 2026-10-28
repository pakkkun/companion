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


def test_one_file_cannot_get_two_records(db: sqlite3.Connection):
    """Один и тот же файл не может лечь в память дважды.

    Раньше дедуп сначала смотрел в базу и только потом вставлял: две
    одновременные записи проходили мимо этой проверки. Теперь дубли
    запрещает уникальный индекс по отпечатку файла.
    """
    digest = "a" * 64
    db.execute(
        "INSERT INTO attachments(ts, path, filename, sha256) "
        "VALUES (datetime('now'), 'data/attachments/cat.png', 'cat.png', ?)",
        (digest,),
    )
    with pytest.raises(sqlite3.IntegrityError):
        db.execute(
            "INSERT INTO attachments(ts, path, filename, sha256) "
            "VALUES (datetime('now'), 'data/attachments/cat-2.png', 'cat-2.png', ?)",
            (digest,),
        )
    assert db.execute("SELECT COUNT(*) FROM attachments").fetchone()[0] == 1


def test_duplicate_links_are_ignored(db: sqlite3.Connection):
    """Связь «картинка — сообщение» не дублируется."""
    saved = images.remember_pictures(db, [_picture()], source="web")[0]
    images.link_image(db, saved["id"], "message", 7)
    images.link_image(db, saved["id"], "message", 7)
    count = db.execute(
        "SELECT COUNT(*) FROM image_links WHERE image_id = ?", (saved["id"],)
    ).fetchone()[0]
    assert count == 1


def test_forget_image_drops_the_record_even_if_the_file_stays(
    tmp_path, monkeypatch, db: sqlite3.Connection
):
    """Забывание сначала убирает запись, и только потом — файл.

    Обратный порядок оставлял после сбоя запись, указывающую на уже
    удалённый файл: такая картинка потом считалась «битой» и портила
    досчёт отпечатков.
    """
    folder = tmp_path / "attachments"
    folder.mkdir()
    outside = tmp_path / "elsewhere.png"
    outside.write_bytes(PNG)
    monkeypatch.setattr(images, "ATTACHMENT_DIR", str(folder))
    saved = images.remember_pictures(
        db, [_picture(path=str(outside), data=b"")], source="web"
    )[0]

    assert images.forget_image(db, saved["id"], str(tmp_path / "trash")) is True
    assert db.execute("SELECT COUNT(*) FROM attachments").fetchone()[0] == 0
    # Файл лежит вне папки вложений — он остаётся, но базы о нём уже нет.
    assert outside.exists()


def test_orphan_files_are_moved_to_trash(tmp_path, monkeypatch, db: sqlite3.Connection):
    """Файл без записи в базе — сирота: он занимает место впустую.

    Ночная сверка убирает такие файлы в мусорку, а свежие не трогает:
    файл мог сохраниться, а запись ещё не легла.
    """
    folder = tmp_path / "attachments"
    folder.mkdir()
    monkeypatch.setattr(images, "ATTACHMENT_DIR", str(folder))
    # В базе есть своя картинка: значит, база знает про файлы и «сирота» —
    # действительно лишний файл, а не чужое подключение.
    known = folder / "known.png"
    known.write_bytes(PNG)
    db.execute(
        "INSERT INTO attachments(ts, path, filename) "
        "VALUES (datetime('now'), ?, 'known.png')",
        (str(known),),
    )
    orphan = folder / "orphan.png"
    orphan.write_bytes(PNG)
    fresh = folder / "fresh.png"
    fresh.write_bytes(PNG)

    result = images.reconcile_attachments(
        db, str(tmp_path / "trash"), grace_minutes=60.0
    )
    assert result["orphans"] == 0
    assert orphan.exists() and fresh.exists()

    # Старый сирота: файлу больше часа, а записи так и нет.
    import os
    import time

    old = time.time() - 7200
    os.utime(orphan, (old, old))
    result = images.reconcile_attachments(
        db, str(tmp_path / "trash"), grace_minutes=60.0
    )
    assert result["orphans"] == 1
    assert not orphan.exists()
    assert (tmp_path / "trash" / "orphan.png").exists()
    assert fresh.exists()


def test_reconcile_keeps_files_when_the_database_knows_nothing(
    tmp_path, monkeypatch, db: sqlite3.Connection
):
    """Пустая база — это не «всё лишнее», а чужое подключение.

    Так тестовый прогон однажды унёс весь архив вложений: сон сверил диск с
    пустой базой и решил, что не знает ни одного файла.
    """
    folder = tmp_path / "attachments"
    folder.mkdir()
    monkeypatch.setattr(images, "ATTACHMENT_DIR", str(folder))
    old_file = folder / "photo.png"
    old_file.write_bytes(PNG)
    import os
    import time

    old = time.time() - 7200
    os.utime(old_file, (old, old))

    result = images.reconcile_attachments(
        db, str(tmp_path / "trash"), grace_minutes=60.0
    )
    assert result["orphans"] == 0
    assert result["skipped"] == 1
    assert old_file.exists()


def test_reconcile_stops_when_there_are_too_many_orphans(
    tmp_path, monkeypatch, db: sqlite3.Connection
):
    """Массовая потеря — не уборка: лучше не тронуть ничего."""
    folder = tmp_path / "attachments"
    folder.mkdir()
    monkeypatch.setattr(images, "ATTACHMENT_DIR", str(folder))
    known = folder / "known.png"
    known.write_bytes(PNG)
    db.execute(
        "INSERT INTO attachments(ts, path, filename) "
        "VALUES (datetime('now'), ?, 'known.png')",
        (str(known),),
    )
    import os
    import time

    old = time.time() - 7200
    for index in range(4):
        item = folder / f"orphan-{index}.png"
        item.write_bytes(PNG)
        os.utime(item, (old, old))

    result = images.reconcile_attachments(
        db, str(tmp_path / "trash"), grace_minutes=60.0, max_orphans=2
    )
    assert result["orphans"] == 0
    assert result["skipped"] == 1
    assert len(list(folder.iterdir())) == 5


def test_records_without_files_are_counted_as_broken(db: sqlite3.Connection):
    """Запись, чей файл исчез, видна: её можно почистить."""
    db.execute(
        "INSERT INTO attachments(ts, path, filename) "
        "VALUES (datetime('now'), 'data/attachments/нет-такого.png', 'x.png')"
    )
    result = images.reconcile_attachments(db, "data/trash/attachments")
    assert result["missing"] == 1


def test_dangling_links_to_deleted_facts_are_pruned(db: sqlite3.Connection):
    """Связь на удалённый факт — мусор: она засоряет базу."""
    saved = images.remember_pictures(db, [_picture()], source="web")[0]
    images.link_image(db, saved["id"], "fact", 999)
    removed = images.prune_dangling_links(db)
    assert removed == 1
    left = db.execute(
        "SELECT COUNT(*) FROM image_links WHERE image_id = ? AND kind = 'fact'",
        (saved["id"],),
    ).fetchone()[0]
    assert left == 0


def test_missing_fingerprints_skip_broken_files(db: sqlite3.Connection, tmp_path):
    """Досчёт отпечатков не застревает на записях без файла."""
    from companion.memory import vectors

    alive = tmp_path / "alive.png"
    alive.write_bytes(PNG)
    broken = tmp_path / "broken.png"
    broken.write_bytes(PNG)
    for path in (alive, broken):
        db.execute(
            "INSERT INTO attachments(ts, path, filename) VALUES (datetime('now'), ?, 'x.png')",
            (str(path),),
        )
    db.execute("UPDATE attachments SET path = ? WHERE filename = 'x.png' AND path = ?",
               (str(tmp_path / "нет-такого.png"), str(broken)))
    missing = vectors.missing(db)
    assert [item["path"] for item in missing] == [str(alive)]
