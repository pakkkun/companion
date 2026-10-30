"""Образы: правка карточки, файлы с диска и проверка «чью это картинку».

Проверяются места, у которых не было прямых тестов: `display_name`,
`update_profile`, `profile_references`, `import_references`, `check_file` и
`auto_assign`.

CLIP в тестах не поднимается: отпечатки подставляются свои — проверяется
правило, а не модель.
"""

from __future__ import annotations

import sqlite3

import pytest

from companion.db.db import connect, init_db
from companion.memory import clip, images, profiles

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 64


def _unit(values: list[float]) -> list[float]:
    norm = sum(value * value for value in values) ** 0.5
    return [value / norm for value in values]


# A — опорный арт. B — тот же персонаж в другой позе. D — совсем другое.
A = _unit([1.0, 0.0, 0.0, 0.0])
B = _unit([0.95, 0.31, 0.0, 0.0])
D = _unit([0.0, 1.0, 0.0, 0.0])

FAKE = {b"a": A, b"b": B, b"d": D}


@pytest.fixture()
def db(tmp_path):
    conn = connect(tmp_path / "profiles.db")
    init_db(conn)
    yield conn
    conn.close()


@pytest.fixture()
def fake_clip(monkeypatch):
    """CLIP, который узнаёт картинку по её байтам."""
    monkeypatch.setattr(clip, "model_key", lambda: "fake/model")
    monkeypatch.setattr(clip, "available", lambda: True)
    monkeypatch.setattr(clip, "embed_image", lambda data: FAKE.get(bytes(data)))


def _remember(db: sqlite3.Connection, data: bytes, description: str = "2B, вид спереди") -> int:
    return int(
        images.remember_pictures(
            db, [{"data": data, "label": "shot.png", "description": description}], source="web"
        )[0]["id"]
    )


# --- как показывается образ --------------------------------------------------


def test_a_named_profile_is_shown_by_its_name():
    """Имя образа — это то, что видит человек."""
    assert profiles.display_name("2B", 7) == "2B"


def test_an_unnamed_profile_is_shown_by_its_number():
    """Безымянный образ всё равно нужно как-то называть."""
    assert profiles.display_name("", 7) == "Безымянный образ #7"
    assert profiles.display_name(None, 7) == "Безымянный образ #7"


def test_spaces_are_not_a_name():
    """Пробелы — это не имя: безымянный образ должен выглядеть безымянным."""
    assert profiles.display_name("   ", 3) == "Безымянный образ #3"


# --- правка карточки ---------------------------------------------------------


def test_the_profile_can_be_changed(db: sqlite3.Connection):
    """Имя, вид и заметка меняются одним действием."""
    created = profiles.create_profile(db, "2B", note="первая заметка")
    result = profiles.update_profile(
        db, int(created["id"]), name="Девушка 2B", kind="персонаж", note="вторая заметка"
    )
    assert result["ok"] is True
    profile = result["profile"]
    assert profile["name"] == "Девушка 2B"
    assert profile["kind"] == "person"
    assert profile["note"] == "вторая заметка"


def test_untouched_fields_stay_as_they_were(db: sqlite3.Connection):
    """None — это «не трогать», а не «стереть»."""
    created = profiles.create_profile(db, "2B", note="заметка")
    result = profiles.update_profile(db, int(created["id"]), name="Девушка")
    assert result["profile"]["kind"] == "person"
    assert result["profile"]["note"] == "заметка"


def test_an_empty_name_makes_the_profile_unnamed_again(db: sqlite3.Connection):
    """Имя может отмениться: образ остаётся, но становится безымянным."""
    created = profiles.create_profile(db, "2B")
    result = profiles.update_profile(db, int(created["id"]), name="  ")
    assert result["ok"] is True
    assert result["profile"]["name"] == ""
    assert "Безымянный" in result["profile"]["display_name"]


def test_an_unknown_kind_is_refused(db: sqlite3.Connection):
    """Вид образа неизвестен — значит, непонятно, по каким признакам его узнавать."""
    created = profiles.create_profile(db, "2B")
    result = profiles.update_profile(db, int(created["id"]), kind="абстракция")
    assert result["ok"] is False
    assert "вид" in result["reason"]


def test_an_unknown_profile_is_reported(db: sqlite3.Connection):
    """Нет образа — честное «нет», а не пустой результат."""
    result = profiles.update_profile(db, 4242, name="2B")
    assert result["ok"] is False
    assert "id" in result["reason"]


# --- опоры образа ------------------------------------------------------------


def test_a_new_profile_has_no_references(db: sqlite3.Connection):
    """Пустой образ — это не ошибка, но и не опора."""
    created = profiles.create_profile(db, "2B")
    assert profiles.profile_references(db, int(created["id"])) == []


def test_references_show_what_is_known_about_the_picture(db: sqlite3.Connection, fake_clip):
    """По опоре видно: картинка, её файл и есть ли отпечаток."""
    image_id = _remember(db, b"a")
    created = profiles.create_profile(db, "2B")
    profiles.add_reference(db, int(created["id"]), image_id)

    references = profiles.profile_references(db, int(created["id"]))
    assert len(references) == 1
    reference = references[0]
    assert reference["image_id"] == image_id
    assert reference["has_vector"] is True
    assert reference["description"] == "2B, вид спереди"
    assert "exists" in reference


def test_references_are_ordered_by_the_picture(db: sqlite3.Connection, fake_clip):
    """Порядок опор стабильный: иначе картинки в образе прыгают."""
    first = _remember(db, b"a")
    second = _remember(db, b"b")
    created = profiles.create_profile(db, "2B")
    profiles.add_reference(db, int(created["id"]), second)
    profiles.add_reference(db, int(created["id"]), first)

    references = profiles.profile_references(db, int(created["id"]))
    assert [item["image_id"] for item in references] == [first, second]


# --- файлы с диска ------------------------------------------------------------


def test_files_from_disk_become_references(db: sqlite3.Connection, fake_clip, tmp_path, monkeypatch):
    """Арты лежат на диске: из них набираются опоры образа."""
    monkeypatch.setattr("companion.channels.attachments.ATTACHMENT_DIR", str(tmp_path / "store"))
    folder = tmp_path / "arts"
    folder.mkdir()
    art = folder / "art.png"
    art.write_bytes(b"a")

    created = profiles.create_profile(db, "2B")
    result = profiles.import_references(
        db, int(created["id"]), [art], descriptions={str(art): "2B, арт"}
    )
    assert result["ok"] is True
    assert len(result["added"]) == 1
    assert result["references"] == 1
    # Файл скопирован в память: образ не зависит от чужой папки.
    assert (tmp_path / "store" / "art.png").exists()


def test_the_same_file_is_not_copied_twice(db: sqlite3.Connection, fake_clip, tmp_path, monkeypatch):
    """Повтор того же файла не создаёт второй копии."""
    monkeypatch.setattr("companion.channels.attachments.ATTACHMENT_DIR", str(tmp_path / "store"))
    folder = tmp_path / "arts"
    folder.mkdir()
    art = folder / "art.png"
    art.write_bytes(b"a")

    created = profiles.create_profile(db, "2B")
    profiles.import_references(db, int(created["id"]), [art])
    again = profiles.import_references(db, int(created["id"]), [art])

    assert again["reused"] == again["added"]
    assert again["references"] == 1
    assert len(list((tmp_path / "store").iterdir())) == 1


def test_an_unreadable_file_is_reported_not_hidden(
    db: sqlite3.Connection, fake_clip, tmp_path, monkeypatch
):
    """Непрочитанный файл — это запись в отчёте, а не тишина."""
    monkeypatch.setattr("companion.channels.attachments.ATTACHMENT_DIR", str(tmp_path / "store"))
    created = profiles.create_profile(db, "2B")
    result = profiles.import_references(db, int(created["id"]), [tmp_path / "нет-такого.png"])
    assert result["ok"] is False
    assert result["failed"]
    assert result["references"] == 0


def test_an_empty_file_is_refused(db: sqlite3.Connection, fake_clip, tmp_path, monkeypatch):
    """Пустой файл нечего запоминать."""
    monkeypatch.setattr("companion.channels.attachments.ATTACHMENT_DIR", str(tmp_path / "store"))
    empty = tmp_path / "empty.png"
    empty.write_bytes(b"")
    created = profiles.create_profile(db, "2B")
    result = profiles.import_references(db, int(created["id"]), [empty])
    assert result["ok"] is False
    assert "пустой" in result["failed"][0]


def test_files_cannot_be_imported_into_an_unknown_profile(db: sqlite3.Connection, tmp_path):
    """Нет образа — импортировать некуда."""
    art = tmp_path / "art.png"
    art.write_bytes(b"a")
    result = profiles.import_references(db, 4242, [art])
    assert result["ok"] is False


# --- проверка файла с диска --------------------------------------------------


def test_a_file_on_disk_is_checked_against_the_profiles(
    db: sqlite3.Connection, fake_clip, tmp_path
):
    """Файл, которого ещё нет в памяти, тоже можно узнать."""
    reference = _remember(db, b"a")
    created = profiles.create_profile(db, "2B")
    profiles.add_reference(db, int(created["id"]), reference)

    art = tmp_path / "art.png"
    art.write_bytes(b"b")
    result = profiles.check_file(db, art)
    assert result["ok"] is True
    assert result["matched"] is True
    assert result["checks"][0]["profile_name"] == "2B"


def test_a_foreign_file_is_not_a_match(db: sqlite3.Connection, fake_clip, tmp_path):
    """Чужой файл не приписывается ни одному образу."""
    reference = _remember(db, b"a")
    created = profiles.create_profile(db, "2B")
    profiles.add_reference(db, int(created["id"]), reference)

    art = tmp_path / "cat.png"
    art.write_bytes(b"d")
    result = profiles.check_file(db, art)
    assert result["ok"] is True
    assert result["matched"] is False


def test_a_missing_file_is_reported(db: sqlite3.Connection, tmp_path):
    """Нет файла — честное «не прочитался»."""
    result = profiles.check_file(db, tmp_path / "нет-такого.png")
    assert result["ok"] is False
    assert "не прочитался" in result["reason"]


def test_an_empty_file_is_reported(db: sqlite3.Connection, tmp_path):
    """Пустой файл проверять нечего."""
    empty = tmp_path / "empty.png"
    empty.write_bytes(b"")
    result = profiles.check_file(db, empty)
    assert result["ok"] is False
    assert "пустой" in result["reason"]


def test_without_a_fingerprint_there_is_no_answer(db: sqlite3.Connection, tmp_path, monkeypatch):
    """Нет CLIP — нет отпечатка, и образ об этом говорит прямо."""
    monkeypatch.setattr(clip, "embed_image", lambda data: None)
    art = tmp_path / "art.png"
    art.write_bytes(b"b")
    result = profiles.check_file(db, art)
    assert result["ok"] is False
    assert "CLIP" in result["reason"]


# --- автоматическое попадание в образ ----------------------------------------


def test_a_clear_match_joins_the_profile_by_itself(db: sqlite3.Connection, fake_clip):
    """Узнанная картинка попадает в образ сама: опоры растут без спроса."""
    # Картинка запоминается раньше образа: иначе образ появился бы после неё
    # и автодобавление уже отработало бы само.
    new = _remember(db, b"b")
    reference = _remember(db, b"a")
    created = profiles.create_profile(db, "2B")
    profiles.add_reference(db, int(created["id"]), reference)

    assigned = profiles.auto_assign(db, new, B)
    assert [item["profile_id"] for item in assigned] == [int(created["id"])]
    references = profiles.profile_references(db, int(created["id"]))
    assert new in [item["image_id"] for item in references]


def test_a_foreign_picture_does_not_join_the_profile(db: sqlite3.Connection, fake_clip):
    """Лишняя чужая картинка в опорах портит образ надолго."""
    reference = _remember(db, b"a")
    created = profiles.create_profile(db, "2B")
    profiles.add_reference(db, int(created["id"]), reference)

    foreign = _remember(db, b"d")
    assert profiles.auto_assign(db, foreign, D) == []
    references = profiles.profile_references(db, int(created["id"]))
    assert foreign not in [item["image_id"] for item in references]


def test_without_a_fingerprint_nothing_is_assigned(db: sqlite3.Connection, fake_clip):
    """Нет отпечатка — нет решения: иначе это была бы догадка."""
    reference = _remember(db, b"a")
    created = profiles.create_profile(db, "2B")
    profiles.add_reference(db, int(created["id"]), reference)

    assert profiles.auto_assign(db, 999, []) == []
