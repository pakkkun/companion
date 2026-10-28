"""Цветовая гамма картинки: второй признак образа.

Палитра — это гистограмма HSV: оттенок (12 корзин по 30 градусов),
насыщенность (3 корзины) и яркость (3 корзины). Сравнение — пересечение
гистограмм: от 0 (ничего общего) до 1 (одна и та же гамма).

Замеры, которые определили устройство палитры, живут в модуле
``companion.memory.profiles``; здесь проверяется сама арифметика.
"""

from __future__ import annotations

import io

import pytest
from PIL import Image

from companion.memory import palette


@pytest.fixture()
def db(tmp_path):
    """Пустая база: палитра хранится рядом с картинками."""
    from companion.db.db import connect, init_db

    conn = connect(tmp_path / "palette.db")
    init_db(conn)
    yield conn
    conn.close()


def _insert_image(conn, tmp_path) -> int:
    """Запись о картинке с настоящим файлом: досчёт пропускает битые ссылки."""
    picture = tmp_path / "a.png"
    picture.write_bytes(_png((20, 120, 40)))
    cur = conn.execute(
        "INSERT INTO attachments(ts, path, filename) VALUES (datetime('now'), ?, 'a.png')",
        (str(picture),),
    )
    return int(cur.lastrowid or 0)


def _png(color: tuple[int, int, int]) -> bytes:
    """Картинка одного цвета в виде PNG."""
    buffer = io.BytesIO()
    Image.new("RGB", (64, 64), color).save(buffer, format="PNG")
    return buffer.getvalue()


def test_a_palette_has_a_fixed_number_of_bins():
    """Размер палитры не меняется: иначе старые и новые не сравнимы."""
    values = palette.histogram(_png((255, 0, 0)))
    assert values is not None
    assert len(values) == palette.DIM == 108


def test_a_palette_is_normalised():
    """Корзины — доли, а не количества пикселей: иначе размер влияет."""
    values = palette.histogram(_png((255, 0, 0)))
    assert values is not None
    assert sum(values) == pytest.approx(1.0, abs=1e-6)
    assert max(values) == pytest.approx(1.0, abs=1e-6)


def test_broken_pictures_do_not_break_the_palette():
    """Мусор в файле — не повод уронить память."""
    assert palette.histogram(b"") is None
    assert palette.histogram(b"not an image at all") is None


def test_the_same_colour_gives_the_same_palette():
    values = palette.histogram(_png((255, 0, 0)))
    other = palette.histogram(_png((255, 0, 0)))
    assert values is not None and other is not None
    assert palette.similarity(values, other) == pytest.approx(1.0, abs=1e-6)


def test_different_colours_do_not_intersect():
    """Красный и зелёный не пересекаются: это разные миры."""
    red = palette.histogram(_png((255, 0, 0)))
    green = palette.histogram(_png((0, 255, 0)))
    assert red is not None and green is not None
    assert palette.similarity(red, green) == pytest.approx(0.0, abs=1e-6)


def test_an_empty_palette_is_not_similar_to_anything():
    """Пустой палитре нечего сравнивать."""
    assert palette.similarity([], [1.0]) == 0.0
    assert palette.similarity([1.0], [1.0, 2.0]) == 0.0


def test_the_centroid_is_the_average_of_the_palettes():
    """Центроид — «гамма образа»: среднее по опорам, снова нормированное."""
    first = [1.0] + [0.0] * 107
    second = [0.0, 1.0] + [0.0] * 106
    center = palette.centroid([first, second])
    assert center[0] == pytest.approx(0.5, abs=1e-6)
    assert center[1] == pytest.approx(0.5, abs=1e-6)
    assert sum(center) == pytest.approx(1.0, abs=1e-6)


def test_an_empty_centroid_is_empty():
    assert palette.centroid([]) == []


def test_a_palette_survives_the_database(db, tmp_path):
    """Палитра лежит в базе рядом с картинкой."""
    conn = db
    image_id = _insert_image(conn, tmp_path)
    values = palette.histogram(_png((20, 120, 40)))
    assert values is not None
    palette.save(conn, image_id, values)

    loaded = palette.get(conn, image_id)
    assert loaded is not None
    assert len(loaded) == palette.DIM
    assert palette.similarity(loaded, values) == pytest.approx(1.0, abs=1e-6)


def test_a_palette_of_another_model_is_not_used(db, tmp_path):
    """Отпечаток чужой модели нельзя использовать: он про другое."""
    conn = db
    image_id = _insert_image(conn, tmp_path)
    values = palette.histogram(_png((20, 120, 40)))
    assert values is not None
    palette.save(conn, image_id, values)
    conn.execute("UPDATE image_palettes SET model = 'other/model'")
    assert palette.get(conn, image_id) is None


def test_missing_palettes_are_listed(db, tmp_path):
    """Картинки без палитры видно: их можно досчитать."""
    conn = db
    first = _insert_image(conn, tmp_path)
    second = _insert_image(conn, tmp_path)
    values = palette.histogram(_png((20, 120, 40)))
    assert values is not None
    palette.save(conn, first, values)
    missing = palette.missing(conn)
    assert [item["id"] for item in missing] == [second]


def test_broken_pictures_are_not_offered_for_counting(db, tmp_path):
    """Запись, чей файл исчез, досчёту не подлежит: считать нечего.

    Иначе досчёт застревал бы на битой записи и до живых картинок не
    доходил.
    """
    conn = db
    alive = _insert_image(conn, tmp_path)
    broken = _insert_image(conn, tmp_path)
    conn.execute(
        "UPDATE attachments SET path = ? WHERE id = ?",
        (str(tmp_path / "нет-такого.png"), broken),
    )
    missing = palette.missing(conn)
    assert [item["id"] for item in missing] == [alive]


def test_old_pictures_get_their_palette_counted(db, tmp_path, monkeypatch):
    """Картинки, сохранённые до появления палитры, досчитываются при старте.

    Без этого локация осталась бы без гаммы — и образ-локация не узнал бы её
    никогда.
    """
    from companion.memory import images

    picture = tmp_path / "old.png"
    picture.write_bytes(_png((20, 120, 40)))
    conn = db
    cur = conn.execute(
        "INSERT INTO attachments(ts, path, filename) VALUES (datetime('now'), ?, 'old.png')",
        (str(picture),),
    )
    image_id = int(cur.lastrowid or 0)
    assert palette.get(conn, image_id) is None

    done = images.remember_missing_palettes(conn, limit=10)
    assert done == 1
    values = palette.get(conn, image_id)
    assert values is not None
    assert len(values) == palette.DIM


def test_the_colour_is_named_in_russian():
    """Гамма словами: чтобы Зера могла сказать «тёмно-зелёный»."""
    values = palette.histogram(_png((255, 0, 0)))
    assert values is not None
    assert palette.describe(values) == "красный"

    green = palette.histogram(_png((0, 90, 0)))
    assert green is not None
    assert "зелён" in palette.describe(green)

    grey = palette.histogram(_png((128, 128, 128)))
    assert grey is not None
    assert palette.describe(grey) == "серый"


def test_an_empty_palette_has_no_description():
    assert palette.describe([]) == ""
