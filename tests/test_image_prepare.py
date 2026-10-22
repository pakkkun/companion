"""Картинка в Discord должна показываться картинкой, а не иконкой файла."""

from __future__ import annotations

import io

from companion.channels.attachments import prepare_image


def _webp() -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), (120, 30, 200)).save(buffer, format="WEBP")
    return buffer.getvalue()


def test_a_file_without_an_extension_gets_one():
    """Файл «x-HVJO915WEAAY5T6_3» Discord не считает картинкой."""
    data, name = prepare_image(b"\x89PNG\r\n\x1a\n", "image/png", "x-HVJO915WEAAY5T6_3")
    assert name.endswith(".jpg")
    assert data


def test_webp_is_turned_into_jpeg():
    """Discord не умеет встраивать webp: файл уходит, но без превью."""
    data, name = prepare_image(_webp(), "image/webp", "x-HVJO915WEAAY5T6_3")
    assert name.endswith(".jpg")
    from PIL import Image

    with Image.open(io.BytesIO(data)) as image:
        assert image.format == "JPEG"


def test_a_jpeg_is_left_alone():
    data, name = prepare_image(b"\xff\xd8\xff", "image/jpeg", "photo.jpg")
    assert name == "photo.jpg"
    assert data == b"\xff\xd8\xff"


def test_a_broken_image_is_not_lost():
    """Если перевести не вышло — отдаём как есть, а не теряем картинку."""
    data, name = prepare_image(b"not an image", "image/webp", "broken")
    assert data == b"not an image"
    assert name.endswith(".webp")
