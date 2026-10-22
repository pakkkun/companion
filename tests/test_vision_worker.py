"""Тёплый работник зрения: OCR читает текст, модель — картинку.

Проверки не требуют наличия Windows OCR: если движка на машине нет, тест
пропускается, а сервис работает и без него.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from companion.machine.screen import read_text_in_image
from companion.machine.vision_worker import VisionWorker


@pytest.fixture()
def worker():
    instance = VisionWorker()
    if not instance.start():
        pytest.skip("Windows OCR на этой машине недоступен")
    yield instance
    instance.stop()


def test_the_worker_stays_alive(worker):
    """Один раз поднят — и дальше отвечает на запросы."""
    assert worker.ready
    assert worker.read_text(Path(__file__)).__class__ is str


def test_a_missing_file_does_not_kill_the_worker(worker):
    """Нет файла — движок отвечает ошибкой, но продолжает работать."""
    worker.read_text(Path("C:/нет/такого/файла.png"))
    assert worker.ready
    assert isinstance(worker.read_text(Path(__file__)), str)


def test_the_text_of_a_picture_is_read(worker, tmp_path: Path):
    """На картинке с нарисованным текстом OCR находит слова."""
    pytest.importorskip("PIL")
    from PIL import Image, ImageDraw, ImageFont

    # Имя латиницей: WinRT не любит не-ASCII пути.
    path = tmp_path / "words.png"
    image = Image.new("RGB", (900, 200), "white")
    draw = ImageDraw.Draw(image)
    font = None
    for name in ("arial.ttf", "segoeui.ttf", "tahoma.ttf"):
        try:
            font = ImageFont.truetype(f"C:/Windows/Fonts/{name}", 56)
            break
        except OSError:
            continue
    draw.text((20, 60), "Godfrey Icon", fill="black", font=font)
    image.save(path)

    text = worker.read_text(path)
    assert "godfrey" in text.lower() or "icon" in text.lower()


def test_the_helper_returns_text_or_nothing():
    """Картинки нет — пустая строка, а не исключение."""
    assert isinstance(read_text_in_image("C:/нет/такого/файла.png"), str)
