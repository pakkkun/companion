"""Кэш страниц панели.

Панель открывают часто, а меняют редко: перечитывать файл с диска на каждый
запрос — лишняя работа. Кэш помнит текст и время изменения файла: файл
перечитывается только тогда, когда он действительно изменился.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from companion.web.server import _PageCache


def test_cache_returns_the_same_text(tmp_path):
    page = tmp_path / "index.html"
    page.write_text("привет", encoding="utf-8")
    cache = _PageCache()
    assert cache.read(page) == "привет"
    assert cache.read(page) == "привет"


def test_cache_reuses_the_text_while_the_file_is_unchanged(tmp_path, monkeypatch):
    """Пока файл не менялся, с диска его не читают заново."""
    page = tmp_path / "index.html"
    page.write_text("привет", encoding="utf-8")
    cache = _PageCache()
    cache.read(page)

    reads: list[Path] = []
    original = Path.read_text

    def counted(self, *args, **kwargs):
        reads.append(self)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", counted)
    assert cache.read(page) == "привет"
    assert reads == []


def test_cache_notices_a_changed_file(tmp_path):
    """Файл изменился — страница должна обновиться."""
    page = tmp_path / "index.html"
    page.write_text("привет", encoding="utf-8")
    cache = _PageCache()
    assert cache.read(page) == "привет"

    page.write_text("пока", encoding="utf-8")
    # Время изменения должно отличаться: на быстрой машине две записи
    # укладываются в одну секунту.
    stamp = time.time() + 5
    os.utime(page, (stamp, stamp))
    assert cache.read(page) == "пока"
