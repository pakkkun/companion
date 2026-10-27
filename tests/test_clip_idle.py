"""CLIP живёт в отдельном процессе и уходит, когда картинок нет.

Модель занимает около гигабайта RAM, а картинки приходят редко. Поэтому
работник поднимается по первому кадру и заканчивается после простоя:
процесс уходит — память уходит с ним.

Модель в тестах не поднимается: вместо неё работает крошечный скрипт,
который говорит на том же протоколе.
"""

from __future__ import annotations

import json
import sys
import time

from companion.config import load_clip
from companion.memory import clip

# Маленький работник: тот же протокол, но без Torch и весов.
STUB_WORKER = """
import json, sys

stdin = sys.stdin.buffer
stdout = sys.stdout.buffer
while True:
    header = stdin.read(4)
    if len(header) < 4:
        break
    size = int.from_bytes(header, "little")
    payload = stdin.read(size)
    reply = json.dumps({"vector": [0.5, 0.5, 0.5, 0.5]}).encode("utf-8")
    stdout.write(len(reply).to_bytes(4, "little"))
    stdout.write(reply)
    stdout.flush()
"""


class _FakeWorker:
    """Работник, которого можно остановить, не поднимая настоящий процесс."""

    def __init__(self) -> None:
        self.pid = 4242

    def poll(self) -> int | None:
        return None


def test_the_idle_rule_lives_in_the_config():
    """Правило выгрузки — в конфиге, а не в коде."""
    settings = load_clip()
    assert settings.idle_unload_minutes > 0
    assert settings.idle_check_seconds >= 5


def test_a_picture_is_answered_by_the_worker(monkeypatch, tmp_path):
    """Кадр уходит работнику, отпечаток приходит обратно."""
    monkeypatch.setenv("COMPANION_CLIP", "on")
    script = tmp_path / "stub_worker.py"
    script.write_text(STUB_WORKER, encoding="utf-8")
    monkeypatch.setattr(
        clip, "_worker_command", lambda: [sys.executable, str(script)]
    )
    try:
        assert clip.embed_image(b"picture") == [0.5, 0.5, 0.5, 0.5]
        assert clip.loaded() is True
    finally:
        clip.unload()


def test_unloading_stops_the_worker(monkeypatch):
    """Работник остановлен — память ушла вместе с процессом."""
    stopped = {"count": 0}

    def fake_stop() -> None:
        stopped["count"] += 1
        monkeypatch.setattr(clip, "_worker", None)

    monkeypatch.setattr(clip, "_worker", _FakeWorker())
    monkeypatch.setattr(clip, "_stop_worker", fake_stop)
    assert clip.loaded() is True
    assert clip.unload() is True
    assert stopped["count"] == 1
    assert clip.loaded() is False
    # Повторный вызов ничего не делает: работника уже нет.
    assert clip.unload() is False


def test_idle_is_counted_from_the_last_picture(monkeypatch):
    """Простой считается с последней картинки, а не с запуска."""
    monkeypatch.setattr(clip, "_last_used_at", time.monotonic() - 120.0, raising=False)
    assert clip.idle_seconds() >= 119.0


def test_the_worker_is_kept_while_it_is_being_used(monkeypatch):
    """Пока картинки идут, работник остаётся на месте."""
    monkeypatch.setattr(clip, "_worker", _FakeWorker())
    monkeypatch.setattr(clip, "_last_used_at", time.monotonic(), raising=False)
    monkeypatch.setattr(clip, "_idle_limit_seconds", lambda: 600.0)
    assert clip._maybe_unload() is False
    assert clip.loaded() is True


def test_the_worker_is_finished_after_the_idle(monkeypatch):
    """Простоя хватило — процесс закончен, память возвращена."""
    stopped = {"count": 0}

    def fake_stop() -> None:
        stopped["count"] += 1
        monkeypatch.setattr(clip, "_worker", None)

    monkeypatch.setattr(clip, "_worker", _FakeWorker())
    monkeypatch.setattr(clip, "_stop_worker", fake_stop)
    monkeypatch.setattr(clip, "_last_used_at", time.monotonic() - 3600.0, raising=False)
    monkeypatch.setattr(clip, "_idle_limit_seconds", lambda: 600.0)
    assert clip._maybe_unload() is True
    assert stopped["count"] == 1
    assert clip.loaded() is False


def test_a_zero_limit_means_never_unload(monkeypatch):
    """Ноль минут простоя — это «не выгружать», а не «выгружать сразу»."""
    monkeypatch.setattr(clip, "_worker", _FakeWorker())
    monkeypatch.setattr(clip, "_last_used_at", time.monotonic() - 100000.0, raising=False)
    monkeypatch.setattr(clip, "_idle_limit_seconds", lambda: 0.0)
    assert clip._maybe_unload() is False
    assert clip.loaded() is True


def test_a_dead_worker_is_replaced(monkeypatch, tmp_path):
    """Работник умер — следующего кадра ждёт новый, а не пустота."""
    monkeypatch.setenv("COMPANION_CLIP", "on")
    script = tmp_path / "stub_worker.py"
    script.write_text(STUB_WORKER, encoding="utf-8")
    monkeypatch.setattr(
        clip, "_worker_command", lambda: [sys.executable, str(script)]
    )
    try:
        assert clip.embed_image(b"picture") == [0.5, 0.5, 0.5, 0.5]
        first_pid = clip._worker.pid
        clip._stop_worker()
        assert clip.embed_image(b"picture") == [0.5, 0.5, 0.5, 0.5]
        assert clip._worker.pid != first_pid
    finally:
        clip.unload()


def test_the_answer_is_a_vector(monkeypatch, tmp_path):
    """Ответ разбирается как вектор, а не как текст."""
    monkeypatch.setenv("COMPANION_CLIP", "on")
    script = tmp_path / "stub_worker.py"
    script.write_text(STUB_WORKER, encoding="utf-8")
    monkeypatch.setattr(
        clip, "_worker_command", lambda: [sys.executable, str(script)]
    )
    try:
        vector = clip.embed_image(b"picture")
        assert isinstance(vector, list)
        assert all(isinstance(value, float) for value in vector)
        assert json.loads(json.dumps(vector)) == vector
    finally:
        clip.unload()
