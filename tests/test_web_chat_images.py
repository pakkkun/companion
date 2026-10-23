"""Веб-чат: картинки в истории и виджет слежения.

Сервер отдаёт картинки отдельным списком, а не заставляет панель выковыривать
путь из текста. Виджет не должен обещать кнопку, которая ничего не сделает.
"""

from __future__ import annotations

from types import SimpleNamespace

from companion.web.server import _image_paths, _watch_payload


def test_image_paths_are_taken_from_history_notes():
    text = (
        "смотри\n[картинка cat.png: кот на окне] "
        "(файл: data/attachments/cat.png)"
    )
    assert _image_paths(text) == ["data/attachments/cat.png"]


def test_image_paths_ignore_plain_text():
    assert _image_paths("просто сообщение без картинки") == []


class FakeWatcher:
    def __init__(self, *, on: bool = False, allowed: bool = True) -> None:
        self._on = on
        self._allowed = allowed

    def mode(self) -> dict:
        return {"on": self._on, "until": 123.0, "window": "Discord"}

    def enabled(self) -> bool:
        return self._allowed


class BrokenWatcher(FakeWatcher):
    def mode(self) -> dict:
        raise RuntimeError("state is broken")


def _cfg(live_enabled: bool = True):
    return SimpleNamespace(vision=SimpleNamespace(live_enabled=live_enabled))


def test_watch_widget_reports_the_current_mode():
    payload = _watch_payload(_cfg(), SimpleNamespace(watcher=FakeWatcher(on=True)))
    assert payload["available"] is True
    assert payload["on"] is True
    assert payload["until"] == 123.0
    assert payload["window"] == "Discord"


def test_watch_widget_is_unavailable_when_policy_forbids_screenshots():
    payload = _watch_payload(
        _cfg(), SimpleNamespace(watcher=FakeWatcher(allowed=False))
    )
    assert payload["available"] is False
    assert "политикой" in payload["reason"]


def test_watch_widget_is_unavailable_when_live_mode_is_off():
    payload = _watch_payload(
        _cfg(live_enabled=False), SimpleNamespace(watcher=FakeWatcher())
    )
    assert payload["available"] is False
    assert "конфиге" in payload["reason"]


def test_watch_widget_survives_broken_state():
    """Сломанное состояние не должно ронять /api/state и оставлять «проверяю…»."""
    payload = _watch_payload(_cfg(), SimpleNamespace(watcher=BrokenWatcher()))
    assert payload["available"] is False
    assert "не удалось" in payload["reason"]
