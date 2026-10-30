"""Веб-сервер: маршруты, страница «о ней» и честные статусы.

Проверяется то, что можно проверить без живого сервиса: какие маршруты
зарегистрированы, как страница экранирует то, что пришло из базы, и что
панель не обещает того, чего нет (слежение, CLIP, OCR, бюджет).

Живой сервис не поднимается: `create_app` только собирает приложение, всё
тяжёлое происходит в `lifespan`, который здесь не вызывается.
"""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

import pytest

from companion.config import load_config
from companion.web import server


@pytest.fixture()
def cfg(tmp_path):
    """Конфиг с временными путями: живая база и папки не трогаются."""
    real = load_config()
    return replace(
        real,
        root=tmp_path,
        paths=replace(
            real.paths,
            data_dir=tmp_path,
            db_file=tmp_path / "companion.db",
            logs_dir=tmp_path / "logs",
        ),
    )


# --- маршруты ----------------------------------------------------------------


def test_the_app_is_created(cfg):
    """Приложение собирается и помнит своё состояние снаружи."""
    app = server.create_app(cfg)
    assert app.title == "Companion"
    assert app.state.companion_state["config"] is cfg


def test_the_main_routes_are_registered(cfg):
    """Главные маршруты панели на месте: без них панель мертва."""
    app = server.create_app(cfg)
    paths = {route.path for route in app.routes if hasattr(route, "path")}
    for expected in (
        "/api/health",
        "/api/chat",
        "/api/state",
        "/api/memory",
        "/api/images",
        "/api/facts",
        "/api/tools",
    ):
        assert expected in paths


def test_the_service_routes_are_registered(cfg):
    """Управление сервисом — тоже часть API."""
    app = server.create_app(cfg)
    paths = {route.path for route in app.routes if hasattr(route, "path")}
    assert "/api/service/restart" in paths
    assert "/api/service/stop" in paths


# --- кэш страниц -------------------------------------------------------------


def test_the_page_is_read_from_disk_once(tmp_path):
    """Панель открывают часто, а меняют редко: файл читается один раз."""
    page = tmp_path / "index.html"
    page.write_text("первая версия", encoding="utf-8")
    cache = server._PageCache()

    assert cache.read(page) == "первая версия"
    page.write_text("вторая версия", encoding="utf-8")
    # Время изменения совпало с точностью файловой системы — принудим кэш.
    cache._pages[str(page)] = (0.0, cache.read(page))
    assert cache.read(page) == "вторая версия"


def test_the_cache_notices_a_changed_file(tmp_path):
    """Файл изменился — страница перечитывается."""
    page = tmp_path / "index.html"
    page.write_text("первая", encoding="utf-8")
    cache = server._PageCache()
    assert cache.read(page) == "первая"

    import os
    import time

    page.write_text("вторая", encoding="utf-8")
    later = time.time() + 10
    os.utime(page, (later, later))
    assert cache.read(page) == "вторая"


# --- страница «о ней» --------------------------------------------------------


def test_the_canvas_is_escaped_for_the_script_tag(cfg):
    """JSON вставляется внутрь <script>: «<» должен стать escape-последовательностью."""
    folder = cfg.root / "data" / "her"
    folder.mkdir(parents=True)
    (folder / "canvas.json").write_text(
        json.dumps({"strokes": [{"color": "#</script><script>alert(1)</script>"}]}),
        encoding="utf-8",
    )
    saved = server._canvas_saved(cfg)
    assert "<" not in saved
    assert ">" not in saved
    assert "\\u003c" in saved


def test_without_a_canvas_there_is_nothing_to_restore(cfg):
    """Нет рисунка — в страницу идёт честный null."""
    assert server._canvas_saved(cfg) == "null"


def test_a_broken_canvas_file_does_not_break_the_page(cfg):
    """Битый JSON не должен ронять панель."""
    folder = cfg.root / "data" / "her"
    folder.mkdir(parents=True)
    (folder / "canvas.json").write_text("{не json", encoding="utf-8")
    assert server._canvas_saved(cfg) == "null"


def test_text_from_the_database_is_escaped():
    """Всё, что пришло из базы, — данные, а не разметка."""
    escaped = server._her_escape("<script>alert(1)</script>")
    assert "<" not in escaped
    assert ">" not in escaped
    assert "script" in escaped


def test_an_empty_list_says_so():
    """Пустой раздел говорит, что он пустой, а не выглядит сломанным."""
    html = server._her_list([], "Пока ничего.")
    assert "Пока ничего." in html
    assert "<ul>" not in html


def test_a_list_is_rendered_as_a_list():
    """Есть что показать — это список."""
    html = server._her_list(["<b>жирный</b>"], "Пока ничего.")
    assert html.count("<li>") == 1
    assert html.startswith("<ul>")
    assert html.endswith("</ul>")


# --- картинки в истории ------------------------------------------------------


def test_picture_paths_are_found_in_the_history():
    """К картинке в реплике ведёт служебная пометка с файлом."""
    text = "смотри (файл: data/attachments/one.png) и ещё (файл: data/attachments/two.png)"
    assert server._image_paths(text) == [
        "data/attachments/one.png",
        "data/attachments/two.png",
    ]


def test_a_reply_without_pictures_has_no_paths():
    """Обычная реплика — без картинок."""
    assert server._image_paths("просто слова") == []
    assert server._image_paths(None) == []


# --- состояние слежения ------------------------------------------------------


class _Watcher:
    """Следильщик, который отвечает как настоящий."""

    def __init__(self, allowed: bool = True, mode: dict[str, Any] | None = None) -> None:
        self.allowed = allowed
        self.mode_data = mode or {"on": True, "until": 123.0, "window": "Блокнот"}

    def mode(self) -> dict[str, Any]:
        return self.mode_data

    def enabled(self) -> bool:
        return self.allowed


class _Autonomy:
    def __init__(self, watcher: Any) -> None:
        self.watcher = watcher


def test_without_a_watcher_sight_is_not_available(cfg):
    """Слежения нет — виджет не должен обещать кнопку."""
    payload = server._watch_payload(cfg, _Autonomy(None))
    assert payload["available"] is False
    assert payload["on"] is False
    assert payload["reason"]


def test_a_running_watcher_is_available(cfg):
    """Слежение идёт и разрешено политикой — всё в порядке."""
    payload = server._watch_payload(cfg, _Autonomy(_Watcher()))
    assert payload["available"] is True
    assert payload["on"] is True
    assert payload["until"] == 123.0
    assert payload["window"] == "Блокнот"
    assert payload["reason"] == ""


def test_a_watcher_forbidden_by_policy_is_not_available(cfg):
    """Снимки запрещены политикой — кнопки быть не должно."""
    payload = server._watch_payload(cfg, _Autonomy(_Watcher(allowed=False)))
    assert payload["available"] is False
    assert "политикой" in payload["reason"]


def test_sight_turned_off_in_the_config_is_not_available(cfg):
    """Взгляд выключен в конфиге — виджет честно говорит об этом."""
    off = replace(cfg, vision=replace(cfg.vision, watch_enabled=False))
    payload = server._watch_payload(off, _Autonomy(_Watcher()))
    assert payload["available"] is False
    assert "конфиге" in payload["reason"]


def test_a_broken_watcher_does_not_break_the_panel(cfg):
    """Следильщик сломан — панель всё равно должна работать."""

    class Broken:
        def mode(self) -> dict[str, Any]:
            raise RuntimeError("сломалось")

    payload = server._watch_payload(cfg, _Autonomy(Broken()))
    assert payload["available"] is False
    assert payload["reason"]


# --- модели запросов ---------------------------------------------------------


def test_the_chat_request_has_defaults():
    """Клиент может прислать пустой чат — сервер поймёт."""
    request = server.ChatRequest()
    assert request.text == ""
    assert request.channel == "web"
    assert request.chat_id == "local"
    assert request.pictures == []


def test_the_picture_request_carries_the_description():
    """Описание картинки приезжает вместе с путём."""
    request = server.PictureRequest(path="data/attachments/x.png", description="кот")
    assert request.path == "data/attachments/x.png"
    assert request.description == "кот"
    assert request.mark == ""


def test_the_watch_request_defaults_to_on():
    """Кнопка слежения по умолчанию включает его."""
    request = server.WatchRequest()
    assert request.on is True
    assert request.minutes is None
    assert request.window == ""


def test_an_edit_request_leaves_untouched_fields_alone():
    """None — это «не трогать»: правится только то, что прислали."""
    request = server.FactEditRequest(text="новый текст")
    assert request.text == "новый текст"
    assert request.importance is None
    assert request.pinned is None


def test_the_fact_request_has_a_default_importance():
    """Факт без явной важности — обычной."""
    request = server.FactRequest(text="любит котов")
    assert request.subject == "user"
    assert request.importance == 0.6


# --- статусы для панели ------------------------------------------------------


def test_the_clip_status_is_always_readable():
    """Диагностика CLIP не должна падать ни при каком состоянии."""
    status = server._clip_status()
    assert "available" in status
    assert "loaded" in status


def test_the_ocr_status_is_always_readable():
    """Диагностика OCR — тоже просто словарь."""
    status = server._ocr_status()
    assert "available" in status
    assert "ready" in status


class _Usage:
    """Счётчики попыток: как у настоящего роутера."""

    def reset_if_needed(self) -> None:
        return None

    def hourly(self, role: str) -> int:
        return 3

    def daily(self, role: str) -> int:
        return 40


class _Router:
    """Роутер-заглушка: панели нужны только счётчики и последние вызовы."""

    def __init__(self) -> None:
        self.usage = _Usage()

    def alias_for(self, role: str) -> str:
        return "llmflare/minimax"

    def recent_calls(self, limit: int = 12) -> list[dict[str, Any]]:
        return [{"role": "chat", "alias": "llmflare/minimax"}]


def test_the_budget_shows_what_was_spent(cfg):
    """Панель показывает потраченную квоту: и за час, и за сутки."""
    cfg = replace(cfg, models={**cfg.models, "budgets": {"per_hour": {"chat": 60}, "per_day": {"chat": 600}}})
    spent = server._budget_spent(_Router(), cfg)
    assert spent["chat"]["hour"] == 3
    assert spent["chat"]["hour_limit"] == 60
    assert spent["chat"]["day"] == 40
    assert spent["chat"]["day_limit"] == 600


def test_a_broken_counter_does_not_break_the_panel(cfg):
    """Счётчики сломались — панель всё равно показывается."""

    class BrokenRouter:
        class usage:  # noqa: N801 - так выглядит заглушка
            @staticmethod
            def reset_if_needed() -> None:
                raise RuntimeError("сломалось")

    assert server._budget_spent(BrokenRouter(), cfg) == {}


def test_the_models_view_shows_who_answers(cfg):
    """Рядом с репликой видно, какая модель сказала эти слова."""
    view = server._models_view(cfg, _Router())
    assert "roles" in view
    assert view["recent"]
    for spec in view["roles"].values():
        assert "primary" in spec
        assert "fallbacks" in spec


# --- мелочи ------------------------------------------------------------------


def test_the_chat_id_is_normalised():
    """Внутри Discord беседа называется «discord:id», а панель шлёт голый id."""
    assert server._normalize_chat_id("discord", "123") == "discord:123"
    assert server._normalize_chat_id("discord", "discord:123") == "discord:123"
    # Веб-канал живёт как есть: придумывать префикс там нечего.
    assert server._normalize_chat_id("web", "local") == "local"


def test_the_uptime_is_readable():
    """Время работы показывается словами, а не числом секунд."""
    assert server._human_uptime(5) == "5 сек"
    assert server._human_uptime(3600) == "1 ч"
    assert server._human_uptime(3720) == "1 ч 2 мин"
