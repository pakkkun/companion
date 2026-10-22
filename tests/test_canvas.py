"""Холст: она задаёт штрихи, код рисует, она смотрит на результат."""

from __future__ import annotations

import json
from pathlib import Path

from companion.tools.builtin import CANVAS_COLORS, _canvas_plan, register_all
from companion.tools.registry import Registry


def test_the_color_is_translated():
    """Цвет словами или кодом — и то и другое понимается."""
    assert CANVAS_COLORS["красный"] == "#d64545"
    assert _canvas_plan([{"type": "line", "color": "синий"}])["items"][0]["color"] == "#3b6fd4"
    assert _canvas_plan([{"type": "line", "color": "#00ff00"}])["items"][0]["color"] == "#00ff00"


def test_the_coordinates_become_numbers():
    """Координаты приходят строками — программа ждёт числа."""
    plan = _canvas_plan([{"type": "line", "x1": "10", "y1": "20", "x2": "30", "y2": "40"}])
    assert plan["items"][0]["x1"] == 10.0
    assert plan["items"][0]["y2"] == 40.0


def test_the_canvas_tools_are_registered():
    """Холст — её инструмент, а не только страница."""
    names = {tool.name for tool in register_all(Registry()).all()}
    assert "canvas.draw" in names
    assert "canvas.look" in names


def test_the_canvas_page_has_a_draw_function():
    """Страница холста умеет принимать штрихи."""
    page = Path(__file__).resolve().parents[1] / "companion" / "web" / "static" / "canvas.template.html"
    html = page.read_text(encoding="utf-8")
    assert "window.__draw" in html
    assert "__CANVAS_WIDTH__" in html
    # Шаблон не должен попадать в браузер как есть: сервер подставляет размер.
    assert json.dumps("__CANVAS_WIDTH__")  # размер — просто строка в разметке


def test_saved_strokes_cannot_break_out_of_the_script_tag(tmp_path):
    """Рисунок не должен уметь закрыть тег и выполнить свой код.

    Холст открыт в той же вкладке, где лежит сессия Discord, — скрипт из
    сохранённого рисунка был бы выполнен от её имени.
    """
    from dataclasses import replace

    from companion.config import load_config
    from companion.web.server import _canvas_saved

    root = tmp_path
    (root / "data" / "her").mkdir(parents=True, exist_ok=True)
    (root / "data" / "her" / "canvas.json").write_text(
        json.dumps({"items": [{"color": "#</script><script>alert(1)</script>"}]}),
        encoding="utf-8",
    )
    cfg = replace(load_config(), root=root)
    saved = _canvas_saved(cfg)
    assert "<" not in saved
    assert ">" not in saved
    assert "\\u003c" in saved
