"""Общие помощники встроенных инструментов.

Здесь то, чем пользуются несколько доменов сразу: длина записи в журнале
деятельности и доступ к вкладкам браузера из контекста хода.
"""

from __future__ import annotations

from typing import Any

from ...config import load_limits


def activity_result_limit() -> int:
    """Сколько знаков её дела хранить в журнале.

    Обрезанная запись в панели читается как ошибка, а не как «там дальше ещё
    что-то», поэтому длина живёт в конфиге.
    """
    return load_limits().activity_result


def _tabs(ctx: Any) -> Any:
    """Вкладки браузера из контекста инструмента."""
    return (ctx or {}).get("tabs")
