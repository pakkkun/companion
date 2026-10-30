"""Инструмент времени."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from ..registry import READ, Registry

WEEKDAYS = ("понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье")


def _register_clock(registry: Registry) -> None:
    @registry.tool(
        "clock.now",
        "Узнать местное время и день недели",
        {"type": "object", "properties": {}},
        policy=READ,
    )
    async def clock_now(**_: Any) -> dict[str, Any]:
        now = datetime.now()
        return {
            "time": now.strftime("%H:%M"),
            "date": now.strftime("%d.%m.%Y"),
            "weekday": WEEKDAYS[now.weekday()],
            "iso": now.isoformat(timespec="seconds"),
        }
