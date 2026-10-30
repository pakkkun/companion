"""Инструмент наблюдения за машиной: нагрузка и датчики."""

from __future__ import annotations

from typing import Any

from ..registry import READ, Registry


def _register_machine(registry: Registry) -> None:
    @registry.tool(
        "machine.observe",
        "Посмотреть, что сейчас происходит на компьютере (окно, нагрузка, простой)",
        {"type": "object", "properties": {}},
        policy=READ,
    )
    async def machine_observe(conn: Any = None, **_: Any) -> dict[str, Any]:
        from ...machine.sensors import snapshot

        data = snapshot()
        from ...memory.store import record_activity

        record_activity(conn, "machine", target="observe", result=str(data.get("summary", "")))
        return data
