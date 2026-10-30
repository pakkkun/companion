"""Инструмент одиночного чата: её собственные мысли."""

from __future__ import annotations

from typing import Any

from ..registry import READ, WRITE, Registry


def _register_solo(registry: Registry) -> None:
    @registry.tool(
        "solo.think",
        "Оставить мысль в своём одиночном чате: то, что она думает наедине с собой",
        {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "мысль от первого лица"},
                "topic": {"type": "string", "description": "о чём мысль"},
                "place": {"type": "string", "description": "где и когда она собирается писать"},
            },
            "required": ["text"],
        },
        policy=WRITE,
        tags=["autonomy"],
    )
    async def solo_think(
        text: str,
        topic: str = "",
        place: str = "",
        conn: Any = None,
        ctx: Any = None,
        **_: Any,
    ) -> dict[str, Any]:
        from ...solo import save_thought

        context = ctx or {}
        thought_id = save_thought(
            conn,
            text,
            topic=topic,
            place=place,
            source="dialog",
            channel=str(context.get("channel") or "dialog"),
            chat_id=str(context.get("chat_id") or ""),
        )
        return {"ok": True, "id": thought_id, "text": text}

    @registry.tool(
        "solo.read",
        "Прочитать свои последние мысли из одиночного чата",
        {
            "type": "object",
            "properties": {"limit": {"type": "integer", "description": "сколько мыслей"}},
        },
        policy=READ,
    )
    async def solo_read(limit: int = 5, conn: Any = None, **_: Any) -> list[dict[str, Any]]:
        from ...solo import recent_thoughts

        return recent_thoughts(conn, limit=max(1, int(limit)))
