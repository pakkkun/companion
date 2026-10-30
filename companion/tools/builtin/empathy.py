"""Инструмент чтения людей: как она их описывает."""

from __future__ import annotations

from typing import Any

from ...text import clamp
from ..registry import READ, Registry
from .common import activity_result_limit


def _register_empathy(registry: Registry) -> None:
    @registry.tool(
        "emotions.read",
        "Прочитать чувства людей в тексте: кто, что чувствует, насколько сильно.",
        {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "отрывок или сообщение целиком"},
                "source": {
                    "type": "string",
                    "description": "откуда это: книга, новость, его реплика, что угодно",
                },
            },
            "required": ["text"],
        },
        policy=READ,
    )
    async def emotions_read(
        text: str, source: str = "", conn: Any = None, ctx: Any = None, **_: Any
    ) -> dict[str, Any]:
        from ...empathy import read_people
        from ...memory.store import record_activity

        router = (ctx or {}).get("router")
        people, via = await read_people(text, router=router, context=source)
        summary = (
            ", ".join(f"{person.who} — {person.emotion} ({person.intensity:.2f})" for person in people)
            or "ничего явного"
        )
        if conn is not None:
            record_activity(
                conn,
                "notes",
                target="empathy",
                result=clamp(summary, activity_result_limit()),
                note=clamp(source or "текст", 60),
            )
        dominant = max(people, key=lambda person: person.intensity, default=None)
        return {
            "ok": True,
            "source": via,
            "people": [person.to_dict() for person in people],
            "dominant": dominant.to_dict() if dominant else None,
            "summary": summary,
        }
