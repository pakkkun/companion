"""Внутренняя шина событий: один диалог -> поток в веб-интерфейс.

Адаптеры каналов (сейчас только веб) читают поток событий диалога и отдают их клиенту.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger(__name__)


@dataclass
class Event:
    """Событие диалога: задержка, кусок текста, вызов инструмента, финал."""

    type: str
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type, **self.data}


async def event_stream(queue: asyncio.Queue[Event]) -> AsyncIterator[Event]:
    while True:
        event = await queue.get()
        yield event
        if event.type in {"done", "error"}:
            break


class DialogueStream:
    """Очередь событий одного диалога. Пишет — Dialogue, читает — веб."""

    def __init__(self) -> None:
        self.queue: asyncio.Queue[Event] = asyncio.Queue()
        # Итоговая реплика: её нужно знать тому, кто доставит ход в канал,
        # даже если клиент уже отвалился и не дослушал поток.
        self.final_text: str = ""

    async def emit(self, event_type: str, **data: Any) -> None:
        await self.queue.put(Event(type=event_type, data=data))

    async def finish(self, **data: Any) -> None:
        self.final_text = str(data.get("text") or "")
        await self.emit("done", **data)

    async def fail(self, reason: str) -> None:
        await self.emit("error", reason=reason)
