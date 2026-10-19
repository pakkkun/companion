"""Извлечение фактов из диалога.

Одиннадцать слов «запомни» недостаточно: человек вспоминает о себе мимоходом.
Раз в N ходов короткая модель вычитывает последние реплики и вытаскивает факты.
"""

from __future__ import annotations

import logging
from typing import Any

from .store import add_fact, record_activity

log = logging.getLogger(__name__)

FACTS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "facts": {
            "type": "array",
            "description": "факты о человеке, которые понадобятся позже",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "факт коротко, своими словами"},
                    "subject": {
                        "type": "string",
                        "description": "user — факт о нём; her — только о ней самой; "
                        "relationship — про то, как вы с ним; project — про дело",
                    },
                    "importance": {"type": "number", "description": "0..1"},
                },
                "required": ["text", "subject", "importance"],
            },
        }
    },
    "required": ["facts"],
}

_MIN_LENGTH = 8
_MAX_LENGTH = 200


class FactExtractor:
    def __init__(self, router) -> None:  # noqa: ANN001 - Router
        self.router = router

    async def extract(self, conn, messages: list[dict[str, str]]) -> list[dict[str, Any]]:  # noqa: ANN001
        """Возвращает сохранённые факты. Ошибка модели не должна ломать диалог."""
        if not messages:
            return []
        transcript = "\n".join(
            f"{'Он' if item['role'] == 'user' else 'Она'}: {item['text']}" for item in messages
        )
        try:
            data = await self.router.structured(
                "autonomy",
                [
                    {
                        "role": "system",
                        "content": (
                            "Ты вытаскиваешь из разговора факты о человеке, которые пригодятся "
                            "в будущем: имя, привычки, предпочтения, важные события, обещания. "
                            "Только факты о нём. Строки «Он:» — его слова, строки «Она:» — её "
                            "собственные: не записывай то, что она говорит о себе (о том, какая "
                            "она, что она делает, чем она увлекается) — это не факты о нём. "
                            "subject — о ком факт: user, если факт про него (в том числе если "
                            "он это сказал о себе), relationship, если про то, как вы с ним, "
                            "her — только про неё саму. Не пиши мелочей и не повторяй то, что и "
                            "так очевидно из последней реплики. Если фактов нет — верни пустой "
                            "список."
                        ),
                    },
                    {"role": "user", "content": f"Разговор:\n{transcript}"},
                ],
                FACTS_SCHEMA,
            )
        except Exception as exc:  # noqa: BLE001
            log.info("Извлечение фактов не удалось: %s", type(exc).__name__)
            return []

        saved: list[dict[str, Any]] = []
        for item in (data.get("facts") or [])[:8]:
            if not isinstance(item, dict):
                continue
            text = str(item.get("text", "")).strip()
            if not (_MIN_LENGTH <= len(text) <= _MAX_LENGTH):
                continue
            subject = str(item.get("subject", "user")).strip() or "user"
            importance = max(0.0, min(1.0, float(item.get("importance", 0.6) or 0.6)))
            fact_id = add_fact(conn, text, subject=subject, importance=importance)
            saved.append({"id": fact_id, "text": text, "subject": subject})
        if saved:
            record_activity(conn, "notes", target="facts", result=f"запомнила {len(saved)}")
        return saved
