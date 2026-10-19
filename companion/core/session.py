"""Сессии: одна личность на много каналов.

Ключ сессии — пара (канал, чат). Одна и та же личность общается с человеком в вебе,
потом в телеграме, и это должен быть один и тот же человек в её памяти, а не двойка.
"""

from __future__ import annotations

import sqlite3
from dataclasses import asdict, dataclass
from typing import Any

from ..db.db import get_kv, set_kv

SESSIONS_KEY = "sessions:registry"
DEFAULT_PERSONA = "her"


@dataclass
class Session:
    channel: str
    chat_id: str
    persona_id: str = DEFAULT_PERSONA
    last_user_ts: str = ""
    turns: int = 0
    conversation: str = ""  # ключ диалога для транспорта OpenCode

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SessionRegistry:
    """Реестр сессий в одном ключе kv: их мало, писать в базу каждый раз незачем."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn
        import json

        raw = get_kv(conn, SESSIONS_KEY, "{}")
        self._sessions: dict[str, dict[str, Any]] = json.loads(raw) if raw else {}

    @staticmethod
    def key(channel: str, chat_id: str) -> str:
        return f"{channel}:{chat_id}"

    def get(self, channel: str, chat_id: str) -> Session:
        data = self._sessions.get(self.key(channel, chat_id))
        if not data:
            return Session(
                channel=channel, chat_id=chat_id, conversation=self.key(channel, chat_id)
            )
        return Session(**data)

    def save(self, session: Session) -> None:
        self._sessions[self.key(session.channel, session.chat_id)] = session.to_dict()
        import json

        set_kv(self.conn, SESSIONS_KEY, json.dumps(self._sessions, ensure_ascii=False))

    def register_turn(self, channel: str, chat_id: str, ts: str) -> Session:
        session = self.get(channel, chat_id)
        session.last_user_ts = ts
        session.turns += 1
        self.save(session)
        return session

    def all(self) -> list[Session]:
        return [Session(**data) for data in self._sessions.values()]
