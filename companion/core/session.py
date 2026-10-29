"""Сессии: одна личность на много каналов.

Ключ сессии — пара (канал, чат). Одна и та же личность общается с человеком в вебе,
потом в телеграме, и это должен быть один и тот же человек в её памяти, а не двойка.

Раньше весь реестр лежал в одном ключе kv и перезаписывался целиком. Два
одновременных хода (человек в вебе и сообщение из Discord) затирали друг друга:
второй сохранял свою копию реестра целиком, и счётчик ходов первого терялся.
Теперь у каждой сессии свой ключ, а чтение и запись идут под замком и в одной
транзакции — параллельные ходы больше не мешают друг другу.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from dataclasses import asdict, dataclass
from typing import Any

from ..db.db import get_kv, set_kv, transaction

log = logging.getLogger(__name__)

# Старый общий ключ: после перехода на отдельные записи он пустой и удаляется.
SESSIONS_KEY = "sessions:registry"
# Список ключей сессий: по нему их перечисляют.
SESSIONS_INDEX = "sessions:index"
# Префикс отдельной записи сессии.
SESSION_PREFIX = "sessions:one:"
DEFAULT_PERSONA = "her"

# Поля сессии: лишние ключи из старых записей просто не берём.
_FIELDS = ("channel", "chat_id", "persona_id", "last_user_ts", "turns", "conversation")


@dataclass
class Session:
    channel: str
    chat_id: str
    persona_id: str = DEFAULT_PERSONA
    last_user_ts: str = ""
    turns: int = 0
    conversation: str = ""  # ключ диалога для истории и памяти

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _session_from(data: Any) -> Session | None:
    """Собрать сессию из записи. None — если запись не годится."""
    if not isinstance(data, dict):
        return None
    fields = {name: data[name] for name in _FIELDS if name in data}
    if "channel" not in fields or "chat_id" not in fields:
        return None
    return Session(**fields)


class SessionRegistry:
    """Реестр сессий: у каждой сессии своя запись в kv.

    Записи разнесены по ключам, поэтому ход в вебе не затирает ход в Discord.
    Замок нужен для чтения и записи внутри процесса: без него два хода,
    идущие одновременно, читали бы одну и ту же запись и теряли по одному
    счётчику.
    """

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn
        self._lock = threading.RLock()
        self._migrate_legacy()

    @staticmethod
    def key(channel: str, chat_id: str) -> str:
        """Логический ключ сессии: канал и беседа."""
        return f"{channel}:{chat_id}"

    @classmethod
    def _storage_key(cls, channel: str, chat_id: str) -> str:
        """Ключ записи сессии в kv."""
        return f"{SESSION_PREFIX}{channel}:{chat_id}"

    # --- чтение ---------------------------------------------------------------

    def get(self, channel: str, chat_id: str) -> Session:
        with self._lock:
            data = self._read(channel, chat_id)
        if data is None:
            return Session(
                channel=channel, chat_id=chat_id, conversation=self.key(channel, chat_id)
            )
        return data

    def all(self) -> list[Session]:
        with self._lock:
            out: list[Session] = []
            for key in self._index():
                raw = get_kv(self.conn, key)
                if not raw:
                    continue
                try:
                    data = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                session = _session_from(data)
                if session is not None:
                    out.append(session)
        return out

    def _read(self, channel: str, chat_id: str) -> Session | None:
        raw = get_kv(self.conn, self._storage_key(channel, chat_id))
        if not raw:
            return None
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return None
        return _session_from(data)

    def _index(self) -> list[str]:
        raw = get_kv(self.conn, SESSIONS_INDEX, "[]")
        try:
            keys = json.loads(raw) if raw else []
        except json.JSONDecodeError:
            return []
        if not isinstance(keys, list):
            return []
        return [str(key) for key in keys]

    # --- запись ---------------------------------------------------------------

    def save(self, session: Session) -> None:
        """Сохранить сессию. Запись своя — чужие сессии не затрагиваются."""
        with self._lock, transaction(self.conn):
            self._write(session)
            self._remember(session.channel, session.chat_id)

    def register_turn(self, channel: str, chat_id: str, ts: str) -> Session:
        """Засчитать ход: прочитать, увеличить и записать одной транзакцией.

        Читать и писать нужно вместе: если разделить, два одновременных хода
        прочитали бы одно и то же число и один счётчик потерялся бы.
        """
        with self._lock, transaction(self.conn):
            session = self._read(channel, chat_id)
            if session is None:
                session = Session(
                    channel=channel, chat_id=chat_id, conversation=self.key(channel, chat_id)
                )
            session.last_user_ts = ts
            session.turns += 1
            self._write(session)
            self._remember(channel, chat_id)
        return session

    def _write(self, session: Session) -> None:
        set_kv(
            self.conn,
            self._storage_key(session.channel, session.chat_id),
            json.dumps(session.to_dict(), ensure_ascii=False),
        )

    def _remember(self, channel: str, chat_id: str) -> None:
        """Держать список ключей сессий: по нему их перечисляют."""
        key = self._storage_key(channel, chat_id)
        keys = self._index()
        if key in keys:
            return
        keys.append(key)
        set_kv(self.conn, SESSIONS_INDEX, json.dumps(keys, ensure_ascii=False))

    # --- перенос со старого общего ключа ---------------------------------------

    def _migrate_legacy(self) -> None:
        """Разнести старый общий реестр по отдельным записям.

        Старый ключ хранил все сессии разом, поэтому обновления затирали друг
        друга. Переносим их один раз и удаляем старый ключ.
        """
        raw = get_kv(self.conn, SESSIONS_KEY)
        if not raw:
            return
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            data = {}
        moved = 0
        if isinstance(data, dict):
            with self._lock, transaction(self.conn):
                for item in data.values():
                    session = _session_from(item)
                    if session is None:
                        continue
                    if self._read(session.channel, session.chat_id) is None:
                        self._write(session)
                    self._remember(session.channel, session.chat_id)
                    moved += 1
                self.conn.execute("DELETE FROM kv WHERE key = ?", (SESSIONS_KEY,))
        log.info("Реестр сессий разнесён по ключам: %d", moved)


__all__ = [
    "DEFAULT_PERSONA",
    "SESSION_PREFIX",
    "SESSIONS_INDEX",
    "SESSIONS_KEY",
    "Session",
    "SessionRegistry",
]
