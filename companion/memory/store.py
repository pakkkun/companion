"""Память: запись и чтение.

Три слоя, как в плане:
  L0 — окно диалога (последние реплики),
  L1 — эпизодическая (все обмены в SQLite),
  L2 — семантическая (факты о человеке и об отношениях).
"""

from __future__ import annotations

import json
import logging
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from ..config import load_memory
from ..db.db import record_message

log = logging.getLogger(__name__)

# Слова, которые делают реплику важной для памяти
_SIGNAL_WORDS = (
    "люблю",
    "ненавижу",
    "боюсь",
    "мечта",
    "план",
    "помни",
    "запомни",
    "всегда",
    "никогда",
    "родил",
    "умер",
    "работа",
    "здоровье",
    "имя",
    "зовут",
    "день рождения",
    "не люблю",
    "верю",
    "решил",
    "переехал",
    "проблема",
    "страшно",
    "рад",
)


# Реплики тестовых прогонов помечаются, а не удаляются: они остаются в базе,
# но не попадают ни в чат, ни в её память. Пометить можно и потом снять пометку.
PROBE_META_KEY = "probe"

# Отказы системы («модель недоступна», «внутри что-то сломалось») — тоже не её
# слова. Без пометки она читала их как собственные утверждения и верила им
# дальше: «у меня сломался ключ, я не могу говорить» — и потом молчала там,
# где говорить могла.
FALLBACK_META_KEY = "fallback"


# Условие SQL, отсекающее помеченные реплики от чтения.
def not_probe_sql(prefix: str = "") -> str:
    """Фильтр «не помечено как тестовое». С префиксом — если другая таблица."""
    col = f"{prefix}.meta" if prefix else "meta"
    return f"({col} IS NULL OR json_valid({col}) = 0 OR json_extract({col}, '$.probe') IS NOT 1)"


def not_fallback_sql(prefix: str = "") -> str:
    """Фильтр «не отказ системы». С префиксом — если другая таблица."""
    col = f"{prefix}.meta" if prefix else "meta"
    return (
        f"({col} IS NULL OR json_valid({col}) = 0 "
        f"OR json_extract({col}, '$.fallback') IS NOT 1)"
    )


def estimate_importance(text: str, role: str) -> float:
    """Грубая оценка важности реплики: длина + сигнальные слова + вопросы о человеке."""
    lowered = text.lower()
    score = 0.25
    if any(word in lowered for word in _SIGNAL_WORDS):
        score += 0.35
    if len(text) > 300:
        score += 0.15
    if role == "user" and text.strip().endswith("?"):
        score += 0.05
    if any(ch.isdigit() for ch in text):
        score += 0.05
    return round(min(score, 1.0), 3)


@dataclass
class MemoryFragment:
    """Фрагмент памяти, который попадает в промпт."""

    kind: str  # message | fact | activity
    text: str
    score: float
    ts: str = ""
    source_id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "text": self.text,
            "score": round(self.score, 3),
            "ts": self.ts,
            "id": self.source_id,
        }


# --- запись ----------------------------------------------------------------


def save_message(
    conn: sqlite3.Connection,
    *,
    channel: str,
    chat_id: str,
    role: str,
    text: str,
    pad: tuple[float, float, float] | None = None,
    emotion: str | None = None,
    intensity: float | None = None,
    persona_id: str = "her",
    meta: dict[str, Any] | None = None,
) -> int:
    """Записать реплику вместе с состоянием в момент её произнесения."""
    importance = estimate_importance(text, role)
    payload = dict(meta or {})
    payload["importance"] = importance
    message_id = record_message(
        conn,
        channel=channel,
        chat_id=chat_id,
        role=role,
        text=text,
        persona_id=persona_id,
        pad=pad,
        emotion=emotion,
        mood_intensity=intensity,
        meta=payload,
    )
    if load_memory().semantic_index_messages:
        _index_record(conn, "message", message_id, text)
    return message_id


def _index_record(conn: sqlite3.Connection, kind: str, record_id: int, text: str) -> None:
    """Положить запись в смысловой индекс.

    Индекс — ускоритель поиска: если он не считается, запись всё равно должна
    состояться. Поэтому ошибка здесь только в журнал.
    """
    if record_id <= 0:
        return
    try:
        from .semantics import index_text

        index_text(conn, kind, record_id, text)
    except Exception as exc:  # noqa: BLE001 - индекс не должен ломать запись
        log.debug("Запись в смысловой индекс не попала: %s", exc)


def mark_probe(conn: sqlite3.Connection, ids: list[int]) -> int:
    """Пометить реплики как тестовые. Ничего не удаляется — они просто не видны."""
    marked = 0
    for row_id in ids:
        row = conn.execute("SELECT meta FROM messages WHERE id = ?", (row_id,)).fetchone()
        if row is None:
            continue
        try:
            meta = json.loads(row["meta"] or "{}")
        except (TypeError, ValueError):
            meta = {}
        if not isinstance(meta, dict):
            meta = {}
        meta[PROBE_META_KEY] = True
        conn.execute(
            "UPDATE messages SET meta = ? WHERE id = ?",
            (json.dumps(meta, ensure_ascii=False), row_id),
        )
        marked += 1
    return marked


def _delivery_meta(row: sqlite3.Row) -> dict[str, Any]:
    """meta реплики: dict, даже если в базе лежит мусор."""
    try:
        meta = json.loads(row["meta"] or "{}")
    except (TypeError, ValueError):
        meta = {}
    return meta if isinstance(meta, dict) else {}


def mark_delivery_failed(
    conn: sqlite3.Connection,
    channel: str,
    chat_id: str,
    reason: str,
    message_id: int | None = None,
) -> int:
    """Пометить её реплику как недоставленную.

    Ответ может быть готов, но не дойти: Discord отклонил отправку. Панель
    не должна показывать такое сообщение как доставленное — поэтому в
    meta реплики появляется пометка, а сама реплика остаётся на месте.

    message_id — конкретная реплика. Без него берётся последняя: так было
    раньше, но при отложенной отправке это могла быть уже другая реплика.
    """
    if message_id is not None:
        row = conn.execute(
            "SELECT id, meta FROM messages WHERE id = ? AND role = 'her'",
            (message_id,),
        ).fetchone()
    else:
        row = conn.execute(
            "SELECT id, meta FROM messages WHERE channel = ? AND chat_id = ? AND role = 'her' "
            "ORDER BY id DESC LIMIT 1",
            (channel, chat_id),
        ).fetchone()
    if row is None:
        return 0
    meta = _delivery_meta(row)
    meta["delivery"] = "failed"
    meta["delivery_reason"] = reason[:200]
    conn.execute(
        "UPDATE messages SET meta = ? WHERE id = ?",
        (json.dumps(meta, ensure_ascii=False), row["id"]),
    )
    return 1


def mark_delivered(
    conn: sqlite3.Connection,
    channel: str,
    chat_id: str,
    message_id: int | None = None,
) -> int:
    """Снять пометку о недоставленности: реплика всё-таки ушла.

    Метка ставится, когда отправка сорвалась. Если реплику потом удалось
    отправить (из очереди), пометка обязана исчезнуть — иначе панель будет
    врать, что сообщение не дошло.
    """
    if message_id is not None:
        row = conn.execute(
            "SELECT id, meta FROM messages WHERE id = ? AND role = 'her'",
            (message_id,),
        ).fetchone()
    else:
        row = conn.execute(
            "SELECT id, meta FROM messages WHERE channel = ? AND chat_id = ? AND role = 'her' "
            "ORDER BY id DESC LIMIT 1",
            (channel, chat_id),
        ).fetchone()
    if row is None:
        return 0
    meta = _delivery_meta(row)
    if meta.get("delivery") != "failed":
        return 0
    meta.pop("delivery", None)
    meta.pop("delivery_reason", None)
    conn.execute(
        "UPDATE messages SET meta = ? WHERE id = ?",
        (json.dumps(meta, ensure_ascii=False), row["id"]),
    )
    return 1


def add_fact(
    conn: sqlite3.Connection,
    text: str,
    *,
    subject: str = "user",
    confidence: float = 0.7,
    importance: float = 0.6,
    source_message_id: int | None = None,
    pinned: bool = False,
    source: str = "",
) -> int:
    """Записать факт. source — откуда он: '' (разговор), 'screen', 'self'.

    «Кто» у факта приводится к известным значениям: иначе в памяти остаются
    подписи вроде «другой ИИ-агент», и модель читает их как правду о ней.
    Служебная метка «correction» — заметка о перекрытии — сохраняется как
    есть: это не факт, и в промпт ей нельзя.
    """
    from .audit import MARKER_SUBJECT, subject_of

    raw_subject = str(subject or "").strip().lower()
    subject = raw_subject if raw_subject == MARKER_SUBJECT else subject_of(subject)
    cur = conn.execute(
        """
        INSERT INTO facts(ts, subject, text, source_message_id, confidence, importance, pinned, source)
        VALUES (datetime('now'), ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            subject,
            text,
            source_message_id,
            confidence,
            importance,
            int(pinned),
            str(source or ""),
        ),
    )
    fact_id = int(cur.lastrowid or 0)
    _index_record(conn, "fact", fact_id, text)
    return fact_id


def set_profile(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute(
        "INSERT INTO profile(key, value, updated_at) VALUES (?, ?, datetime('now')) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
        (key, value),
    )


def record_activity(
    conn: sqlite3.Connection, kind: str, target: str = "", result: str = "", note: str = ""
) -> int:
    cur = conn.execute(
        "INSERT INTO activities(ts, kind, target, result, note) VALUES (datetime('now'), ?, ?, ?, ?)",
        (kind, target, result, note),
    )
    return int(cur.lastrowid or 0)


# --- чтение ----------------------------------------------------------------


def recent_messages(
    conn: sqlite3.Connection, channel: str, chat_id: str, limit: int = 20
) -> list[sqlite3.Row]:
    rows = conn.execute(
        f"""
        SELECT id, ts, role, text, emotion, mood_intensity, meta
        FROM messages
        WHERE channel = ? AND chat_id = ? AND {not_probe_sql()} AND {not_fallback_sql()}
        ORDER BY id DESC LIMIT ?
        """,
        (channel, chat_id, limit),
    ).fetchall()
    return list(reversed(rows))


def last_user_ts(conn: sqlite3.Connection) -> str | None:
    """Когда он говорил в последний раз — в любом канале.

    Он один и тот же человек: если он сейчас пишет в панели, то он не
    «отсутствует», даже если в конкретной беседе давно не появлялся.
    """
    row = conn.execute("SELECT MAX(ts) AS ts FROM messages WHERE role = 'user'").fetchone()
    return row["ts"] if row and row["ts"] else None


def recent_messages_anywhere(
    conn: sqlite3.Connection, limit: int = 20
) -> list[sqlite3.Row]:
    """Последние реплики по всем каналам сразу.

    Разговор идёт в Discord, а панель показывала только свою беседу — и
    «недавний диалог» выглядел застывшим, хотя реплики были рядом.
    """
    rows = conn.execute(
        f"""
        SELECT id, ts, role, text, channel, chat_id, emotion, mood_intensity, meta
        FROM messages
        WHERE {not_probe_sql()} AND {not_fallback_sql()}
        ORDER BY id DESC LIMIT ?
        """,
        (limit,),
    ).fetchall()
    return list(reversed(rows))


def list_facts(
    conn: sqlite3.Connection, limit: int = 100, subject: str | None = None
) -> list[dict[str, Any]]:
    where = ["superseded_by IS NULL", "retracted = 0"]
    params: list[Any] = []
    if subject:
        where.append("subject = ?")
        params.append(subject)
    else:
        # Служебные пометки о перекрытии — не факты: в аудит им нельзя.
        where.append("subject != 'correction'")
    params.append(limit)
    sql = f"SELECT * FROM facts WHERE {' AND '.join(where)} ORDER BY pinned DESC, importance DESC, id DESC LIMIT ?"
    return [dict(row) for row in conn.execute(sql, params).fetchall()]


def retract_fact(conn: sqlite3.Connection, fact_id: int) -> bool:
    """Перекрыть факт: он остаётся в базе, но в памяти его больше нет.

    Перекрытие человека: его решение, и ночная уборка его не отменит.
    """
    cur = conn.execute(
        "UPDATE facts SET pinned = 0, retracted = 1, retracted_by = '' WHERE id = ? AND retracted = 0",
        (int(fact_id),),
    )
    return bool(cur.rowcount)


def purge_fact(conn: sqlite3.Connection, fact_id: int) -> bool:
    """Удалить факт насовсем: из базы и из памяти."""
    cur = conn.execute("DELETE FROM facts WHERE id = ?", (int(fact_id),))
    return bool(cur.lastrowid or cur.rowcount)


def pin_fact(conn: sqlite3.Connection, fact_id: int, pinned: bool = True) -> bool:
    """Закрепить факт: он всегда перед глазами, независимо от важности.

    Без этого полка «помнит всегда» наполняется только порогом, а важное
    остаётся на полке «найдёт по запросу».
    """
    cur = conn.execute(
        "UPDATE facts SET pinned = ? WHERE id = ? AND retracted = 0",
        (1 if pinned else 0, int(fact_id)),
    )
    return bool(cur.rowcount)


def edit_fact(
    conn: sqlite3.Connection,
    fact_id: int,
    *,
    text: str | None = None,
    importance: float | None = None,
    pinned: bool | None = None,
) -> dict[str, Any]:
    """Править факт руками: текст, важность, закрепление.

    Правка человека — его решение: после неё факт получает источник
    «manual», и ночная уборка не перекроет его как неподтверждённый.
    Иначе исправленный вечером факт наутро снова исчезал бы из памяти.

    None — не трогать поле. Пустой текст — ошибка: факт без текста в
    памяти не нужен.
    """
    from ..config import load_limits

    row = conn.execute("SELECT * FROM facts WHERE id = ?", (int(fact_id),)).fetchone()
    if row is None:
        return {"ok": False, "reason": "нет такого факта"}
    fields: dict[str, Any] = {}
    if text is not None:
        clean = " ".join(str(text or "").split())
        if not clean:
            return {"ok": False, "reason": "факт не может быть пустым"}
        limit = int(load_limits().fact_text_max_chars)
        if len(clean) > limit:
            return {"ok": False, "reason": f"слишком длинный факт: максимум {limit} символов"}
        if clean != str(row["text"] or ""):
            fields["text"] = clean
            fields["source"] = "manual"
    if importance is not None:
        fields["importance"] = max(0.0, min(1.0, float(importance)))
    if pinned is not None:
        fields["pinned"] = 1 if pinned else 0
    if fields:
        sets = ", ".join(f"{key} = ?" for key in fields)
        conn.execute(
            f"UPDATE facts SET {sets} WHERE id = ?",  # noqa: S608 - поля из кода, не из ввода
            [*fields.values(), int(fact_id)],
        )
        # Правка возвращает факт в память: человек его починил, а не убрал.
        conn.execute(
            "UPDATE facts SET retracted = 0, retracted_by = '' "
            "WHERE id = ? AND retracted = 1",
            (int(fact_id),),
        )
    updated = conn.execute("SELECT * FROM facts WHERE id = ?", (int(fact_id),)).fetchone()
    return {"ok": True, "changed": bool(fields), "fact": dict(updated or {})}


def list_profile(conn: sqlite3.Connection) -> dict[str, str]:
    return {row["key"]: row["value"] for row in conn.execute("SELECT key, value FROM profile")}


def list_activities(
    conn: sqlite3.Connection, limit: int = 50, kind: str = ""
) -> list[dict[str, Any]]:
    from ..core.failures import is_technical_failure

    if kind:
        rows = conn.execute(
            "SELECT * FROM activities WHERE kind = ? ORDER BY id DESC LIMIT ?",
            (kind, limit),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM activities ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    # Провал — это запись аудита, а не её дело. В историю активности он не идёт.
    return [
        dict(row)
        for row in rows
        if not str(row["result"] or "").startswith("не вышло")
        and not is_technical_failure(row["result"])
    ]


def counts(conn: sqlite3.Connection) -> dict[str, int]:
    """Счётчики для панели памяти."""
    out: dict[str, int] = {}
    for table in ("messages", "facts", "activities", "episodes", "tool_audit"):
        row = conn.execute(f"SELECT COUNT(*) AS c FROM {table}").fetchone()
        out[table] = int(row["c"]) if row else 0
    return out


def message_meta(row: sqlite3.Row) -> dict[str, Any]:
    try:
        return json.loads(row["meta"] or "{}")
    except (json.JSONDecodeError, TypeError):
        return {}


def within_days(days: int) -> str:
    """Метка отсечения для SQL: база хранит время в UTC, и отсечка должна быть той же."""
    from ..core.clock import db_ts

    return db_ts(datetime.now(UTC) - timedelta(days=days))
