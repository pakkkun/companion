"""Поиск по памяти: гибрид из трёх сил.

Слово (FTS5) + важность + свежесть. Сверху — смысловой слой: находки не по
совпадению слов, а по близости векторов (см. `memory.semantics`).
"""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from typing import Any

from ..config import MemoryTiers, load_memory
from ..core.clock import local_stamp, seconds_since
from .images import always_images as _image_always
from .images import image_fragment, search_images
from .store import MemoryFragment, not_probe_sql

_STOP = {
    "и",
    "в",
    "на",
    "с",
    "не",
    "что",
    "как",
    "это",
    "какой",
    "ты",
    "я",
    "мне",
    "меня",
    "быть",
    "был",
    "была",
    "к",
    "по",
    "за",
    "но",
    "то",
    "же",
    "все",
    "уже",
    "ещё",
}


def _terms(query: str) -> list[str]:
    words = [w.strip(".,!?;:«»\"'()").lower() for w in query.split()]
    return [w for w in words if len(w) >= 3 and w not in _STOP][:6]


def _fts_available(conn: sqlite3.Connection) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='messages_fts'"
    ).fetchone()
    return row is not None


def search_messages(
    conn: sqlite3.Connection, query: str, limit: int = 8, days: int | None = None
) -> list[dict[str, Any]]:
    """Полнотекстовый поиск по репликам."""
    terms = _terms(query)
    if not terms or not _fts_available(conn):
        return []
    match = " OR ".join(terms)
    sql = f"""
        SELECT m.id, m.ts, m.role, m.text, m.emotion, m.meta,
               bm25(messages_fts) AS rank
        FROM messages_fts
        JOIN messages m ON m.id = messages_fts.rowid
        WHERE messages_fts MATCH ? AND {not_probe_sql("m")}
    """
    params: list[Any] = [match]
    if days:
        sql += " AND m.ts >= datetime('now', ?)"
        params.append(f"-{days} days")
    sql += " ORDER BY rank LIMIT ?"
    params.append(limit)
    try:
        return [dict(row) for row in conn.execute(sql, params).fetchall()]
    except sqlite3.OperationalError:
        return []


def score_fragment(row: dict[str, Any], now: datetime | None = None) -> float:
    """Итоговый вес: релевантность (rank) + важность + свежесть."""
    now = now or datetime.now(UTC)
    rank = abs(float(row.get("rank", 0.0) or 0.0))
    relevance = 1.0 / (1.0 + rank / 10.0)

    importance = 0.3
    if row.get("meta"):
        try:
            import json

            importance = float(json.loads(row["meta"]).get("importance", 0.3))
        except (ValueError, TypeError):
            importance = 0.3

    # Метка из базы — в UTC; если её не разобрать, считаем фрагмент старым.
    age_seconds = seconds_since(row.get("ts", ""), now)
    age_hours = 72.0 if age_seconds is None else age_seconds / 3600.0
    recency = 1.0 / (1.0 + age_hours / 48.0)

    return round(0.45 * relevance + 0.25 * importance + 0.30 * recency, 4)


def search_activities(
    conn: sqlite3.Connection, terms: list[str], limit: int = 5
) -> list[dict[str, Any]]:
    """Что она делала сама и что совпадает с вопросом.

    Это её биография из журнала: без неё на вопрос «чем ты занималась» она
    отвечает выдумкой, потому что больше неоткуда взяться.
    """
    if not terms:
        return []
    where = " OR ".join(["(target LIKE ? OR result LIKE ? OR note LIKE ?)"] * len(terms))
    params: list[Any] = []
    for term in terms:
        like = f"%{term}%"
        params += [like, like, like]
    try:
        return [
            dict(row)
            for row in conn.execute(
                f"SELECT id, ts, kind, target, result, note FROM activities "
                f"WHERE {where} ORDER BY ts DESC LIMIT ?",
                [*params, limit],
            ).fetchall()
        ]
    except sqlite3.OperationalError:
        return []


def recent_activities(conn: sqlite3.Connection, limit: int = 3) -> list[dict[str, Any]]:
    try:
        return [
            dict(row)
            for row in conn.execute(
                "SELECT id, ts, kind, target, result, note FROM activities "
                "ORDER BY ts DESC LIMIT ?",
                (limit,),
            ).fetchall()
        ]
    except sqlite3.OperationalError:
        return []


def _activity_fragment(row: dict[str, Any]) -> MemoryFragment:
    from ..autonomy.activities import describe_activity

    # В базе время в UTC, а человек думает в местном: показываем как есть.
    stamp = local_stamp(row.get("ts"))
    return MemoryFragment(
        kind="activity",
        # Итог не обрезаем заранее: починка старых repr-строк идёт при разборе,
    # и обрезка до него делает строку нечитаемой.
        text=describe_activity(str(row.get("target") or ""), str(row.get("result") or ""), stamp),
        score=score_fragment(row),
        ts=str(row.get("ts") or ""),
        source_id=row.get("id"),
    )


def _fact_fragment(fact: Any, score: float) -> MemoryFragment:
    # Пометка источника: прочитанное с экрана и услышанное от него — разные
    # вещи, и в разговоре она должна говорить об этом по-разному.
    source = str(fact["source"] or "") if _has_source(fact) else ""
    mark = " · с экрана" if source == "screen" else ""
    if _is_pinned(fact):
        mark += " 📌"
    return MemoryFragment(
        kind="fact",
        text=f"[{fact['subject']}{mark}] {fact['text']}",
        score=score,
        ts=str(fact["ts"] or ""),
        source_id=fact["id"],
    )


def _has_source(fact: Any) -> bool:
    """Есть ли в факте колонка источника: старая база могла её не иметь."""
    try:
        return "source" in fact.keys()  # type: ignore[union-attr]
    except AttributeError:
        return False


def _is_pinned(fact: Any) -> bool:
    """Закреплён ли факт: такие всегда перед глазами."""
    try:
        return bool(fact["pinned"])  # type: ignore[index]
    except (KeyError, IndexError, TypeError):
        return False


def _always_facts(conn: sqlite3.Connection, tiers: MemoryTiers) -> list[MemoryFragment]:
    """Факты, которые она помнит всегда: они в промпте независимо от запроса."""
    rows = conn.execute(
        """
        SELECT id, ts, text, subject, importance, source, pinned FROM facts
        WHERE superseded_by IS NULL AND subject != 'correction' AND retracted = 0
          AND (pinned = 1 OR importance >= ?)
        ORDER BY pinned DESC, importance DESC, id DESC LIMIT ?
        """,
        (tiers.always, tiers.always_items),
    ).fetchall()
    return [_fact_fragment(fact, 0.95) for fact in rows]


def _semantic_fragments(
    conn: sqlite3.Connection,
    query: str,
    *,
    limit: int,
    min_similarity: float,
    tiers: MemoryTiers,
    channel: str | None,
    chat_id: str | None,
) -> list[MemoryFragment]:
    """Находки по смыслу: то, что близко по вектору, а не по словам.

    Смысловой слой отвечает на вопросы, где слова не совпадают: «что он
    говорил про работу» находит факт, где слова «работы» нет.
    """
    if limit <= 0:
        return []
    from .semantics import search as semantic_search

    fragments: list[MemoryFragment] = []
    for hit in semantic_search(
        conn,
        query,
        limit=limit,
        min_similarity=min_similarity,
        channel=channel,
        chat_id=chat_id,
    ):
        if hit.get("kind") == "fact":
            # Ярусы памяти действуют и здесь: мусор в промпт не попадает.
            if float(hit.get("importance") or 0.0) < tiers.forget:
                continue
            similarity = float(hit.get("similarity") or 0.0)
            fragments.append(_fact_fragment(hit, round(0.30 + 0.45 * similarity, 3)))
            continue
        similarity = float(hit.get("similarity") or 0.0)
        speaker = "он" if hit.get("role") == "user" else "она"
        fragments.append(
            MemoryFragment(
                kind="message",
                text=f"{speaker}: {hit['text']}",
                score=round(0.30 + 0.45 * similarity, 3),
                ts=str(hit.get("ts", "")),
                source_id=hit.get("id"),
            )
        )
    return fragments


def retrieve(
    conn: sqlite3.Connection,
    query: str,
    *,
    limit: int = 8,
    channel: str | None = None,
    chat_id: str | None = None,
    tiers: MemoryTiers | None = None,
    image_limit: int = 3,
    image_always_limit: int = 2,
) -> list[MemoryFragment]:
    """Что она «помнит» по этому запросу: реплики + факты + картинки + дела.

    Факты и картинки приходят по ярусам: «помнит всегда» стоят в промпте
    независимо от запроса, маловажное — только если запрос его нашёл, а мусор
    (ниже порога забывания) не попадает в память вовсе.
    """
    config = load_memory()
    tiers = tiers or config.tiers()
    fragments: list[MemoryFragment] = []

    for row in search_messages(conn, query, limit=limit * 2):
        if channel and chat_id and (row.get("channel") != channel or row.get("chat_id") != chat_id):
            # личные переписки не подмешиваются в другие каналы
            continue
        # Чьи это слова — прямо в тексте: без пометки она принимает свои
        # реплики за слова собеседника.
        speaker = "он" if row.get("role") == "user" else "она"
        fragments.append(
            MemoryFragment(
                kind="message",
                text=f"{speaker}: {row['text']}",
                score=score_fragment(row),
                ts=str(row.get("ts", "")),
                source_id=row.get("id"),
            )
        )

    terms = _terms(query)
    if terms:
        # Поиск по началу слова: так «тишина» находит «тишину» — русская
        # морфология слишком богата для точного LIKE по словоформе.
        stem = terms[0][: max(4, len(terms[0]) - 2)]
        like = f"%{stem}%"
        facts = conn.execute(
            """
            SELECT id, ts, text, subject, importance, confidence, source, pinned
            FROM facts
            WHERE superseded_by IS NULL AND subject != 'correction' AND retracted = 0
              AND importance >= ? AND (text LIKE ? OR subject LIKE ?)
            ORDER BY pinned DESC, importance DESC LIMIT ?
            """,
            (tiers.forget, like, like, limit),
        ).fetchall()
        for fact in facts:
            fragments.append(
                _fact_fragment(fact, round(0.5 + 0.3 * float(fact["importance"] or 0.5), 3))
            )

        # Картинки ищутся по описанию и тегам: «тот эльф», «кухня», «кот».
        for row in search_images(
            conn, terms, limit=max(0, int(image_limit)), min_importance=tiers.forget
        ):
            fragments.append(
                image_fragment(
                    row,
                    round(0.48 + 0.3 * float(row.get("importance") or 0.5), 3),
                )
            )

    # её собственные дела: по совпадению с вопросом и просто последние.
    # Второе нужно, чтобы на «а ты?» ей было что вспомнить, даже когда слово
    # в журнале не встречается.
    for row in [*search_activities(conn, terms, limit=5), *recent_activities(conn, limit=2)]:
        fragments.append(_activity_fragment(row))

    # Смысловой слой: то, что близко по вектору, а не по словам. Идёт после
    # словесных находок, чтобы не вытеснять их из промпта.
    fragments.extend(
        _semantic_fragments(
            conn,
            query,
            limit=int(config.semantic_limit),
            min_similarity=float(config.min_similarity),
            tiers=tiers,
            channel=channel,
            chat_id=chat_id,
        )
    )

    fragments.sort(key=lambda f: f.score, reverse=True)

    # убираем дубли по тексту
    seen: set[str] = set()
    unique: list[MemoryFragment] = []
    for fragment in fragments:
        key = fragment.text[:80]
        if key in seen:
            continue
        seen.add(key)
        unique.append(fragment)
        if len(unique) >= limit:
            break

    # «Помнит всегда» идёт первым и не вытесняется находками: это её база,
    # а не ответ на текущий вопрос. Незабываемые картинки — такая же база.
    always_fragments = _always_facts(conn, tiers)
    if image_always_limit:
        for row in _image_always(conn, tiers.unforgettable, int(image_always_limit)):
            always_fragments.append(image_fragment(row, 0.93))
    always_seen = {fragment.text[:80] for fragment in always_fragments}
    return [
        *always_fragments,
        *[fragment for fragment in unique if fragment.text[:80] not in always_seen],
    ]
