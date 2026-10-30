"""База знаний: то, что она подметила сама.

Отличие от фактов: факт — «про него» (его имя, его привычки), знание — «про то,
что она увидела и записала» (какое оружие в руках, что за картинка, какая музыка).
Знания живут во вкладках, а вкладки — дерево: категория может лежать в другой
категории, как папка в папке.

Проверяет она их сама: запись либо обновляет уже известное, либо встаёт рядом,
а разбор базы (что устарело, что лежит не в той вкладке) она делает во сне и в
своём досуге.
"""

from __future__ import annotations

import logging
import sqlite3
from datetime import UTC, datetime
from typing import Any

from ..db.db import run_db
from .images import record_images

log = logging.getLogger(__name__)

# Сколько записей и вкладок может быть, чтобы база не разрослась.
MAX_RECORDS = 200
MAX_CATEGORIES = 60


def _now() -> str:
    return datetime.now(UTC).replace(tzinfo=None).isoformat(sep=" ", timespec="seconds")


# --- вкладки -------------------------------------------------------------------


def list_categories(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Все вкладки с путём: «Игры / Elden Ring»."""
    rows = conn.execute(
        "SELECT id, parent_id, name, ts, updated_at FROM knowledge_categories ORDER BY id"
    ).fetchall()
    by_id = {int(row["id"]): dict(row) for row in rows}
    counts = {
        int(row["category_id"]): int(row["c"])
        for row in conn.execute(
            "SELECT category_id, COUNT(*) AS c FROM knowledge "
            "WHERE category_id IS NOT NULL GROUP BY category_id"
        ).fetchall()
    }

    def path_of(item: dict[str, Any]) -> str:
        parts = [str(item.get("name") or "")]
        parent = item.get("parent_id")
        guard = 0
        while parent and guard < 12:
            guard += 1
            parent_row = by_id.get(int(parent))
            if not parent_row:
                break
            parts.append(str(parent_row.get("name") or ""))
            parent = parent_row.get("parent_id")
        return " / ".join(reversed(parts))

    out: list[dict[str, Any]] = []
    for item in by_id.values():
        out.append(
            {
                "id": int(item["id"]),
                "name": str(item["name"]),
                "parent_id": int(item["parent_id"]) if item["parent_id"] else 0,
                "path": path_of(item),
                "records": counts.get(int(item["id"]), 0),
                "ts": str(item["ts"] or ""),
            }
        )
    out.sort(key=lambda item: item["path"])
    return out


def find_category(conn: sqlite3.Connection, path: str) -> dict[str, Any] | None:
    """Найти вкладку по пути («Игры / Elden Ring») или по имени."""
    wanted = " / ".join(part.strip() for part in str(path or "").split("/") if part.strip())
    if not wanted:
        return None
    wanted_key = wanted.casefold()
    for item in list_categories(conn):
        if item["path"].casefold() == wanted_key or item["name"].casefold() == wanted_key:
            return item
    return None


def ensure_category(
    conn: sqlite3.Connection, path: str, *, parent: str = ""
) -> dict[str, Any] | None:
    """Найти вкладку или создать (и её родителей, если их нет).

    Путь может быть «Игры / Elden Ring» — тогда создадутся обе папки ✓.
    """
    parts = [part.strip() for part in str(path or "").split("/") if part.strip()]
    parent_row = None
    if parent:
        parent_row = find_category(conn, parent)
        if parent_row is None:
            parent_row = ensure_category(conn, parent)
    parent_id = int(parent_row["id"]) if parent_row else None
    current = parent_id
    last: dict[str, Any] | None = None
    for name in parts:
        existing = None
        for item in list_categories(conn):
            if (
                item["name"].casefold() == name.casefold()
                and (item["parent_id"] or 0) == (current or 0)
            ):
                existing = item
                break
        if existing is None:
            total = int(
                conn.execute("SELECT COUNT(*) AS c FROM knowledge_categories").fetchone()["c"]
            )
            if total >= MAX_CATEGORIES:
                log.info("Вкладок уже %d, новую не создаю", total)
                return last
            stamp = _now()
            cur = conn.execute(
                "INSERT INTO knowledge_categories(parent_id, name, ts, updated_at) "
                "VALUES (?, ?, ?, ?)",
                (current, name, stamp, stamp),
            )
            existing = {"id": int(cur.lastrowid or 0), "name": name, "parent_id": current}
        current = int(existing["id"])
        last = existing
    return last


def move_category(
    conn: sqlite3.Connection, category_id: int, parent_id: int | None
) -> bool:
    """Переложить вкладку в другую (как папку в папку)."""
    if int(category_id) == int(parent_id or 0):
        return False
    cur = conn.execute(
        "UPDATE knowledge_categories SET parent_id = ?, updated_at = ? WHERE id = ?",
        (parent_id, _now(), int(category_id)),
    )
    return bool(cur.rowcount)


# --- записи --------------------------------------------------------------------


def list_records(
    conn: sqlite3.Connection, *, category_id: int | None = None, limit: int = 50,
    offset: int = 0, source: str = "", min_confidence: float | None = None,
) -> list[dict[str, Any]]:
    """Записи знаний (по вкладке или все).

    Поддерживает пагинацию (limit/offset), фильтр по источнику (source) и
    минимальной важности (min_confidence).
    """
    base = "FROM knowledge"
    conditions: list[str] = []
    params: list[Any] = []
    if category_id is not None:
        conditions.append("category_id = ?")
        params.append(int(category_id))
    if source:
        conditions.append("source = ?")
        params.append(str(source))
    if min_confidence is not None:
        conditions.append("confidence >= ?")
        params.append(float(min_confidence))
    if conditions:
        base += " WHERE " + " AND ".join(conditions)
    base += " ORDER BY ts DESC LIMIT ? OFFSET ?"
    params += [int(limit), int(offset)]
    rows = conn.execute(
        f"SELECT id, category_id, title, text, source, confidence, checked_at, ts {base}",
        params,
    ).fetchall()
    paths = {item["id"]: item["path"] for item in list_categories(conn)}
    # Картинки — одним запросом на весь список: у записи о кадре экрана должен
    # быть сам кадр, иначе «что он играл» остаётся словами без образа.
    images = record_images(conn, [int(row["id"]) for row in rows])
    out: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        item["category_path"] = paths.get(int(item.get("category_id") or 0), "")
        item["images"] = images.get(int(item["id"]), [])
        out.append(item)
    return out


def search_records(
    conn: sqlite3.Connection, query: str, limit: int = 10, offset: int = 0
) -> list[dict[str, Any]]:
    """Найти записи по словам."""
    words = [word for word in str(query or "").lower().split() if len(word) >= 3]
    rows = list_records(conn, limit=500)
    if not words:
        return rows[offset : offset + limit]
    scored: list[tuple[int, dict[str, Any]]] = []
    for item in rows:
        haystack = f"{item['title']} {item['text']} {item.get('category_path', '')}".lower()
        hits = sum(1 for word in words if word in haystack)
        if hits:
            scored.append((hits, item))
    scored.sort(key=lambda pair: -pair[0])
    return [item for _, item in scored[offset : offset + limit]]


def _words(title: str, text: str) -> set[str]:
    """Значимые слова записи: короткие не берём — они и так везде."""
    return {word for word in f"{title} {text}".lower().split() if len(word) >= 4}


def _similarity(first: tuple[str, str], second: tuple[str, str]) -> float:
    """Насколько две записи про одно и то же (по словам).

    Смысловое сравнение делает модель (в инструменте), а это — страховка в
    самом хранилище: база не должна пухнуть от повторов.
    """
    left = _words(*first)
    right = _words(*second)
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def find_twin(conn: sqlite3.Connection, title: str, text: str) -> dict[str, Any] | None:
    """Есть ли уже такая запись — по словам."""
    best: tuple[float, dict[str, Any]] | None = None
    for item in list_records(conn, limit=200):
        share = _similarity((title, text), (str(item["title"]), str(item["text"])))
        if best is None or share > best[0]:
            best = (share, item)
    if best and best[0] >= 0.6:
        return best[1]
    return None


def merge_duplicate_tabs(conn: sqlite3.Connection) -> int:
    """Слить одинаковые вкладки: одна и та же папка под двумя именами — мусор.

    Возвращает, сколько вкладок слито. Записи и вложенные вкладки переезжают
    в ту, что осталась, — ничего не пропадает.
    """
    rows = conn.execute(
        "SELECT id, parent_id, name FROM knowledge_categories ORDER BY id"
    ).fetchall()
    seen: dict[tuple[int, str], int] = {}
    merged = 0
    for row in rows:
        key = (int(row["parent_id"] or 0), str(row["name"] or "").strip().casefold())
        if not key[1]:
            continue
        if key in seen:
            keep = seen[key]
            conn.execute(
                "UPDATE knowledge SET category_id = ? WHERE category_id = ?",
                (keep, int(row["id"])),
            )
            conn.execute(
                "UPDATE knowledge_categories SET parent_id = ? WHERE parent_id = ?",
                (keep, int(row["id"])),
            )
            conn.execute("DELETE FROM knowledge_categories WHERE id = ?", (int(row["id"]),))
            merged += 1
        else:
            seen[key] = int(row["id"])
    return merged


def find_by_title(conn: sqlite3.Connection, title: str) -> dict[str, Any] | None:
    """Запись с точно таким заголовком.

    Нужна там, где запись обновляется на месте: кадр экрана меняется, а
    запись должна остаться одна, а не множиться.
    """
    wanted = str(title or "").strip().casefold()
    if not wanted:
        return None
    for item in list_records(conn, limit=200):
        if str(item.get("title") or "").strip().casefold() == wanted:
            return item
    return None


def write_record(
    conn: sqlite3.Connection,
    *,
    title: str,
    text: str,
    category_id: int | None = None,
    source: str = "",
    confidence: float = 0.6,
    record_id: int | None = None,
) -> dict[str, Any]:
    """Записать знание (или обновить существующее).

    Если такой записи уже нет, но есть почти такая же — обновляется она,
    а не заводится вторая: база знаний не должна пухнуть от повторов.
    """
    stamp = _now()
    if not record_id:
        twin = find_twin(conn, title, text)
        if twin is not None:
            record_id = int(twin["id"])
            if category_id is None:
                category_id = int(twin.get("category_id") or 0) or None
            if not source:
                source = str(twin.get("source") or "")
    if record_id:
        conn.execute(
            "UPDATE knowledge SET title = ?, text = ?, category_id = ?, source = ?, "
            "confidence = ?, checked_at = ? WHERE id = ?",
            (title, text, category_id, source, float(confidence), stamp, int(record_id)),
        )
        return {"ok": True, "id": int(record_id), "updated": True}
    total = int(conn.execute("SELECT COUNT(*) AS c FROM knowledge").fetchone()["c"])
    if total >= MAX_RECORDS:
        log.info("Записей уже %d, новую не пишу", total)
        return {"ok": False, "reason": f"в базе уже {total} записей"}
    cur = conn.execute(
        "INSERT INTO knowledge(category_id, title, text, source, confidence, checked_at, ts) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (category_id, title, text, source, float(confidence), stamp, stamp),
    )
    return {"ok": True, "id": int(cur.lastrowid or 0), "updated": False}


def delete_record(conn: sqlite3.Connection, record_id: int) -> bool:
    """Убрать знание: оно больше не верно.

    Связь с картинкой уходит вместе с записью, иначе в памяти остаётся кадр,
    который ни к чему не относится. Сам файл не трогаем: он может быть
    привязан к другому знанию или к сообщению.
    """
    conn.execute(
        "DELETE FROM image_links WHERE kind = 'knowledge' AND target_id = ?",
        (int(record_id),),
    )
    cur = conn.execute("DELETE FROM knowledge WHERE id = ?", (int(record_id),))
    return bool(cur.rowcount)


def move_record(
    conn: sqlite3.Connection, record_id: int, category_id: int | None
) -> bool:
    """Переложить запись в другую вкладку."""
    cur = conn.execute(
        "UPDATE knowledge SET category_id = ?, checked_at = ? WHERE id = ?",
        (category_id, _now(), int(record_id)),
    )
    return bool(cur.rowcount)


def digest(conn: sqlite3.Connection, limit: int = 60) -> str:
    """Вся база целиком — чтобы разобрать её (для проверки и сортировки)."""
    categories = list_categories(conn)
    records = list_records(conn, limit=limit)
    lines = ["Вкладки:"]
    for item in categories:
        lines.append(f"  #{item['id']} {item['path']} (записей: {item['records']})")
    lines.append("Записи:")
    for item in records:
        # Источник виден: запись из слежения и запись, которую она записала
        # сама, — разные вещи, и без этой пометки разбор не может их отличить.
        source = str(item.get("source") or "")
        mark = "слежение" if source == "слежение" else "своё"
        # Наличие кадра видно: запись про картинку без пометки выглядит как
        # пустая заметка, и разбор её зря сносит.
        shot = " 📷" if item.get("images") else ""
        lines.append(
            f"  #{item['id']} [{mark}] [{item.get('category_path') or '—'}] "
            f"{item['title']}{shot} — {item['text']}"
        )
    return "\n".join(lines)


# --- разбор: она сама проверяет и сортирует -------------------------------------


ORGANIZE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "updates": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "title": {"type": "string"},
                    "text": {"type": "string"},
                    "category": {"type": "string", "description": "путь вкладки"},
                },
                "required": ["id"],
            },
        },
        "moves": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "category": {"type": "string"},
                },
                "required": ["id", "category"],
            },
        },
        "new_categories": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "parent": {"type": "string"},
                },
                "required": ["name"],
            },
        },
        "deletes": {
            "type": "array",
            "items": {"type": "integer"},
        },
    },
    "required": ["updates", "moves", "deletes"],
}


async def organize(
    conn: sqlite3.Connection, router: Any, *, limit: int = 60
) -> dict[str, Any]:
    """Разобрать базу знаний: что устарело, что лежит не там, что лишнее.

    Разбор делает модель, а применяет код: она предлагает, код переносит и
    правит. Так она не может потерять запись, не сказав об этом.
    """
    if router is None:
        return {"ok": False, "reason": "нет модели"}
    base = await run_db(digest, conn, limit=limit)
    if not base.strip():
        return {"ok": True, "reason": "база пуста"}
    prompt = (
        "Вот твоя база знаний. Разбери её:\n"
        f"{base}\n\n"
        "Сделай так, чтобы она оставалась полезной:\n"
        "- запись, которая больше не верна (оружие сменилось, привычка прошла) — "
        "убери её (deletes) или перепиши (updates);\n"
        "- запись, в которой сказано только, какое окно или вкладка были открыты "
        "(пустая страница, проводник, поиск, диалог открытия файла), — это след, "
        "а не знание: убери её (deletes). Оставляй то, что в окне было написано "
        "или показано: какая игра, какая карточка, какое сообщение, какое правило;\n"
        "- запись, лежащая не в той вкладке, — перенеси (moves) или перепиши (updates) "
        "с правильным путём вкладки;\n"
        "- вкладка, в которой всё об одном и том же, — предложи понятное имя (new_categories) "
        "и разнеси записи по ним;\n"
        "- не трогай то, что верно и лежит на месте.\n\n"
        "Ответь одним JSON по схеме. В updates обязательно пришли новый title и text, "
        "если меняешь запись. В moves — id записи и путь вкладки, куда её."
    )
    try:
        data = await router.structured(
            "autonomy",
            [
                {"role": "system", "content": "Отвечай по-русски, только JSON."},
                {"role": "user", "content": prompt},
            ],
            ORGANIZE_SCHEMA,
            {"conversation": "knowledge-organize"},
        )
    except Exception as exc:  # noqa: BLE001 - разбор не обязателен
        log.info("Разбор базы знаний не удался: %s", exc)
        return {"ok": False, "reason": str(exc)}

    return await run_db(_apply_organize, conn, data)


def _apply_updates(
    conn: sqlite3.Connection, items: list[Any], counts: dict[str, int]
) -> None:
    """Переписать записи: новый текст, заголовок и, если указан, вкладка."""
    for item in items:
        record_id = int(item.get("id") or 0)
        if not record_id:
            continue
        row = conn.execute(
            "SELECT id, title, text, category_id FROM knowledge WHERE id = ?", (record_id,)
        ).fetchone()
        if row is None:
            continue
        # Без нового пути запись остаётся там, где была.
        category_id = int(row["category_id"]) if row["category_id"] else None
        category_path = str(item.get("category") or "")
        if category_path:
            category = ensure_category(conn, category_path)
            category_id = int(category["id"]) if category else None
        write_record(
            conn,
            title=str(item.get("title") or row["title"]),
            text=str(item.get("text") or row["text"]),
            category_id=category_id,
            record_id=record_id,
        )
        counts["updated"] += 1


def _apply_moves(conn: sqlite3.Connection, items: list[Any], counts: dict[str, int]) -> None:
    """Перенести записи в другие вкладки."""
    for item in items:
        record_id = int(item.get("id") or 0)
        path = str(item.get("category") or "")
        if not record_id or not path:
            continue
        category = ensure_category(conn, path)
        if category and move_record(conn, record_id, int(category["id"])):
            counts["moved"] += 1


def _apply_new_categories(
    conn: sqlite3.Connection, items: list[Any], counts: dict[str, int]
) -> None:
    """Создать новые вкладки."""
    for item in items:
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        parent = str(item.get("parent") or "")
        if ensure_category(conn, name, parent=parent):
            counts["categories"] += 1


def _apply_deletes(conn: sqlite3.Connection, items: list[Any], counts: dict[str, int]) -> None:
    """Убрать записи, которые модель признала ненужными."""
    for record_id in items:
        if delete_record(conn, int(record_id or 0)):
            counts["deleted"] += 1


def _apply_organize(conn: sqlite3.Connection, data: dict[str, Any]) -> dict[str, Any]:
    """Применить разбор модели к базе знаний.

    Всё это — записи и переносы: их много, и каждый пишет в базу. Поэтому
    разбор целиком уходит в поток БД, а цикл событий не стоит.
    """
    counts = {"updated": 0, "moved": 0, "deleted": 0, "categories": 0}
    # Одинаковые вкладки — мусор: сливаем их до разбора, чтобы модель не
    # перекладывала записи между двумя папками с одним именем.
    merged = merge_duplicate_tabs(conn)
    if merged:
        counts["merged"] = merged
    _apply_updates(conn, data.get("updates") or [], counts)
    _apply_moves(conn, data.get("moves") or [], counts)
    _apply_new_categories(conn, data.get("new_categories") or [], counts)
    _apply_deletes(conn, data.get("deletes") or [], counts)
    return {"ok": True, **counts}


__all__ = [
    "MAX_CATEGORIES",
    "MAX_RECORDS",
    "delete_record",
    "digest",
    "ensure_category",
    "find_by_title",
    "find_category",
    "find_twin",
    "list_categories",
    "merge_duplicate_tabs",
    "list_records",
    "move_category",
    "move_record",
    "organize",
    "search_records",
    "write_record",
]
