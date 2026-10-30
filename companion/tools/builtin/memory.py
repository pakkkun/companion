"""Инструменты памяти: факты, знания, уроки, закреплённое."""

from __future__ import annotations

import logging
from typing import Any

from ...db.db import fetch_one_async, run_db
from ...text import clamp
from ..registry import READ, WRITE, Registry
from .common import activity_result_limit

log = logging.getLogger(__name__)


def _register_memory(registry: Registry) -> None:
    """Память: факты, уроки, знания, закреплённое."""
    _register_memory_facts(registry)
    _register_memory_knowledge(registry)
    _register_memory_pin(registry)


def _register_memory_facts(registry: Registry) -> None:
    """Факты о нём и уроки на будущее."""

    @registry.tool(
        "memory.remember",
        "Запомнить факт о нём. importance: от 0.6 — помнит всегда, 0.3–0.6 — "
        "найдёт по запросу, ниже 0.3 — не хранит вовсе.",
        {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "факт коротко, своими словами"},
                "subject": {
                    "type": "string",
                    "description": "user | her | relationship | project",
                },
                "importance": {
                    "type": "number",
                    "description": "0..1, насколько факт важен",
                },
            },
            "required": ["text"],
        },
        policy=WRITE,
    )
    async def memory_remember(
        text: str,
        subject: str = "user",
        importance: float = 0.6,
        conn: Any = None,
        **_: Any,
    ) -> dict[str, Any]:
        from ...memory.store import add_fact, record_activity

        fact_id = await run_db(
            add_fact, conn, text, subject=subject, importance=max(0.0, min(1.0, importance))
        )
        await run_db(
            record_activity,
            conn,
            "notes",
            target="memory",
            result=clamp(text, activity_result_limit()),
            note="запомнила сама",
        )
        return {"fact_id": fact_id, "saved": text, "importance": importance}

    @registry.tool(
        "memory.recall",
        "Найти в памяти по запросу: и то, что помнит всегда, и маловажное.",
        {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer"},
            },
            "required": ["query"],
        },
        policy=READ,
    )
    async def memory_recall(
        query: str, limit: int = 5, conn: Any = None, **_: Any
    ) -> list[dict[str, Any]]:
        from ...memory.retrieve import retrieve

        fragments = await run_db(retrieve, conn, query, limit=int(limit))
        return [fragment.to_dict() for fragment in fragments]

    @registry.tool(
        "memory.lesson",
        "Запомнить урок: как на самом деле обстоят дела, когда ты ошиблась. "
        "Правило держится всегда — на случай, когда тема повторится.",
        {
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "урок своими словами: «в этом доме Миледи — это меч»",
                },
                "subject": {
                    "type": "string",
                    "description": "user | her | relationship | project",
                },
            },
            "required": ["text"],
        },
        policy=WRITE,
    )
    async def memory_lesson(
        text: str, subject: str = "relationship", conn: Any = None, **_: Any
    ) -> dict[str, Any]:
        from ...memory.store import add_fact, record_activity

        lesson = (text or "").strip()[:300]
        if not lesson:
            return {"ok": False, "error": "пустой урок"}
        # Урок держится всегда: это правило, а не деталь момента.
        fact_id = await run_db(
            add_fact,
            conn,
            lesson,
            subject=subject or "relationship",
            importance=0.7,
            source="lesson",
        )
        await run_db(
            record_activity,
            conn,
            "notes",
            target="memory",
            result=lesson[:200],
            note="урок на будущее",
        )
        return {"ok": True, "fact_id": fact_id, "text": lesson}


def _register_memory_knowledge(registry: Registry) -> None:
    """База знаний: записи, поиск и разбор."""

    @registry.tool(
        "knowledge.remember",
        "Записать то, что ты подметила сама: своя база знаний, не факты о нём. "
        "Вкладка (category) — путь, вложенность через «/»: «Игры / Elden Ring». "
        "Если такая запись уже есть — она обновится, а не задвоится. "
        "Если запись про картинку — передай image_id из image.recall: картинка "
        "останется при записи, и её можно будет открыть, а не только вспомнить словами. "
        "Снять запись (она больше не нужна или оказалась мусором) — передай "
        "record_id и updated=0, title и text тогда не нужны.",
        {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "заголовок коротко"},
                "text": {"type": "string", "description": "что именно ты узнала"},
                "category": {
                    "type": "string",
                    "description": "путь вкладки: «Игры / Elden Ring»",
                },
                "source": {
                    "type": "string",
                    "description": "откуда узнала: экран, разговор, игра",
                },
                "image_id": {
                    "type": "integer",
                    "description": "id картинки из image.recall: привязать её к записи",
                },
                "record_id": {
                    "type": "integer",
                    "description": "если обновляешь или снимаешь запись — её номер",
                },
                "updated": {
                    "type": "integer",
                    "description": "1 — обновить запись, 0 — снять её",
                },
            },
        },
        policy=WRITE,
        tags=["autonomy"],
    )
    async def knowledge_remember(
        title: str = "",
        text: str = "",
        category: str = "",
        source: str = "",
        image_id: int = 0,
        record_id: int = 0,
        updated: int = 1,
        conn: Any = None,
        ctx: Any = None,
        **_: Any,
    ) -> dict[str, Any]:
        from ...memory import knowledge
        from ...memory.images import link_image

        title = str(title or "").strip()[:120]
        text = str(text or "").strip()[:600]
        # Снять запись — можно и без текста: снос мусора не требует пересказа.
        if record_id and not updated:
            if knowledge.delete_record(conn, int(record_id)):
                return {"ok": True, "deleted": int(record_id)}
            return {"ok": False, "reason": "нет такой записи"}
        if not title and not text:
            return {"ok": False, "reason": "пустое знание"}
        category_row = knowledge.ensure_category(conn, category) if category else None
        # Такая запись уже есть? Ищем по смыслу: записи короткие, и слово в слово
        # они не совпадают никогда.
        existing = await _same_knowledge(conn, title, text, (ctx or {}).get("router"))
        if existing and not record_id:
            result = knowledge.write_record(
                conn,
                title=title or str(existing.get("title") or ""),
                text=text,
                category_id=int(existing.get("category_id") or 0) or None,
                source=source or str(existing.get("source") or ""),
                record_id=int(existing["id"]),
            )
            result = {**result, "replaced": int(existing["id"])}
        else:
            result = knowledge.write_record(
                conn,
                title=title,
                text=text,
                category_id=int(category_row["id"]) if category_row else None,
                source=source,
                record_id=int(record_id) if record_id else None,
            )
        # Картинка держится за записью: иначе она вспомнит «что было на экране»,
        # но не сможет посмотреть кадр ещё раз.
        if image_id and result.get("ok") and result.get("id"):
            link_image(conn, int(image_id), "knowledge", int(result["id"]), note=title)
            result["image_id"] = int(image_id)
        return result

    @registry.tool(
        "knowledge.recall",
        "Найти в своей базе знаний: записи и вкладки. Запись приходит вместе с "
        "картинками, которые к ней привязаны (id, путь и описание).",
        {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "что ищем"},
                "category": {"type": "string", "description": "путь вкладки"},
                "limit": {"type": "integer", "description": "сколько записей, по умолчанию 10"},
            },
        },
        policy=READ,
        tags=["autonomy"],
    )
    async def knowledge_recall(
        query: str = "",
        category: str = "",
        limit: int = 10,
        conn: Any = None,
        **_: Any,
    ) -> dict[str, Any]:
        from ...memory import knowledge

        if category:
            found = knowledge.find_category(conn, category)
            if found is None:
                return {"ok": False, "reason": f"нет вкладки «{category}»"}
            records = knowledge.list_records(
                conn, category_id=int(found["id"]), limit=int(limit)
            )
            return {"ok": True, "category": found["path"], "items": records}
        records = knowledge.search_records(conn, query, limit=int(limit))
        return {
            "ok": True,
            "items": records,
            "categories": knowledge.list_categories(conn),
        }

    @registry.tool(
        "knowledge.organize",
        "Разобрать свою базу знаний: что устарело, что лежит не в той вкладке, "
        "какие вкладки пора переименовать, а что вовсе мусор и пора снести.",
        {
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "description": "сколько записей разбирать"},
            },
        },
        policy=WRITE,
        tags=["autonomy"],
    )
    async def knowledge_organize(
        limit: int = 60, conn: Any = None, ctx: Any = None, **_: Any
    ) -> dict[str, Any]:
        from ...memory import knowledge

        router = (ctx or {}).get("router")
        report = await knowledge.organize(conn, router, limit=int(limit))
        return report


def _register_memory_pin(registry: Registry) -> None:
    """Закрепление и перекрытие фактов."""

    @registry.tool(
        "memory.pin",
        "Закрепить факт: всегда перед глазами. fact_id — из memory.recall. "
        "pinned=false снимает закрепление.",
        {
            "type": "object",
            "properties": {
                "fact_id": {"type": "integer", "description": "id факта из memory.recall"},
                "pinned": {
                    "type": "boolean",
                    "description": "true — закрепить, false — снять закрепление",
                },
            },
            "required": ["fact_id"],
        },
        policy=WRITE,
    )
    async def memory_pin(
        fact_id: int, pinned: bool = True, conn: Any = None, **_: Any
    ) -> dict[str, Any]:
        from ...memory.store import pin_fact, record_activity

        row = await fetch_one_async(
            conn, "SELECT id, text FROM facts WHERE id = ? AND retracted = 0", (int(fact_id),)
        )
        if row is None:
            return {"ok": False, "error": "нет такого факта"}
        if not await run_db(pin_fact, conn, int(fact_id), bool(pinned)):
            return {"ok": False, "error": "не вышло закрепить"}
        await run_db(
            record_activity,
            conn,
            "notes",
            target="facts",
            result=("закрепила факт" if pinned else "сняла закрепление") + f" #{row['id']}",
            note="решила сама",
        )
        return {"ok": True, "fact_id": row["id"], "pinned": bool(pinned), "text": row["text"]}

    @registry.tool(
        "memory.retract",
        "Перекрыть ложный или устаревший факт: он остаётся в базе, но уходит "
        "из памяти. fact_id — из memory.recall.",
        {
            "type": "object",
            "properties": {
                "fact_id": {"type": "integer", "description": "id факта из memory.recall"},
                "reason": {"type": "string", "description": "почему факт был ложным"},
            },
            "required": ["fact_id"],
        },
        policy=WRITE,
    )
    async def memory_retract(
        fact_id: int, reason: str = "", conn: Any = None, **_: Any
    ) -> dict[str, Any]:
        from ...memory.store import record_activity, retract_fact

        row = await fetch_one_async(
            conn,
            "SELECT id, text, importance, pinned, superseded_by, retracted FROM facts WHERE id = ?",
            (int(fact_id),),
        )
        if row is None:
            return {"ok": False, "error": "нет такого факта"}
        if row["retracted"] or row["superseded_by"]:
            return {"ok": False, "error": "факт уже перекрыт"}
        if row["pinned"]:
            return {"ok": False, "error": "закреплённый факт перекрывать нельзя"}
        # Пометку «перекрыт» отдельной записью больше не делаем: такие
        # пометки копились в памяти, и она сама их пересказывала. Теперь
        # достаточно самого факта с флагом retracted.
        await run_db(retract_fact, conn, int(fact_id))
        await run_db(
            record_activity,
            conn,
            "notes",
            target="facts",
            result=f"перекрыла факт #{row['id']}",
            note="перекрыла сама",
        )
        return {
            "ok": True,
            "fact_id": row["id"],
            "importance": float(row["importance"] or 0.6),
        }


async def _same_knowledge(
    conn: Any, title: str, text: str, router: Any = None
) -> dict[str, Any] | None:
    """Такая запись уже есть? Ищем по смыслу, а не по словам.

    Записи короткие, и слово в слово они не совпадают никогда: «оружие
    пепельное» и «в руках огненное копьё» — одно и то же знание. Сначала
    спросим модель, а если её нет — сравним по словам: грубо, но честно.
    """
    from ...memory import knowledge

    records = knowledge.list_records(conn, limit=60)
    if not records:
        return None
    if router is not None:
        try:
            data = await router.structured(
                "autonomy",
                [
                    {"role": "system", "content": "Отвечай по-русски, только JSON."},
                    {
                        "role": "user",
                        "content": (
                            "Новое знание:\n"
                            f"{title} — {text}\n\n"
                            "Уже записано:\n"
                            + "\n".join(f"#{r['id']} {r['title']} — {r['text']}" for r in records)
                            + "\n\nЭто то же самое знание или другое? Ответь одним JSON: "
                            '{"same_id": номер записи, если это то же самое, иначе 0}'
                        ),
                    },
                ],
                {
                    "type": "object",
                    "properties": {"same_id": {"type": "integer"}},
                    "required": ["same_id"],
                },
                {"conversation": "knowledge-check"},
            )
            same_id = int(data.get("same_id") or 0)
            if same_id:
                for item in records:
                    if int(item["id"]) == same_id:
                        return item
        except Exception as exc:  # noqa: BLE001 - сравнение не обязано быть умным
            log.info("Сравнение знаний не вышло: %s", exc)
    words = {word for word in f"{title} {text}".lower().split() if len(word) >= 4}
    if not words:
        return None
    best: tuple[float, dict[str, Any]] | None = None
    for item in records:
        other = {word for word in f"{item['title']} {item['text']}".lower().split() if len(word) >= 4}
        if not other:
            continue
        share = len(words & other) / len(words | other)
        if best is None or share > best[0]:
            best = (share, item)
    if best and best[0] >= 0.5:
        return best[1]
    return None
