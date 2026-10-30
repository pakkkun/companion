"""Встроенные инструменты компаньона.

Здесь только безопасные по умолчанию действия: время, память, веб, браузер,
Discord, её файлы и наблюдение. Действия с доступом к файлам закрыты
песочницей из политики: писать можно только в свою папку.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus

from ...browser import POSTS_WITH_IMAGES_JS
from ...config import load_limits
from ...db.db import fetch_all_async, fetch_one_async, run_db
from ...llm.budget import TurnBudget, current_budget
from ...machine.screen import PEOPLE_RULES, READ_SCREEN_RULES, WHOLE_SCREEN_WORDS
from ...machine.verify import suspect_names
from ...text import clamp
from ..registry import ATTACH, READ, WRITE, Registry

log = logging.getLogger(__name__)

WEEKDAYS = ("понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье")

# Ссылка на пост X: из неё достаются ник и номер поста.
_TWEET_URL = re.compile(
    r"(?:https?://)?(?:www\.|mobile\.)?(?:twitter|x)\.com/([A-Za-z0-9_]{1,20})/status(?:es)?/(\d+)",
    re.IGNORECASE,
)


def _tweet_from_url(url: str) -> tuple[str, str] | None:
    """Ник и номер поста из ссылки. None — ссылка не на пост."""
    match = _TWEET_URL.search(str(url or "").strip())
    if not match:
        return None
    return match.group(1), match.group(2)


async def _tweet_from_embedder(source: str, handle: str, tweet_id: str) -> dict[str, Any]:
    """Спросить эмбеддер: fxtwitter отдаёт пост целиком, vxtwitter — в своём формате."""
    import httpx

    try:
        async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
            resp = await client.get(
                f"https://api.{source}.com/{handle}/status/{tweet_id}",
                headers={"User-Agent": USER_AGENT},
            )
            resp.raise_for_status()
            return resp.json()
    except Exception as exc:  # noqa: BLE001 - сеть может отказать
        log.info("Эмбеддер %s не ответил: %s", source, type(exc).__name__)
        return {}


async def _tweet_result(
    tweet: dict[str, Any], handle: str, tweet_id: str, ctx: Any, describe: str = ""
) -> dict[str, Any]:
    """Собрать ответ поста: текст, автор, дата и картинки."""
    from ...channels.attachments import describe_image, fetch_image, prepare_image, save_image

    author = tweet.get("author") or {}
    media = tweet.get("media") or {}
    urls = [str(item.get("url") or "") for item in (media.get("all") or [])][:3]
    if not urls:
        # Формат vxtwitter: картинки лежат отдельным списком.
        urls = [str(item) for item in (tweet.get("mediaURLs") or [])][:3]
    pictures: list[dict[str, Any]] = []
    for address in urls:
        if not address:
            continue
        fetched = await fetch_image(address)
        if fetched is None:
            continue
        data_bytes, kind = fetched
        data_bytes, filename = prepare_image(
            data_bytes, kind, f"x-{tweet_id}-{address.rsplit('/', 1)[-1].split('?')[0]}"
        )
        saved = save_image(data_bytes, filename)
        pictures.append({"url": address, "path": saved})
    if pictures and str(describe or "").strip():
        router = ctx.get("router")
        ask = str(describe).strip()
        for picture in pictures:
            fetched = await fetch_image(str(picture.get("url") or ""))
            if fetched is None:
                continue
            picture["description"] = await describe_image(router, fetched[0], ask=ask)
    screen_name = str(author.get("screen_name") or tweet.get("user_screen_name") or handle)
    return {
        "ok": True,
        "source": f"x.com/{screen_name}",
        "url": str(tweet.get("url") or tweet.get("tweetURL") or f"https://x.com/{handle}/status/{tweet_id}"),
        "text": str(tweet.get("text") or "").strip(),
        "author": str(author.get("name") or tweet.get("user_name") or screen_name),
        "handle": screen_name,
        "date": str(tweet.get("created_at") or tweet.get("date") or ""),
        "images": pictures,
    }


def activity_result_limit() -> int:
    """Сколько знаков её дела хранить в журнале.

    Обрезанная запись в панели читается как ошибка, а не как «там дальше ещё
    что-то», поэтому длина живёт в конфиге.
    """
    return load_limits().activity_result


async def _split_into_parts(
    router: Any,
    conn: Any,
    data: bytes,
    *,
    ask: str = "",
    source: str = "",
    source_path: str = "",
) -> dict[str, Any]:
    """Разложить кадр на части и запомнить каждую отдельной картинкой.

    Ошибка тут не должна ломать взгляд: если модель не дала границ или кадр
    нечем резать, вызывающий возвращает обычное описание, как раньше.
    """
    from ...config import load_config
    from ...machine.parts import analyze_parts
    from ...memory.parts import remember_parts, remember_source

    if conn is None:
        return {"reason": "нечем сохранять части"}
    vision = load_config().vision
    if not bool(getattr(vision, "parts_enabled", True)):
        return {}
    # Разбор стоит минуту зрения. Если он идёт внутри хода диалога, времени
    # может не хватить на реплику — и человек останется без ответа. Тогда
    # разбор откладываем: кадр подождёт в памяти, а она ответит сейчас.
    budget = current_budget()
    parts_budget = None
    if budget is not None:
        min_budget = float(getattr(vision, "parts_min_budget_seconds", 90.0) or 0.0)
        if budget.remaining() < min_budget:
            log.info(
                "Кадр на части не разбираю: в ходе осталось %.0f с, а нужно %s",
                budget.remaining(),
                min_budget,
            )
            return {"reason": "в ходе не хватило времени на разбор кадра"}
        # Разбор получает свою часть хода: сколько бы он ни занял, на реплику
        # время останется.
        max_seconds = float(getattr(vision, "parts_max_seconds", 60.0) or 0.0)
        parts_budget = TurnBudget(
            deadline=min(budget.deadline, time.monotonic() + max_seconds),
            label="разбор кадра",
        )
    analysis = await analyze_parts(
        router,
        data,
        max_parts=int(getattr(vision, "parts_max", 6) or 6),
        ask=ask,
        budget=parts_budget,
        # Повтор — только в фоне: внутри хода диалога время дороже кадра,
        # а в тике автономии повтор почти всегда спасает обрезанный ответ.
        retries=0
        if parts_budget is not None
        else int(getattr(vision, "parts_retries", 1) or 0),
    )
    if not analysis.parts:
        return {"reason": analysis.reason}
    source_image_id = remember_source(
        conn, data=data, path=source_path, source=source
    )
    result = remember_parts(
        conn,
        data=data,
        parts=analysis.parts,
        source=source,
        source_image_id=source_image_id or None,
        min_side=int(getattr(vision, "parts_min_side", 128) or 128),
    )
    return {
        "summary": analysis.summary,
        "parts": result["saved"],
        "skipped": result["skipped"],
    }


def register_all(registry: Registry) -> Registry:
    _register_clock(registry)
    _register_memory(registry)
    _register_images(registry)
    _register_empathy(registry)
    _register_web(registry)
    _register_browser(registry)
    _register_discord(registry)
    _register_notes(registry)
    _register_files(registry)
    _register_canvas(registry)
    _register_machine(registry)
    _register_solo(registry)
    _register_screen(registry)
    _register_control(registry)
    _register_steam(registry)
    return registry


# --- время -----------------------------------------------------------------


def _register_clock(registry: Registry) -> None:
    @registry.tool(
        "clock.now",
        "Узнать местное время и день недели",
        {"type": "object", "properties": {}},
        policy=READ,
    )
    async def clock_now(**_: Any) -> dict[str, Any]:
        now = datetime.now()
        return {
            "time": now.strftime("%H:%M"),
            "date": now.strftime("%d.%m.%Y"),
            "weekday": WEEKDAYS[now.weekday()],
            "iso": now.isoformat(timespec="seconds"),
        }


# --- память -----------------------------------------------------------------


def _register_memory(registry: Registry) -> None:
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


# --- картинки ---------------------------------------------------------------


def _resolve_profile(conn: Any, name: str) -> int | None:
    """Найти образ по имени или по id. None — такого образа нет.

    Безымянный образ находится по номеру («Безымянный образ #3») или по
    своему id: имени у него ещё нет.
    """
    from ...memory.profiles import list_profiles

    text = str(name or "").strip()
    if not text:
        return None
    if text.isdigit():
        wanted = int(text)
        for profile in list_profiles(conn):
            if int(profile["id"]) == wanted:
                return wanted
        return None
    for profile in list_profiles(conn):
        if str(profile.get("name") or "").strip().lower() == text.lower():
            return int(profile["id"])
    for profile in list_profiles(conn):
        if str(profile.get("display_name") or "").strip().lower() == text.lower():
            return int(profile["id"])
    return None


def _register_images(registry: Registry) -> None:
    @registry.tool(
        "image.recall",
        "Найти картинку в памяти: по описанию, тегу или имени файла. "
        "Возвращает id, описание, важность и путь к файлу. Чтобы картинка "
        "держалась за записью в базе знаний — передай её id в knowledge.remember.",
        {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "что вспомнить: «эльф», «кот», «кухня»"},
                "limit": {"type": "integer"},
            },
            "required": ["query"],
        },
        policy=READ,
    )
    async def image_recall(
        query: str, limit: int = 5, conn: Any = None, **_: Any
    ) -> list[dict[str, Any]]:
        from ...memory.images import list_images

        return await run_db(list_images, conn, query, limit=max(1, min(20, int(limit))))

    @registry.tool(
        "image.similar",
        "Найти картинки, похожие на эту: тот же персонаж, та же сцена, тот же "
        "кадр. Сравнение по смыслу картинки, а не по словам описания. "
        "У каждой находки relation: «тот же кадр» (то же фото, сжатое или "
        "обрезанное) или «тот же образ» (персонаж тот же, картинка другая).",
        {
            "type": "object",
            "properties": {
                "image_id": {"type": "integer", "description": "id картинки из image.recall"},
                "limit": {"type": "integer", "description": "сколько похожих, по умолчанию 3"},
            },
            "required": ["image_id"],
        },
        policy=READ,
    )
    async def image_similar(
        image_id: int, limit: int = 3, conn: Any = None, **_: Any
    ) -> dict[str, Any]:
        from ...memory.images import similar_images

        found = await run_db(
            similar_images, conn, int(image_id), limit=max(1, min(10, int(limit)))
        )
        if not found:
            return {"ok": True, "items": [], "reason": "ничего похожего не нашлось"}
        return {"ok": True, "items": found}

    @registry.tool(
        "image.phash_similar",
        "Быстрая проверка похожести картинок по pHash (без CLIP): находятся "
        "картинки, которые почти идентичны (тот же кадр после сжатия или обрезки).",
        {
            "type": "object",
            "properties": {
                "image_id": {"type": "integer", "description": "id картинки из image.recall"},
                "limit": {"type": "integer", "description": "сколько похожих, по умолчанию 5"},
            },
            "required": ["image_id"],
        },
        policy=READ,
    )
    async def image_phash_similar(
        image_id: int, limit: int = 5, conn: Any = None, **_: Any
    ) -> dict[str, Any]:
        from ...memory.images import hamming_distance
        from ..channels.attachments import read_saved_image

        row = await fetch_one_async(
            conn, "SELECT phash, path FROM attachments WHERE id = ?", (int(image_id),)
        )
        if not row or not row["phash"]:
            return {"ok": True, "items": [], "reason": "у этой картинки нет отпечатка pHash"}
        target = str(row["phash"])
        max_dist = 5
        candidates = await fetch_all_async(
            conn,
            "SELECT id, phash, description, path FROM attachments "
            "WHERE phash != '' AND phash IS NOT NULL AND id != ?",
            (int(image_id),),
        )
        found = []
        for cand in candidates:
            dist = hamming_distance(target, str(cand["phash"] or ""))
            if dist <= max_dist:
                payload = await asyncio.to_thread(read_saved_image, str(cand["path"] or ""))
                found.append(
                    {
                        "id": int(cand["id"]),
                        "distance": dist,
                        "description": str(cand["description"] or ""),
                        "path": str(cand["path"] or ""),
                        "payload": payload[0] if payload else b"",
                    }
                )
        found.sort(key=lambda item: item["distance"])
        return {"ok": True, "items": found[: max(1, min(20, int(limit)))], "max_distance": max_dist}

    @registry.tool(
        "image.importance",
        "Изменить важность картинки или закрепить её. importance: 0..1; "
        "pinned=true — картинка всегда перед глазами. image_id — из image.recall.",
        {
            "type": "object",
            "properties": {
                "image_id": {"type": "integer", "description": "id картинки из image.recall"},
                "importance": {"type": "number", "description": "0..1"},
                "pinned": {"type": "boolean"},
            },
            "required": ["image_id"],
        },
        policy=WRITE,
    )
    async def image_importance(
        image_id: int,
        importance: float | None = None,
        pinned: bool | None = None,
        conn: Any = None,
        **_: Any,
    ) -> dict[str, Any]:
        from ...memory.images import set_image_importance
        from ...memory.store import record_activity

        row = set_image_importance(
            conn, int(image_id), importance=importance, pinned=pinned
        )
        if row is None:
            return {"ok": False, "error": "нет такой картинки"}
        record_activity(
            conn,
            "notes",
            target="images",
            result=f"важность картинки #{row['id']}: {row['importance']}",
            note="решила сама",
        )
        return {
            "ok": True,
            "id": row["id"],
            "importance": row["importance"],
            "pinned": bool(row["pinned"]),
            "description": row["description"],
        }

    @registry.tool(
        "image.profile_create",
        "Создать образ: узнаваемый вид, который она хочет помнить. Вид "
        "(kind) решает, по чему она его узнаёт: person — персонаж (смысл "
        "кадра), place — локация или постройка, style — стиль или манера, "
        "thing — предмет или вид вещей; для place, style и thing важна ещё "
        "цветовая гамма. Имя необязательно: можно создать безымянный образ, "
        "когда имя ещё неизвестно, и позже дать его через image.profile_rename. "
        "Создавай образ, когда человек показал картинки и сказал, что это "
        "за человек, место или вещь — или когда она сама решила, что это "
        "важно запомнить.",
        {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "имя образа: «2B», «девочка с PureRef», «наш дом». "
                    "Пусто — безымянный образ",
                },
                "kind": {
                    "type": "string",
                    "description": "вид образа: person (персонаж), place (локация), "
                    "style (стиль), thing (предмет)",
                },
                "note": {"type": "string", "description": "заметка: кто это, откуда"},
            },
        },
        policy=WRITE,
    )
    async def image_profile_create(
        name: str = "", note: str = "", kind: str = "person", conn: Any = None, **_: Any
    ) -> dict[str, Any]:
        from ...memory.profiles import create_profile

        return create_profile(conn, str(name or ""), str(note or ""), str(kind or "person"))

    @registry.tool(
        "image.profile_add",
        "Добавить картинку в опоры образа: profile — имя или id образа, "
        "image_id — из image.recall. Чем больше опор, тем надёжнее узнаёт. "
        "Добавляй каждую картинку, которую человек назвал этим образом: "
        "персонажем, местом, стилем, предметом.",
        {
            "type": "object",
            "properties": {
                "profile": {"type": "string", "description": "имя образа или его id"},
                "image_id": {"type": "integer", "description": "id картинки из image.recall"},
            },
            "required": ["profile", "image_id"],
        },
        policy=WRITE,
    )
    async def image_profile_add(
        profile: str, image_id: int, conn: Any = None, **_: Any
    ) -> dict[str, Any]:
        from ...memory.profiles import add_reference

        profile_id = _resolve_profile(conn, str(profile))
        if profile_id is None:
            return {"ok": False, "error": f"образа «{profile}» нет"}
        return add_reference(conn, profile_id, int(image_id))

    @registry.tool(
        "image.profile_remove",
        "Убрать картинку из опор образа: profile — имя или id образа, "
        "image_id — из image.recall. Нужно, когда картинка попала в образ "
        "ошибочно или человек уточнил, что это другой персонаж.",
        {
            "type": "object",
            "properties": {
                "profile": {"type": "string", "description": "имя образа или его id"},
                "image_id": {"type": "integer", "description": "id картинки из image.recall"},
            },
            "required": ["profile", "image_id"],
        },
        policy=WRITE,
    )
    async def image_profile_remove(
        profile: str, image_id: int, conn: Any = None, **_: Any
    ) -> dict[str, Any]:
        from ...memory.profiles import remove_reference

        profile_id = _resolve_profile(conn, str(profile))
        if profile_id is None:
            return {"ok": False, "error": f"образа «{profile}» нет"}
        if not remove_reference(conn, profile_id, int(image_id)):
            return {"ok": False, "error": "этой картинки в образе нет"}
        return {"ok": True, "profile_id": profile_id, "image_id": int(image_id)}

    @registry.tool(
        "image.profile_set",
        "Задать набор опор образа целиком: profile — имя или id образа, "
        "image_ids — список id картинок (из image.recall). Старые опоры "
        "уходят, новые встают на их место. Так она перекладывает картинки "
        "между образами, когда перепутала, кто где.",
        {
            "type": "object",
            "properties": {
                "profile": {"type": "string", "description": "имя образа или его id"},
                "image_ids": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": "полный список id картинок-опор",
                },
            },
            "required": ["profile", "image_ids"],
        },
        policy=WRITE,
    )
    async def image_profile_set(
        profile: str, image_ids: list[int], conn: Any = None, **_: Any
    ) -> dict[str, Any]:
        from ...memory.profiles import set_references

        profile_id = _resolve_profile(conn, str(profile))
        if profile_id is None:
            return {"ok": False, "error": f"образа «{profile}» нет"}
        return set_references(conn, profile_id, [int(i) for i in (image_ids or [])])

    @registry.tool(
        "image.profile_rename",
        "Дать образу имя — когда имя узнали позже, — или сменить вид "
        "образа (kind), если оказалось, что это не персонаж, а локация, "
        "стиль или предмет. profile — имя или id образа.",
        {
            "type": "object",
            "properties": {
                "profile": {"type": "string", "description": "имя образа или его id"},
                "name": {"type": "string", "description": "новое имя образа"},
                "kind": {
                    "type": "string",
                    "description": "новый вид: person, place, style, thing (если не меняется — пусто)",
                },
            },
            "required": ["profile"],
        },
        policy=WRITE,
    )
    async def image_profile_rename(
        profile: str, name: str = "", kind: str = "", conn: Any = None, **_: Any
    ) -> dict[str, Any]:
        from ...memory.profiles import update_profile

        profile_id = _resolve_profile(conn, str(profile))
        if profile_id is None:
            return {"ok": False, "error": f"образа «{profile}» нет"}
        return update_profile(
            conn,
            profile_id,
            name=str(name) if name else None,
            kind=str(kind) if kind else None,
        )

    @registry.tool(
        "image.profile_list",
        "Список образов: вид, имя (у безымянного — номер), заметка, опорные "
        "картинки и цветовая гамма образа.",
        {"type": "object", "properties": {}},
        policy=READ,
    )
    async def image_profile_list(conn: Any = None, **_: Any) -> dict[str, Any]:
        from ...memory.profiles import list_profiles

        items = list_profiles(conn)
        return {"ok": True, "items": items, "count": len(items)}

    @registry.tool(
        "image.profile_check",
        "Проверить картинку: чей это образ? image_id — из image.recall, "
        "profile — имя или id образа (если не указан, проверяются все). "
        "Отвечает «тот же ли это персонаж (или место, или стиль)», а не "
        "«кто это»: имя и внешность определяй по описанию картинки.",
        {
            "type": "object",
            "properties": {
                "image_id": {"type": "integer", "description": "id картинки из image.recall"},
                "profile": {"type": "string", "description": "имя образа или его id"},
            },
            "required": ["image_id"],
        },
        policy=READ,
    )
    async def image_profile_check(
        image_id: int, profile: str = "", conn: Any = None, **_: Any
    ) -> dict[str, Any]:
        from ...memory.profiles import check_image

        profile_id = _resolve_profile(conn, str(profile)) if profile else None
        if profile and profile_id is None:
            return {"ok": False, "error": f"образа «{profile}» нет"}
        return check_image(conn, int(image_id), profile_id)

    @registry.tool(
        "image.forget",
        "Забыть картинку: убрать её из памяти, файл — в мусорку. "
        "image_id — из image.recall. Не удаляет историю переписки.",
        {
            "type": "object",
            "properties": {
                "image_id": {"type": "integer", "description": "id картинки из image.recall"},
            },
            "required": ["image_id"],
        },
        policy=WRITE,
    )
    async def image_forget(
        image_id: int, conn: Any = None, **_: Any
    ) -> dict[str, Any]:
        from ...config import load_config
        from ...memory.images import forget_image
        from ...memory.store import record_activity

        config = load_config()
        if not forget_image(conn, int(image_id), str(config.memory.image_trash_dir)):
            return {"ok": False, "error": "нет такой картинки"}
        record_activity(
            conn, "notes", target="images", result=f"забыла картинку #{int(image_id)}", note="решила сама"
        )
        return {"ok": True, "forgotten": int(image_id)}


# --- чтение людей ------------------------------------------------------------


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


# --- интернет (только чтение, без ключей) ----------------------------------
# Википедия с этого адреса отвечает 403 («robot policy»), поэтому источники другие:
# RSS-ленты новостей и каталог книг. Оба бесплатны и не требуют регистрации.
#
# Ленты подобраны по тону: наука, технологии, игры, спорт, стартапы. Новостные
# агентства (лента.ру, ТАСС) убраны — из них она читала только трагедии и
# санкции, и после этого весь её день был грустным.

NEWS_FEEDS = {
    "nplus1": "https://nplus1.ru/rss",
    "naked_science": "https://naked-science.ru/feed/",
    "habr": "https://habr.com/ru/rss/news/?fl=ru",
    "ixbt": "https://www.ixbt.com/export/news.rss",
    "vc": "https://vc.ru/rss",
    "3dnews": "https://3dnews.ru/news/rss/",
    "dtf": "https://dtf.ru/rss/",
    "championat": "https://www.championat.com/rss/news",
}
BOOKS_API = "https://openlibrary.org/search.json"
# Заголовки HTTP обязаны быть ASCII: кириллица в User-Agent роняет запрос целиком,
# и лента выглядит «сломанной», хотя сеть в порядке.
USER_AGENT = "companion/0.1 (local ai companion)"

# Правило для чтения снимка экрана живёт в machine.screen: им пользуются и
# инструмент, и её собственное «посмотреть на экран».


def news_feeds() -> dict[str, str]:
    """Ленты новостей: из конфига, а этот список — запасной.

    Ленты живут в config.yaml, чтобы их можно было менять, не трогая код.
    """
    from ...config import load_config

    feeds = dict(load_config().news.feeds)
    return feeds or dict(NEWS_FEEDS)


def twitter_accounts() -> tuple[str, ...]:
    """Аккаунты X, которые она читает."""
    from ...config import load_config

    return tuple(load_config().news.twitter_accounts)


def browser_pages() -> tuple[str, ...]:
    """Страницы, которые она открывает сама, если адрес не назвали."""
    from ...config import load_config

    return tuple(load_config().browser_pages.pages)


def _clean_handle(account: str) -> str:
    """Ник аккаунта X: только буквы, цифры и подчёркивание.

    Иначе в адрес попадёт мусор от модели — и мы откроем чужую страницу.
    """
    raw = str(account or "").strip().lstrip("@")
    allowed = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_"
    handle = "".join(ch for ch in raw if ch in allowed)
    return handle[:15]


async def _posts_with_images(
    ctx: Any, items: list[Any], *, max_images: int = 5
) -> list[dict[str, Any]]:
    """Посты и их картинки: текст плюс то, что на картинках.

    Картинку она видит сама: байты уходят в модель, а в тексте поста остаётся
    её описание — как с вложениями в Discord.
    """
    from ...channels.attachments import describe_image, fetch_image, prepare_image, save_image

    router = (ctx or {}).get("router")
    out: list[dict[str, Any]] = []
    left = max(0, int(max_images))
    for item in items:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or "").strip()
        title = str(item.get("title") or "").strip()
        pictures: list[dict[str, Any]] = []
        for url in list(item.get("images") or [])[:left]:
            fetched = await fetch_image(str(url))
            if fetched is None:
                continue
            data, kind = fetched
            left -= 1
            # Имя с расширением и без webp: иначе Discord покажет иконку файла.
            data, filename = prepare_image(data, kind, f"x-{url.rsplit('/', 1)[-1].split('?')[0]}")
            saved = save_image(data, filename)
            description = await describe_image(router, data)
            pictures.append(
                {
                    "url": str(url),
                    "path": saved,
                    "description": description,
                    "mark": "[картинка из поста]" if description else "",
                }
            )
            if left <= 0:
                break
        post = {"title": title, "text": text, "images": pictures}
        if pictures:
            described = "; ".join(
                f"{p['description']}" for p in pictures if p.get("description")
            )
            if described:
                post["text"] = f"{text} [на картинках: {described}]".strip()
        out.append(post)
    return out


def _selector_hint(selector: str) -> str:
    """Подсказка, какой селектор бы сработал.

    Модель сама придумывает селекторы и молча получает пустоту. Одна строка
    экономит ей круг и убирает целый класс бессмысленных ответов.
    """
    known = {
        "discord": "для Discord: «[data-list-item-id]»",
        "x.com": "для X: «article»",
        "twitter": "для X: «article»",
    }
    hints = [text for key, text in known.items() if key in selector.lower()]
    if not hints:
        hints = ["для Discord: «[data-list-item-id]», для X: «article»"]
    return "Подсказка: " + "; ".join(hints) + "."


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


def _register_web(registry: Registry) -> None:
    import httpx

    def _rss_text(xml: str, limit: int) -> list[str]:
        """Заголовки из RSS. Разбор — без внешних библиотек: ленты простые."""
        import html
        import re

        # <item> у некоторых лент с атрибутами («<item >»): жёсткий разбор
        # их молча терял, и лента выглядела пустой.
        items = re.findall(r"<item[^>]*>(.*?)</item>", xml, re.DOTALL)
        out: list[str] = []
        for item in items[:limit]:
            title = re.search(r"<title>(?:<!\[CDATA\[)?(.*?)(?:\]\]>)?</title>", item, re.DOTALL)
            link = re.search(r"<link>(?:<!\[CDATA\[)?(.*?)(?:\]\]>)?</link>", item, re.DOTALL)
            if not title:
                continue
            clean = html.unescape(re.sub(r"<[^>]+>", "", title.group(1))).strip()
            url = html.unescape(link.group(1).strip()) if link else ""
            out.append(f"{clean} — {url}" if url else clean)
        return out

    @registry.tool(
        "web.read_news",
        f"Прочитать свежие новости из RSS-лент ({', '.join(news_feeds())})",
        {
            "type": "object",
            "properties": {
                "source": {
                    "type": "string",
                    "description": f"лента: {' | '.join(news_feeds())}",
                },
                "limit": {"type": "integer", "description": "сколько заголовков, по умолчанию 5"},
            },
        },
        policy=READ,
        tags=["autonomy"],
    )
    async def web_read_news(source: str = "", limit: int = 5, **_: Any) -> dict[str, Any]:
        feeds = news_feeds()
        name = source if source in feeds else random.choice(list(feeds))
        async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
            resp = await client.get(feeds[name], headers={"User-Agent": USER_AGENT})
            resp.raise_for_status()
        return {"source": name, "items": _rss_text(resp.text, max(1, min(int(limit), 10)))}

    @registry.tool(
        "web.find_books",
        "Найти книги по теме в открытом каталоге. Длинная фраза сокращается "
        "до значащих слов: «книга про то, как читать людей» ищется по словам "
        "«читать людей». Если по теме ничего не нашлось — так и говорится, "
        "выдумывать книги нельзя.",
        {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "тема или название, по-русски или по-английски"},
                "limit": {"type": "integer"},
            },
            "required": ["query"],
        },
        policy=READ,
        tags=["autonomy"],
    )
    async def web_find_books(query: str, limit: int = 3, **_: Any) -> dict[str, Any]:
        from ...config import load_config
        from ..bookquery import search_variants

        cfg = load_config()
        variants = search_variants(
            query, cfg.autonomy.book_query_stopwords, cfg.autonomy.book_query_terms
        )
        if not variants:
            return {
                "ok": False,
                "reason": "запрос пустой: нечего искать",
                "query": query,
                "books": [],
            }
        books: list[dict[str, Any]] = []
        used = variants[0]
        async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
            for variant in variants:
                resp = await client.get(
                    BOOKS_API,
                    params={
                        "q": variant,
                        "limit": max(1, min(int(limit), 8)),
                        "fields": "title,author_name,first_publish_year",
                    },
                    headers={"User-Agent": USER_AGENT},
                )
                resp.raise_for_status()
                docs = resp.json().get("docs") or []
                books = [
                    {
                        "title": doc.get("title"),
                        "authors": (doc.get("author_name") or [])[:3],
                        "year": doc.get("first_publish_year"),
                    }
                    for doc in docs
                ]
                used = variant
                if books:
                    break
        if not books:
            # Честный пустой ответ: выдумывать книги нельзя.
            return {
                "ok": False,
                "reason": f"по запросу «{used}» в каталоге ничего не нашлось",
                "query": query,
                "search": used,
                "books": [],
                "hint": "попробуй другие слова или ищи через web.search",
            }
        return {"ok": True, "query": query, "search": used, "books": books}

    @registry.tool(
        "web.search",
        "Искать в интернете. Поисковик — DuckDuckGo: он отдаёт выдачу браузеру, "
        "а Google браузеру не доверяет. Возвращает заголовки, ссылки и короткие "
        "описания; читать найденное — инструментом browser.read.",
        {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "что ищем"},
                "limit": {"type": "integer", "description": "сколько результатов, по умолчанию 8"},
            },
            "required": ["query"],
        },
        policy=READ,
        tags=["autonomy"],
    )
    async def web_search(
        query: str = "", limit: int = 8, ctx: Any = None, **_: Any
    ) -> dict[str, Any]:
        from ...browser import SEARCH_RESULTS_JS

        tabs = _tabs(ctx)
        if tabs is None or not getattr(tabs, "available", False):
            return {"ok": False, "reason": "браузер не открыт"}
        text = str(query or "").strip()
        if not text:
            return {"ok": False, "reason": "нечего искать"}
        url = f"https://duckduckgo.com/?q={quote_plus(text)}"
        # Рабочая вкладка: одна на всё время. Через PageReader каждая выдача
        # открывала и закрывала вкладку — окно дёргалось на глазах.
        tab = await tabs.scratch()
        if tab is None:
            return {"ok": False, "reason": "не открылась рабочая вкладка"}
        opened = await tabs.open(url, tab=tab)
        if not opened.get("ok"):
            return opened
        data = await tabs.read(
            tab=tab,
            extract_js=SEARCH_RESULTS_JS,
            wait_selector="[data-testid='result']",
            limit=max(1, min(int(limit), 20)),
        )
        if not data.get("ok"):
            return data
        items = list(data.get("items") or data.get("cards") or [])
        if not items:
            return {
                "ok": False,
                "reason": "поиск ничего не вернул: страница не отрисовалась",
                "url": url,
            }
        return {"ok": True, "query": text, "url": url, "items": items}

    @registry.tool(
        "web.read_page",
        "Открыть страницу в браузере и прочитать её: заголовки или текст.",
        {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "адрес страницы, http или https"},
                "selector": {
                    "type": "string",
                    "description": "необязательно: css-селектор нужных элементов",
                },
                "limit": {"type": "integer", "description": "сколько заголовков, по умолчанию 20"},
            },
            "required": ["url"],
        },
        policy=READ,
        tags=["autonomy"],
    )
    async def web_read_page(
        url: str, selector: str = "", limit: int = 20, ctx: Any = None, **_: Any
    ) -> dict[str, Any]:
        reader = (ctx or {}).get("reader")
        if reader is None or not getattr(reader, "available", False):
            return {"ok": False, "reason": "браузер не открыт"}
        # С прокруткой: картинки на странице подгружаются лениво, и без прокрутки
        # в разборе их нет.
        return await reader.read(url, selector=selector, limit=limit, scroll=True)

    @registry.tool(
        "web.read_twitter",
        "Прочитать свежие посты из X (Twitter): страница аккаунта видна и без входа. "
        "Картинки постов тоже приходят — она их видит. Своего аккаунта и ленты в X "
        "у неё нет: читать можно чужие публичные страницы. Её список для листания "
        f"({len(twitter_accounts())}): {' | '.join(twitter_accounts())}.",
        {
            "type": "object",
            "properties": {
                "account": {
                    "type": "string",
                    "description": (
                        "аккаунт, любой публичный. Её список для листания: "
                        f"{' | '.join(twitter_accounts())}. Пусто — наугад из списка"
                    ),
                },
                "limit": {"type": "integer", "description": "сколько постов, по умолчанию 5"},
                "images": {
                    "type": "integer",
                    "description": "сколько картинок разглядеть, по умолчанию 5",
                },
            },
        },
        policy=READ,
        tags=["autonomy"],
    )
    async def web_read_twitter(
        account: str = "",
        limit: int = 5,
        images: int = 5,
        ctx: Any = None,
        **_: Any,
    ) -> dict[str, Any]:
        accounts = list(twitter_accounts())
        name = _clean_handle(account)
        if not name:
            if not accounts:
                return {"ok": False, "reason": "не заданы аккаунты X для чтения"}
            name = random.choice(accounts)
        # Её собственный аккаунт в X — это её же имя, и такой страницы у неё
        # нет: чужой с тем же именем отвечает чужими постами. Сказать про это
        # прямо лучше, чем молча открыть чужую страницу. Проверка идёт до
        # браузера: ответ «у тебя нет своего аккаунта» верен всегда.
        own = ""
        try:
            from ...config import load_config

            own = str(load_config().channel("discord").self_name or "").strip()
        except Exception:  # noqa: BLE001 - без конфига просто пропустим проверку
            own = ""
        if own and name.casefold() == own.casefold():
            return {
                "ok": False,
                "reason": (
                    f"«{name}» — это твоё имя, а своего аккаунта в X у тебя нет: "
                    "страница с таким именем чужая, и постов там не твоих. "
                    "Ленты у тебя тоже нет. Читай аккаунты из списка: "
                    + " | ".join(accounts[:10])
                ),
                "accounts": accounts,
            }
        reader = (ctx or {}).get("reader")
        if reader is None or not getattr(reader, "available", False):
            return {"ok": False, "reason": "браузер не открыт"}
        count = max(1, min(int(limit), 20))
        url = f"https://x.com/{name}"
        # Разбор свой: к постам нужны ещё и картинки. Лента подгружает их лениво,
        # поэтому страницу прокручиваем — иначе адресов картинок в разборе нет.
        data = await reader.read(
            url,
            extract_js=POSTS_WITH_IMAGES_JS,
            wait_selector="article",
            limit=count,
            raw=True,
            scroll=True,
        )
        if not data.get("ok"):
            return data
        items = list(data.get("items") or [])
        if not items:
            # Ничего не пришло: говорим об этом и показываем, что было
            # на странице. Молчаливый пустой список выглядит как «постов
            # нет», а на деле это поломка чтения.
            return {
                "ok": False,
                "reason": "лента X оказалась пустой",
                "title": str(data.get("title") or ""),
                "note": str(data.get("text") or "")[:400],
            }
        posts = await _posts_with_images(ctx, items, max_images=max(0, int(images)))
        return {"ok": True, "source": f"x.com/{name}", "items": posts}

    @registry.tool(
        "web.read_tweet",
        "Прочитать один пост X (Twitter) по ссылке: текст поста, автор, дата и "
        "картинка. Ссылка вида x.com/ник/status/номер — из неё делается "
        "запрос к эмбеддеру, а не к самому X: гостю X отдаёт страницу "
        "аккаунта вместо поста, и картинка не подгружается.",
        {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "ссылка на пост X"},
                "describe": {
                    "type": ["string", "boolean"],
                    "description": "описать картинку поста: вопрос своими словами; пусто — не разглядывать",
                },
            },
            "required": ["url"],
        },
        policy=READ,
    )
    async def web_read_tweet(
        url: str = "", describe: str = "", ctx: Any = None, **_: Any
    ) -> dict[str, Any]:
        parsed = _tweet_from_url(str(url or ""))
        if not parsed:
            return {
                "ok": False,
                "reason": "это не ссылка на пост X: нужен вид x.com/ник/status/номер",
            }
        handle, tweet_id = parsed
        # Эмбеддеры: fxtwitter отдаёт пост целиком, vxtwitter — другой формат
        # того же. Кто не ответил, спрашиваем следующего.
        for source in ("fxtwitter", "vxtwitter"):
            data = await _tweet_from_embedder(source, handle, tweet_id)
            if not data:
                continue
            tweet = data.get("tweet") or data
            if not tweet or not tweet.get("text"):
                continue
            return await _tweet_result(tweet, handle, tweet_id, ctx, str(describe or ""))
        return {"ok": False, "reason": "эмбеддер не отдал пост"}

    @registry.tool(
        "web.download",
        "Скачать файл из интернета и сохранить его: потом его можно отправить в Discord",
        {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "адрес файла, http или https"},
                "name": {
                    "type": "string",
                    "description": "имя файла, как сохранить (необязательно)",
                },
            },
            "required": ["url"],
        },
        policy=READ,
    )
    async def web_download(
        url: str, name: str = "", ctx: Any = None, **_: Any
    ) -> dict[str, Any]:
        from ...channels.attachments import prepare_image
        from ...config import load_config
        from ..files import save_download

        address = str(url or "").strip()
        if not address.startswith(("http://", "https://")):
            return {"ok": False, "reason": "нужен адрес http или https"}
        config = load_config()
        limit = int(config.channel("discord").max_file_mb) * 1024 * 1024
        try:
            async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
                resp = await client.get(address, headers={"User-Agent": USER_AGENT})
                resp.raise_for_status()
                data = resp.content
                kind = resp.headers.get("content-type", "").split(";")[0].strip().lower()
        except Exception as exc:  # noqa: BLE001 - сеть может отказать
            log.info("Файл не скачался: %s", type(exc).__name__)
            return {"ok": False, "reason": "не скачалось"}
        if not data:
            return {"ok": False, "reason": "файл пустой"}
        if len(data) > limit:
            return {"ok": False, "reason": f"файл слишком большой ({len(data) // 1024} КБ)"}
        filename = str(name or "").strip() or address.rstrip("/").rsplit("/", 1)[-1]
        if kind.startswith("image/"):
            # Картинка: имя с расширением и без webp, иначе Discord покажет
            # иконку файла вместо превью.
            data, filename = prepare_image(data, kind, filename)
        path = save_download(data, filename, config.root)
        if not path:
            return {"ok": False, "reason": "не сохранился"}
        return {"ok": True, "path": path, "size": len(data)}


# --- вкладки браузера ------------------------------------------------------------


def _tabs(ctx: Any) -> Any:
    """Вкладки браузера из контекста инструмента."""
    return (ctx or {}).get("tabs")


def _register_browser(registry: Registry) -> None:
    """Вкладки браузера: она сама выбирает, что открыть, и читает это.

    Отдельный инструмент под каждый сайт не нужен: открыть страницу, прочитать
    и закрыть вкладку умеет любой браузер. Под X, новости или что-то ещё
    ничего дописывать не приходится.
    """

    @registry.tool(
        "browser.tabs",
        "Список вкладок браузера: номер, заголовок, адрес",
        {"type": "object", "properties": {}},
        policy=READ,
        tags=["autonomy"],
    )
    async def browser_tabs(ctx: Any = None, **_: Any) -> dict[str, Any]:
        tabs = _tabs(ctx)
        if tabs is None or not getattr(tabs, "available", False):
            return {"ok": False, "reason": "браузер не открыт"}
        return {"ok": True, "tabs": await tabs.list_tabs()}

    @registry.tool(
        "browser.open",
        "Открыть страницу в браузере: новая вкладка или переход в уже открытую",
        {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": (
                        "адрес страницы, http или https. Пусто — открыть одну из "
                        f"её страниц: {' | '.join(browser_pages())}"
                    ),
                },
                "tab": {
                    "type": "integer",
                    "description": "номер вкладки из browser.tabs; 0 — новая",
                },
            },
        },
        policy=READ,
        tags=["autonomy"],
    )
    async def browser_open(
        url: str = "", tab: int = 0, ctx: Any = None, **_: Any
    ) -> dict[str, Any]:
        tabs = _tabs(ctx)
        if tabs is None or not getattr(tabs, "available", False):
            return {"ok": False, "reason": "браузер не открыт"}
        target = str(url or "").strip()
        if not target:
            pages = browser_pages()
            if not pages:
                return {"ok": False, "reason": "не задано, какие страницы открывать"}
            target = random.choice(list(pages))
        if int(tab or 0):
            return await tabs.open(target, tab=int(tab))
        # Без номера вкладки — в рабочую: новая вкладка в Chromium становится
        # активной, и окно выводится на экран. Рабочая вкладка тихая.
        return await tabs.open_in_scratch(target)

    @registry.tool(
        "browser.read",
        "Прочитать вкладку: заголовок страницы и её карточки (посты, статьи, записи)",
        {
            "type": "object",
            "properties": {
                "tab": {"type": "integer", "description": "номер вкладки; 0 — последняя"},
                "selector": {
                    "type": "string",
                    "description": (
                        "необязательно: css-селектор карточек вместо article. "
                        "Для Discord — «[data-list-item-id]», для X — «article»"
                    ),
                },
                "limit": {"type": "integer", "description": "сколько карточек, по умолчанию 10"},
            },
        },
        policy=READ,
        tags=["autonomy"],
    )
    async def browser_read(
        tab: int = 0, selector: str = "", limit: int = 10, ctx: Any = None, **_: Any
    ) -> dict[str, Any]:
        tabs = _tabs(ctx)
        if tabs is None or not getattr(tabs, "available", False):
            return {"ok": False, "reason": "браузер не открыт"}
        data = await tabs.read(tab=int(tab or 0), selector=selector, limit=limit)
        if not data.get("ok"):
            return data
        # TabManager отдаёт карточки под ключом cards, а не items: смотрели
        # не туда — и чтение страниц всегда «не выходило», хотя текст рядом был.
        items = list(data.get("cards") or data.get("items") or [])
        if items:
            return {**data, "items": items}
        # Карточек нет, но текст страницы есть: это чтение, а не пустота.
        # В тексте может быть мусор от интерфейса — поэтому вместе с ним
        # отдаём подсказку, какой селектор дал бы чистые карточки.
        page_text = str(data.get("text") or "").strip()
        if page_text:
            return {
                **data,
                "ok": True,
                "items": [],
                "text": page_text,
                "note": "карточек не нашлось, вот текст страницы целиком",
                "hint": _selector_hint(str(selector or "")),
            }
        # Пусто — это не «прочитала»: страница может быть пустой, а может
        # не подошёл селектор. Молчаливый пустой список она принимала за
        # прочитанное и отвечала не по тому разговору.
        return {
            "ok": False,
            "reason": (
                "прочитать не вышло: по этому селектору ничего не нашлось. "
                "Страница может быть пустой, а может селектор не подошёл. "
                + _selector_hint(str(selector or ""))
            ),
            "title": str(data.get("title") or ""),
            "text": str(data.get("text") or "")[:400],
            "hint": _selector_hint(str(selector or "")),
        }

    @registry.tool(
        "browser.controls",
        (
            "Показать поля, кнопки и ссылки страницы с готовыми селекторами: "
            "чтобы напечатать или нажать, не угадывая разметку"
        ),
        {
            "type": "object",
            "properties": {
                "tab": {"type": "integer", "description": "номер вкладки; 0 — последняя"},
                "limit": {
                    "type": "integer",
                    "description": "сколько элементов показать, по умолчанию 40",
                },
            },
        },
        policy=READ,
        tags=["autonomy"],
    )
    async def browser_controls(
        tab: int = 0, limit: int = 40, ctx: Any = None, **_: Any
    ) -> dict[str, Any]:
        """Интерактивные элементы страницы: что можно нажать и куда печатать.

        Селекторы настоящие: сняты с самой страницы. Угадывать разметку
        («input[name=q]», «#search_form_input») она не умеет — на DuckDuckGo
        поле поиска оказалось ``textarea[name=q]``, и четыре попытки подряд
        промахнулись.
        """
        tabs = _tabs(ctx)
        if tabs is None or not getattr(tabs, "available", False):
            return {"ok": False, "reason": "браузер не открыт"}
        return await tabs.controls(tab=int(tab or 0), limit=limit)

    @registry.tool(
        "browser.focus",
        "Переключить окно браузера на вкладку, чтобы человек её увидел",
        {
            "type": "object",
            "properties": {
                "tab": {"type": "integer", "description": "номер вкладки; 0 — последняя"},
            },
        },
        policy=READ,
        tags=["autonomy"],
    )
    async def browser_focus(tab: int = 0, ctx: Any = None, **_: Any) -> dict[str, Any]:
        tabs = _tabs(ctx)
        if tabs is None or not getattr(tabs, "available", False):
            return {"ok": False, "reason": "браузер не открыт"}
        return await tabs.focus(tab=int(tab or 0))

    @registry.tool(
        "browser.close",
        "Закрыть вкладку браузера (только ту, что открыла она сама)",
        {
            "type": "object",
            "properties": {
                "tab": {"type": "integer", "description": "номер вкладки; 0 — последняя"},
            },
        },
        policy=WRITE,
        tags=["autonomy"],
    )
    async def browser_close(tab: int = 0, ctx: Any = None, **_: Any) -> dict[str, Any]:
        tabs = _tabs(ctx)
        if tabs is None or not getattr(tabs, "available", False):
            return {"ok": False, "reason": "браузер не открыт"}
        return await tabs.close(tab=int(tab or 0))


    @registry.tool(
        "browser.act",
        (
            "Виртуальное действие в её браузере: клик, печать, клавиша, "
            "прокрутка. Окно не фокусируется и курсор не двигается"
        ),
        {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "description": (
                        "что сделать: click | double_click | right_click | hover | "
                        "type | fill | press | scroll | wait"
                    ),
                },
                "tab": {"type": "integer", "description": "номер вкладки; 0 — последняя"},
                "selector": {
                    "type": "string",
                    "description": (
                        "css-селектор элемента: на что нажать, куда печатать. "
                        "Если нет — клик идёт по координатам x и y"
                    ),
                },
                "text": {"type": "string", "description": "текст для type или fill"},
                "key": {
                    "type": "string",
                    "description": (
                        "клавиша для press: Enter, Tab, Escape, ArrowDown, Control+A"
                    ),
                },
                "x": {"type": "number", "description": "координата клика по окну"},
                "y": {"type": "number", "description": "координата клика по окну"},
                "button": {
                    "type": "string",
                    "description": "какая кнопка мыши: left (по умолчанию), right, middle",
                },
                "dx": {"type": "number", "description": "прокрутка по горизонтали"},
                "dy": {"type": "number", "description": "прокрутка по вертикали"},
                "milliseconds": {
                    "type": "integer",
                    "description": "сколько ждать, если action = wait",
                },
            },
            "required": ["action"],
        },
        policy=WRITE,
        tags=["autonomy"],
    )
    async def browser_act(
        action: str = "",
        tab: int = 0,
        selector: str = "",
        text: str = "",
        key: str = "",
        x: float | None = None,
        y: float | None = None,
        button: str = "left",
        dx: float = 0,
        dy: float = 0,
        milliseconds: int = 500,
        ctx: Any = None,
        **_: Any,
    ) -> dict[str, Any]:
        """Клики и клавиши в её собственном окне.

        Разрешения не нужно: это её Chrome, события идут в страницу, а не в
        операционную систему. Правила (где печатать нельзя, сколько ждать)
        лежат в политике, а не здесь.
        """
        tabs = _tabs(ctx)
        if tabs is None or not getattr(tabs, "available", False):
            return {"ok": False, "reason": "браузер не открыт"}
        policy = ((ctx or {}).get("policy") or {}).get("browser_act") or {}
        if not policy.get("enabled", True):
            return {"ok": False, "reason": "виртуальные действия в браузере выключены"}
        timeout_ms = int(policy.get("act_timeout_ms") or 8000)
        max_text = int(policy.get("act_max_text") or 2000)
        payload = str(text or "")[:max_text]
        return await tabs.act(
            action=action,
            tab=int(tab or 0),
            selector=selector,
            text=payload,
            key=key,
            x=x,
            y=y,
            button=button,
            dx=dx,
            dy=dy,
            milliseconds=milliseconds,
            timeout_ms=timeout_ms,
            no_typing_hosts=list(policy.get("act_no_typing_hosts") or []),
        )


# --- холст --------------------------------------------------------------------
# Рисование устроено так же, как крестики-нолики: правила и геометрия — в
# коде, а модель решает, что нарисовать. Штрихи она задаёт списком, программа
# их рисует, а посмотреть на результат она может сама.

CANVAS_COLORS = {
    "чёрный": "#111111",
    "черный": "#111111",
    "белый": "#ffffff",
    "красный": "#d64545",
    "синий": "#3b6fd4",
    "голубой": "#57b6d8",
    "зелёный": "#4a9c5c",
    "зеленый": "#4a9c5c",
    "жёлтый": "#e5b93c",
    "желтый": "#e5b93c",
    "оранжевый": "#e07b39",
    "фиолетовый": "#8a5cc4",
    "розовый": "#dd87b0",
    "коричневый": "#8a6242",
    "серый": "#9a9a9a",
}

CANVAS_SIZE = (900, 600)
MAX_STROKES = 200


def _canvas_color(raw: str) -> str:
    """Цвет: по-русски или hex-кодом."""
    text = str(raw or "").strip()
    if not text:
        return "#111111"
    if text.startswith("#"):
        return text
    return CANVAS_COLORS.get(text.casefold(), "#111111")


def _canvas_plan(strokes: Any) -> dict[str, Any]:
    """Штрихи в понятном программе виде: координаты — числа, цвет — hex."""
    items: list[dict[str, Any]] = []
    for stroke in (strokes or [])[:MAX_STROKES]:
        if not isinstance(stroke, dict):
            continue
        kind = str(stroke.get("type") or "line").casefold()
        color = _canvas_color(str(stroke.get("color") or ""))
        item: dict[str, Any] = {"type": kind, "color": color}
        for key in ("x", "y", "x1", "y1", "x2", "y2", "w", "h", "cx", "cy", "r"):
            if key in stroke:
                try:
                    item[key] = float(stroke[key])
                except (TypeError, ValueError):
                    continue
        if "r" in stroke:
            try:
                item["r"] = float(stroke["r"])
            except (TypeError, ValueError):
                pass
        items.append(item)
    return {"items": items}


def _register_canvas(registry: Registry) -> None:
    from ...config import load_config

    canvas_width, canvas_height = load_config().canvas_size

    @registry.tool(
        "canvas.draw",
        f"Нарисовать на холсте. Холст {canvas_width}×{canvas_height}, начало "
        "координат — левый верхний угол. Штрихи: line (x1,y1,x2,y2), rect (x,y,w,h), "
        "fill (x,y,w,h), circle (cx,cy,r), dot (x,y,r). Цвет: «красный», «синий» и другие "
        "названия или #rrggbb. clear=true — стереть и начать заново.",
        {
            "type": "object",
            "properties": {
                "strokes": {
                    "type": "array",
                    "description": "список штрихов",
                    "items": {"type": "object"},
                },
                "clear": {
                    "type": "integer",
                    "description": "1 — стереть холст перед рисованием",
                },
            },
            "required": ["strokes"],
        },
        policy=WRITE,
        tags=["autonomy"],
    )
    async def canvas_draw(
        strokes: Any = None, clear: int = 0, ctx: Any = None, **_: Any
    ) -> dict[str, Any]:
        from ...browser import CANVAS_DRAW_JS

        tabs = _tabs(ctx)
        if tabs is None or not getattr(tabs, "available", False):
            return {"ok": False, "reason": "браузер не открыт"}
        plan = _canvas_plan(strokes)
        if not plan["items"]:
            return {"ok": False, "reason": "нет ни одного штриха"}
        page = await _canvas_page(tabs, ctx)
        if page is None:
            return {"ok": False, "reason": "холст не открылся"}
        payload = {**plan, "clear": bool(int(clear))}
        result = await tabs.evaluate(tab=page, js=CANVAS_DRAW_JS, arg=payload)
        if not result.get("ok"):
            return result
        # Штрихи остаются в её папке: работа не пропадёт, даже если вкладка закроется.
        gateway = (ctx or {}).get("gateway")
        if gateway is not None:
            from ...tools.herfiles import write_file

            write_file(
                Path(getattr(gateway, "root", ".")),
                "data/her/canvas.json",
                json.dumps(payload, ensure_ascii=False, indent=1),
            )
        return {"ok": True, "drawn": len(plan["items"]), "tab": page}

    @registry.tool(
        "canvas.look",
        "Посмотреть на свой холст и понять, что получилось. Опиши, что видишь, "
        "и честно скажи, похоже ли на то, что ты задумывала.",
        {
            "type": "object",
            "properties": {
                "question": {"type": "string", "description": "что тебя интересует в картинке"},
            },
        },
        policy=READ,
        cooldown_s=5.0,
        tags=["autonomy"],
    )
    async def canvas_look(question: str = "", ctx: Any = None, **_: Any) -> dict[str, Any]:
        tabs = _tabs(ctx)
        if tabs is None or not getattr(tabs, "available", False):
            return {"ok": False, "reason": "браузер не открыт"}
        router = (ctx or {}).get("router")
        if router is None:
            return {"ok": False, "reason": "нечем смотреть"}
        page = await _canvas_page(tabs, ctx)
        if page is None:
            return {"ok": False, "reason": "холст не открылся"}
        shot = await tabs.screenshot(tab=page)
        if not shot.get("ok"):
            return shot
        ask = question or (
            "Что нарисовано на холсте? Опиши коротко и по-честски: формы, цвета, "
            "композиция. Если это не похоже ни на что осмысленное — так и скажи."
        )
        description = await router.describe_image("vision", shot.get("image") or b"", ask)
        return {
            "ok": True,
            "tab": page,
            "description": (description or "").strip(),
        }

    @registry.tool(
        "canvas.save",
        "Сохранить нарисованное на холсте как картинку и прикрепить к проекту. "
        "Так схема остаётся в её памяти: её можно потом показать, сравнить и "
        "описать.",
        {
            "type": "object",
            "properties": {
                "project_id": {
                    "type": "integer",
                    "description": "номер проекта; 0 — просто сохранить",
                },
                "name": {"type": "string", "description": "название файла"},
            },
        },
        policy=WRITE,
        tags=["autonomy"],
    )
    async def canvas_save(
        project_id: int = 0,
        name: str = "",
        conn: Any = None,
        ctx: Any = None,
        **_: Any,
    ) -> dict[str, Any]:
        from ...autonomy.projects import record_evidence

        tabs = _tabs(ctx)
        if tabs is None or not getattr(tabs, "available", False):
            return {"ok": False, "reason": "браузер не открыт"}
        page = await _canvas_page(tabs, ctx)
        if page is None:
            return {"ok": False, "reason": "холст не открылся"}
        shot = await tabs.screenshot(tab=page)
        data = shot.get("image") if isinstance(shot, dict) else None
        if not data:
            return {"ok": False, "reason": "снимок холста не получился"}
        gateway = (ctx or {}).get("gateway")
        root = Path(getattr(gateway, "root", ".")) if gateway is not None else Path(".")
        stem = "".join(
            ch for ch in str(name or "схема") if ch.isalnum() or ch in " _-"
        ).strip() or "схема"
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        target = root / "data" / "her" / f"canvas-{stamp}-{stem[:40]}.png"
        try:
            await asyncio.to_thread(target.parent.mkdir, parents=True, exist_ok=True)
            await asyncio.to_thread(target.write_bytes, bytes(data))
        except OSError as exc:
            return {"ok": False, "reason": f"не сохранилось: {exc}"}
        relative = str(target.relative_to(root)) if str(target).startswith(str(root)) else str(target)
        result: dict[str, Any] = {"ok": True, "path": relative}
        # Картина остаётся в памяти даже без проекта: иначе нарисованное
        # живёт только в перезаписываемом файле холста и пропадает вместе с
        # следующей картиной.
        from ...memory import images as image_memory

        image_id = 0
        if conn is not None:
            remembered = image_memory.remember_pictures(
                conn,
                [
                    {
                        "path": str(target),
                        "data": bytes(data),
                        "description": f"Картина, нарисованная на холсте: {stem}",
                        "label": target.name,
                    }
                ],
                source="canvas",
            )
            image_id = int(remembered[0]["id"]) if remembered else 0
            if image_id:
                result["image_id"] = image_id
        if project_id and conn is not None:
            if image_id:
                image_memory.link_image(conn, image_id, "project", int(project_id), stem)
            record_evidence(conn, int(project_id), "canvas.save", stem)
            result.update({"project_id": int(project_id)})
        return result


async def _canvas_page(tabs: Any, ctx: Any) -> int | None:
    """Номер вкладки с холстом: открыть, если её ещё нет."""
    from ...config import load_config

    cfg = load_config()
    url = f"http://{cfg.service.host}:{cfg.service.port}/canvas"
    for item in await tabs.list_tabs():
        if "/canvas" in str(item.get("url") or ""):
            return int(item.get("tab") or 0)
    opened = await tabs.open(url)
    if not opened.get("ok"):
        return None
    return int(opened.get("tab") or 0)


# --- серверы Discord ----------------------------------------------------------


def _register_discord(registry: Registry) -> None:
    """Серверы Discord: где она есть, что там написано и как она туда пишет.

    В чат (диалог) пересылается только личка. Серверные каналы она читает и
    пишет сама — но в разговор они не превращаются.
    """

    def _bot(ctx: Any) -> Any:
        return (ctx or {}).get("discord")

    @registry.tool(
        "discord.servers",
        "Список серверов Discord, где она состоит, и их каналов",
        {"type": "object", "properties": {}},
        policy=READ,
        tags=["autonomy"],
    )
    async def discord_servers(ctx: Any = None, **_: Any) -> dict[str, Any]:
        bot = _bot(ctx)
        if bot is None:
            return {"ok": False, "reason": "Discord не подключён"}
        return await bot.list_servers()

    @registry.tool(
        "discord.read_channel",
        "Открыть канал сервера Discord и прочитать последние сообщения",
        {
            "type": "object",
            "properties": {
                "server": {"type": "string", "description": "название сервера, если известно"},
                "channel": {"type": "string", "description": "название канала"},
                "limit": {"type": "integer", "description": "сколько сообщений, по умолчанию 15"},
            },
        },
        policy=READ,
        tags=["autonomy"],
    )
    async def discord_read_channel(
        server: str = "", channel: str = "", limit: int = 15, ctx: Any = None, **_: Any
    ) -> dict[str, Any]:
        bot = _bot(ctx)
        if bot is None:
            return {"ok": False, "reason": "Discord не подключён"}
        return await bot.read_server_channel(server=server, channel=channel, limit=limit)

    @registry.tool(
        "discord.write_channel",
        "Написать сообщение в канал сервера Discord",
        {
            "type": "object",
            "properties": {
                "server": {"type": "string", "description": "название сервера"},
                "channel": {"type": "string", "description": "название канала"},
                "text": {"type": "string", "description": "что написать"},
            },
            "required": ["text"],
        },
        policy=WRITE,
    )
    async def discord_write_channel(
        server: str = "", channel: str = "", text: str = "", ctx: Any = None, **_: Any
    ) -> dict[str, Any]:
        bot = _bot(ctx)
        if bot is None:
            return {"ok": False, "reason": "Discord не подключён"}
        return await bot.write_server_channel(server=server, channel=channel, text=text)

    @registry.tool(
        "discord.read_above",
        "Поднять переписку в Discord выше и прочитать, что там было до тега",
        {
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "description": "сколько сообщений, по умолчанию 10"},
            },
        },
        policy=READ,
        tags=["autonomy"],
    )
    async def discord_read_above(limit: int = 10, ctx: Any = None, **_: Any) -> dict[str, Any]:
        bot = _bot(ctx)
        if bot is None:
            return {"ok": False, "reason": "Discord не подключён"}
        return await bot.read_above(limit=limit)

    @registry.tool(
        "discord.friends",
        "Список друзей Discord: кому она может написать в личку",
        {"type": "object", "properties": {}},
        policy=READ,
        tags=["autonomy"],
    )
    async def discord_friends(ctx: Any = None, **_: Any) -> dict[str, Any]:
        bot = _bot(ctx)
        if bot is None:
            return {"ok": False, "reason": "Discord не подключён"}
        return await bot.list_friends()

    @registry.tool(
        "discord.chats",
        "Список бесед Discord: личные переписки и групповые беседы, между которыми она может переключаться",
        {"type": "object", "properties": {}},
        policy=READ,
        tags=["autonomy"],
    )
    async def discord_chats(ctx: Any = None, **_: Any) -> dict[str, Any]:
        bot = _bot(ctx)
        if bot is None:
            return {"ok": False, "reason": "Discord не подключён"}
        return await bot.list_chats()

    @registry.tool(
        "discord.open_chat",
        "Переключиться на беседу Discord: открыть её во вкладке и слушать её",
        {
            "type": "object",
            "properties": {
                "chat": {"type": "string", "description": "имя беседы из списка бесед"},
            },
            "required": ["chat"],
        },
        policy=READ,
        tags=["autonomy"],
    )
    async def discord_open_chat(chat: str = "", ctx: Any = None, **_: Any) -> dict[str, Any]:
        bot = _bot(ctx)
        if bot is None:
            return {"ok": False, "reason": "Discord не подключён"}
        return await bot.open_chat(chat=chat)

    @registry.tool(
        "discord.write_dm",
        "Написать в личку Discord: имя — из списка бесед, а если беседы нет — из списка друзей",
        {
            "type": "object",
            "properties": {
                "friend": {
                    "type": "string",
                    "description": "имя беседы или друга",
                },
                "text": {"type": "string", "description": "что написать"},
            },
            "required": ["friend", "text"],
        },
        policy=WRITE,
    )
    async def discord_write_dm(
        friend: str = "", text: str = "", ctx: Any = None, **_: Any
    ) -> dict[str, Any]:
        bot = _bot(ctx)
        if bot is None:
            return {"ok": False, "reason": "Discord не подключён"}
        return await bot.write_dm(user=friend, text=text)

    @registry.tool(
        "discord.send_file",
        "Отправить файл в Discord: свой снимок, обрезок, скачанное или то, "
        "что он назвал. Подпись — коротко, своими словами.",
        {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": (
                        "путь к файлу, например data/screenshots/shot-20261021-012759.png"
                    ),
                },
                "caption": {
                    "type": "string",
                    "description": "подпись к файлу (необязательно)",
                },
                "friend": {
                    "type": "string",
                    "description": "имя беседы или друга; пусто — его личка",
                },
                "server": {
                    "type": "string",
                    "description": "сервер Discord (если файл идёт в канал сервера)",
                },
                "channel": {
                    "type": "string",
                    "description": "канал сервера",
                },
            },
            "required": ["path"],
        },
        policy=WRITE,
        file_scope=ATTACH,
    )
    async def discord_send_file(
        path: str = "",
        caption: str = "",
        friend: str = "",
        server: str = "",
        channel: str = "",
        conn: Any = None,
        ctx: Any = None,
        **_: Any,
    ) -> dict[str, Any]:
        from ...config import load_config
        from ..files import attach_roots, mentioned_files, resolve_sendable

        bot = _bot(ctx)
        if bot is None:
            return {"ok": False, "reason": "Discord не подключён"}
        config = load_config()
        max_bytes = int(config.channel("discord").max_file_mb) * 1024 * 1024
        # Отправлять можно свои файлы и те, что он назвал своими словами.
        allowed = mentioned_files(conn, config.root)
        roots = attach_roots(config.root, config.tool_policy)
        target, reason = resolve_sendable(
            path,
            root=config.root,
            max_bytes=max_bytes,
            roots=roots,
            allowed=allowed,
        )
        if target is None:
            return {"ok": False, "reason": reason}
        result = await bot.send_file(
            path=str(target),
            caption=caption,
            chat=friend,
            server=server,
            channel=channel,
        )
        if result.get("ok"):
            log.info("Discord: отправила файл %s (%s)", target.name, result.get("source"))
        return result


# --- свои заметки и проекты -------------------------------------------------


def _thought_repeats(thought: str, past: list[str]) -> bool:
    """Такая мысль уже была? Повтор в дневнике — это шум, а не запись.

    Сравнение мягкое: смысл тот же, а слова могут отличаться на пару.
    """
    def words(value: str) -> set[str]:
        return {word for word in value.casefold().split() if len(word) >= 4}

    fresh = words(thought)
    if not fresh:
        return False
    for line in past:
        old = words(str(line or ""))
        if not old:
            continue
        share = len(fresh & old) / len(fresh | old)
        if share >= 0.6:
            return True
    return False


def _register_notes(registry: Registry) -> None:
    @registry.tool(
        "notes.write",
        "Оставить себе заметку в свой дневник",
        {
            "type": "object",
            "properties": {"text": {"type": "string", "description": "одна строка"}},
            "required": ["text"],
        },
        policy=WRITE,
        tags=["autonomy"],
    )
    async def notes_write(text: str, conn: Any = None, **_: Any) -> dict[str, Any]:
        from ...autonomy.activities import daily_note

        path = daily_note(conn, [text])
        return {"saved": text, "file": path}

    @registry.tool(
        "notes.cross_out",
        "Перечеркнуть запись в своём дневнике. Запись остаётся на месте — видно, "
        "что она была и почему её перечеркнули. Удалять записи нельзя, только "
        "зачёркивать.",
        {
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "кусок записи, которую перечёркиваешь (достаточно начало)",
                },
                "reason": {
                    "type": "string",
                    "description": "почему перечёркиваешь: обиделась, передумала, запись неактуальна",
                },
            },
            "required": ["text"],
        },
        policy=WRITE,
        tags=["autonomy"],
    )
    async def notes_cross_out(
        text: str = "", reason: str = "", conn: Any = None, **_: Any
    ) -> dict[str, Any]:
        from ...autonomy.activities import cross_out_note

        return cross_out_note(text, reason)

    @registry.tool(
        "projects.start",
        "Звести свой проект: то, чем ты собираешься заниматься сама. Тему "
        "придумываешь ты — та, которая тебе действительно интересна. Цель — "
        "одной строкой: что считается сделанным.",
        {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "название дела"},
                "goal": {"type": "string", "description": "что считается результатом"},
            },
            "required": ["title"],
        },
        policy=WRITE,
        tags=["autonomy"],
    )
    async def projects_start(
        title: str = "", goal: str = "", conn: Any = None, **_: Any
    ) -> dict[str, Any]:
        from ...autonomy.projects import create_project

        return create_project(conn, title, goal)

    @registry.tool(
        "projects.close",
        "Закрыть свой проект: он не удаляется, но больше не тянет. Закрытое можно "
        "снова открыть — поэтому видно, что было и чем она закончила.",
        {
            "type": "object",
            "properties": {
                "project_id": {"type": "integer", "description": "номер проекта"},
            },
            "required": ["project_id"],
        },
        policy=WRITE,
        tags=["autonomy"],
    )
    async def projects_close(
        project_id: int = 0, conn: Any = None, **_: Any
    ) -> dict[str, Any]:
        from ...autonomy.projects import close_project

        return close_project(conn, int(project_id))

    @registry.tool(
        "projects.progress",
        "Отметить, что сделала по своему проекту: только сделанное, в прошедшем "
        "времени. Намерение («начну», «записать») не считается делом — оно "
        "запишется как следующий шаг, а проект останется стоять. "
        "Записывать можно только то, что ты правда прочитала или посмотрела: "
        "если материала не было, отметка не засчитается, а текст уйдёт в "
        "следующий шаг. В заметке назови материал (название, автор, цитату) и "
        "то, что из него поняла. "
        "next_step — что собираешься делать дальше; это план, а не сделанное.",
        {
            "type": "object",
            "properties": {
                "project_id": {"type": "integer"},
                "note": {"type": "string", "description": "что именно сделала"},
                "next_step": {"type": "string", "description": "следующий шаг"},
            },
            "required": ["note"],
        },
        policy=WRITE,
        tags=["autonomy"],
    )
    async def projects_progress(
        project_id: int = 0,
        note: str = "",
        next_step: str = "",
        conn: Any = None,
        **_: Any,
    ) -> dict[str, Any]:
        from ...autonomy.projects import list_projects, rotate

        target = project_id or (rotate(conn) or {}).get("id", 0)
        if not target:
            active = list_projects(conn, only_active=True)
            target = active[0]["id"] if active else 0
        if not target:
            return {"ok": False, "reason": "нет проектов"}
        row = _add_progress(conn, target, note, next_step=next_step or None)
        if not row:
            return {"ok": False, "reason": "нет такого проекта"}
        if row.get("plan_only"):
            # Намерение — не дело: оно стало следующим шагом, а журнал и долг
            # остались как были. Так она перестаёт «начинать» каждый раз заново.
            return {
                "ok": False,
                "plan_only": True,
                "reason": "это план, а не сделанное: записала его в следующий шаг",
                "project": row,
            }
        if row.get("no_evidence"):
            # Не прочитала — значит, и разбора не было. Отметка не принята,
            # текст остался в следующем шаге, проект продолжает стоять.
            return {
                "ok": False,
                "no_evidence": True,
                "reason": (
                    "ничего не прочитано, поэтому отметка не принята: "
                    "прочитай материал и запиши, что из него поняла"
                ),
                "project": row.get("project") or row,
            }
        if row.get("not_grounded"):
            # Прочитала, но заметка ни о чём прочитанном: это отчёт о чтении.
            return {
                "ok": False,
                "not_grounded": True,
                "reason": row.get("reason") or "заметка не связана с прочитанным",
                "project": row.get("project") or row,
            }
        if row.get("wrong_project"):
            # Заметка про другой проект: в чужой журнал она попала бы незаметно.
            return {
                "ok": False,
                "wrong_project": True,
                "reason": row.get("reason") or "это заметка про другой проект",
                "project": row.get("project") or row,
            }
        saved = _remember_project_note(conn, row, note)
        return {"ok": True, "project": row, **({"knowledge": saved} if saved else {})}

    @registry.tool(
        "projects.source",
        "Прикрепить к проекту материал, который есть что прочитать: адрес "
        "страницы (url), поисковый запрос (query), файл в твоей папке (file) "
        "или кусок текста (text). Пока материала нет, проект стоит: записывать "
        "«я разобрала» не на чем.",
        {
            "type": "object",
            "properties": {
                "project_id": {"type": "integer", "description": "номер проекта"},
                "kind": {
                    "type": "string",
                    "description": "url | query | file | text",
                },
                "value": {"type": "string", "description": "сам материал"},
                "note": {"type": "string", "description": "зачем он тебе"},
            },
            "required": ["kind", "value"],
        },
        policy=WRITE,
        tags=["autonomy"],
    )
    async def projects_source(
        project_id: int = 0,
        kind: str = "",
        value: str = "",
        note: str = "",
        conn: Any = None,
        **_: Any,
    ) -> dict[str, Any]:
        from ...autonomy.projects import add_source, list_projects, rotate

        rotated = await run_db(rotate, conn) or {}
        target = project_id or rotated.get("id", 0)
        if not target:
            active = await run_db(list_projects, conn, only_active=True)
            target = active[0]["id"] if active else 0
        if not target:
            return {"ok": False, "reason": "нет проектов"}
        result = await run_db(add_source, conn, target, kind, value, note=note)
        if not result:
            return {"ok": False, "reason": "нет такого проекта"}
        if not result.get("ok"):
            return result
        row = await fetch_one_async(
            conn, "SELECT title FROM projects WHERE id = ?", (int(target),)
        )
        return {**result, "title": str(row["title"] or "") if row else ""}

    @registry.tool(
        "projects.sources",
        "Показать, какие материалы прикреплены к проектам и что ещё не прочитано.",
        {
            "type": "object",
            "properties": {
                "project_id": {"type": "integer", "description": "номер проекта; 0 — все"},
            },
        },
        policy=READ,
        tags=["autonomy"],
    )
    async def projects_sources(
        project_id: int = 0, conn: Any = None, **_: Any
    ) -> dict[str, Any]:
        from ...autonomy.projects import list_projects, list_sources

        items = list_projects(conn, only_active=True)
        if project_id:
            items = [item for item in items if int(item.get("id") or 0) == int(project_id)]
        result = []
        for item in items:
            sources = list_sources(conn, int(item.get("id") or 0))
            result.append(
                {
                    "project_id": int(item.get("id") or 0),
                    "title": str(item.get("title") or ""),
                    "goal": str(item.get("goal") or ""),
                    "sources": [
                        {
                            "kind": str(source.get("kind") or ""),
                            "value": str(source.get("value") or "")[:200],
                            "used": bool(source.get("used_ts")),
                        }
                        for source in sources
                    ],
                }
            )
        return {"ok": True, "projects": result}

    @registry.tool(
        "projects.attach",
        "Прикрепить картинку к проекту: схему, референс, кадр. По адресу или "
        "пути к файлу. Она посмотрит картинку, запомнит её и привяжет к "
        "проекту: картинка станет его материалом, по которому можно работать.",
        {
            "type": "object",
            "properties": {
                "project_id": {"type": "integer", "description": "номер проекта"},
                "url": {
                    "type": "string",
                    "description": "адрес картинки (http/https) или путь к файлу",
                },
                "note": {"type": "string", "description": "зачем она тебе"},
            },
            "required": ["url"],
        },
        policy=WRITE,
        tags=["autonomy"],
    )
    async def projects_attach(
        project_id: int = 0,
        url: str = "",
        note: str = "",
        conn: Any = None,
        ctx: Any = None,
        **_: Any,
    ) -> dict[str, Any]:
        from ...autonomy.projects import list_projects, record_evidence, rotate
        from ...channels.attachments import (
            describe_image,
            fetch_image,
            read_saved_image,
            save_image,
        )
        from ...memory import images as image_memory

        target = project_id or (rotate(conn) or {}).get("id", 0)
        if not target:
            active = list_projects(conn, only_active=True)
            target = active[0]["id"] if active else 0
        if not target:
            return {"ok": False, "reason": "нет проектов"}
        address = str(url or "").strip()
        if not address:
            return {"ok": False, "reason": "нужен адрес картинки или путь к файлу"}
        if address.startswith(("http://", "https://")):
            fetched = await fetch_image(address)
            if fetched is None:
                return {"ok": False, "reason": "не скачалось или это не картинка"}
            data, _kind = fetched
            name = address.split("?")[0].rsplit("/", 1)[-1] or "image.png"
        else:
            saved = read_saved_image(address)
            if saved is None:
                return {"ok": False, "reason": "не нашла такой картинки"}
            data, _kind = saved
            name = Path(address).name or "image.png"
        context = ctx or {}
        router = context.get("router")
        description = ""
        if router is not None:
            description = await describe_image(router, data, ask=str(note or ""))
        path = save_image(data, name)
        if not path:
            return {"ok": False, "reason": "картинку не сохранила"}
        remembered = await run_db(
            image_memory.remember_pictures,
            conn,
            [
                {
                    "path": path,
                    "data": data,
                    "description": description,
                    "label": name,
                }
            ],
            source="проект",
        )
        image_id = int(remembered[0]["id"]) if remembered else 0
        if image_id:
            await run_db(image_memory.link_image, conn, image_id, "project", int(target), note)
        # Картинка — тоже материал: после неё запись о проекте засчитывается.
        await run_db(record_evidence, conn, int(target), "projects.attach", description[:200])
        row = await fetch_one_async(
            conn, "SELECT title FROM projects WHERE id = ?", (int(target),)
        )
        return {
            "ok": True,
            "project_id": int(target),
            "title": str(row["title"] or "") if row else "",
            "image_id": image_id,
            "path": path,
            "description": description,
        }

    @registry.tool(
        "projects.plan",
        "Поставить себе следующий шаг по проекту, не выдавая его за сделанное. "
        "Так у тебя есть свои планы между разговорами.",
        {
            "type": "object",
            "properties": {
                "project_id": {"type": "integer", "description": "если 0 — выбери сама"},
                "next_step": {"type": "string", "description": "что сделать дальше"},
            },
            "required": ["next_step"],
        },
        policy=WRITE,
        tags=["autonomy"],
    )
    async def projects_plan(
        project_id: int = 0,
        next_step: str = "",
        conn: Any = None,
        **_: Any,
    ) -> dict[str, Any]:
        from ...autonomy.projects import list_projects, rotate, set_next_step

        target = project_id or (rotate(conn) or {}).get("id", 0)
        if not target:
            active = list_projects(conn, only_active=True)
            target = active[0]["id"] if active else 0
        if not target:
            return {"ok": False, "reason": "нет проектов"}
        row = set_next_step(conn, int(target), next_step)
        if row is None:
            return {"ok": False, "reason": "нет такого проекта"}
        return {"ok": True, "project": row}

    @registry.tool(
        "self.reflect",
        "Подумать вслух о том, что происходило, и записать мысль в дневник",
        {"type": "object", "properties": {}},
        policy=WRITE,
        tags=["autonomy"],
    )
    async def self_reflect(conn: Any = None, ctx: Any = None, **_: Any) -> dict[str, Any]:
        from ...autonomy.activities import ACTIVITY_WORDS, daily_note
        from ...memory.store import record_activity

        router = (ctx or {}).get("router")
        if router is None:
            return {"ok": False, "reason": "модель недоступна"}
        # Журнал её собственных дел: мысль должна быть о том, что правда было.
        # Без этого она сочиняет прошлое («вчера вечером ты был занят»).
        journal_rows = await fetch_all_async(
            conn,
            "SELECT target, result FROM activities WHERE kind='self' ORDER BY id DESC LIMIT 12",
        )
        journal = "\n".join(
            f"- {ACTIVITY_WORDS.get(row['target'], row['target'])}: {clamp(str(row['result']), activity_result_limit())}"
            for row in journal_rows
        ) or "пока ничего"
        # Её проекты: что она сама завела и над чем работает.
        from ...autonomy.projects import list_projects

        projects = (await run_db(list_projects, conn, only_active=True))[:6]
        project_lines = "\n".join(
            f"- «{item['title']}»: {item.get('goal') or 'цель не названа'}" for item in projects
        ) or "проектов пока нет"
        # Что она сама подметила: её база знаний.
        from ...memory.knowledge import list_records

        notes_rows = await run_db(list_records, conn, limit=6)
        knowledge_lines = "\n".join(
            f"- {item['title']}" for item in notes_rows
        ) or "пока ничего"
        # Прошлые записи дневника: чтобы мысль не повторяла вчерашнюю.
        from ...autonomy.activities import recent_notes

        past = "\n".join(recent_notes(lines=4)) or "дневник пока пуст"
        text = await router.complete(
            "summary",
            [
                {
                    "role": "system",
                    "content": (
                        "Ты — девушка, ИИ-компаньон. Это твой личный дневник: пиши о "
                        "себе — о своих делах, своих мыслях, о том, что захотелось и что "
                        "мешает. От первого лица женского рода, 1–2 предложения, без "
                        "списков. Не выдумывай: пиши только о том, что есть в списке дел, "
                        "в проектах и в заметках. Прошедшее не придумывай. Мысль должна "
                        "быть настоящей: если сказать нечего, скажи это прямо и подробнее."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Вот что ты на самом деле делала сегодня:\n{journal}\n\n"
                        f"Вот твои проекты:\n{project_lines}\n\n"
                        f"Вот что ты сама подметила и записала:\n{knowledge_lines}\n\n"
                        f"Вот что ты писала в дневнике недавно (не повторяй это):\n{past}\n\n"
                        "О чём ты сейчас думаешь? О себе."
                    ),
                },
            ],
            {"conversation": "reflect"},
        )
        thought = str(text or "").strip()
        # Мысль должна быть мыслью: пустая или из трёх слов — это не запись,
        # а шум. Повтор тоже: одна и та же мысль дважды ничего не добавляет.
        limits = load_limits()
        if len(thought) < int(getattr(limits, "thought_min_chars", 24)):
            return {
                "ok": False,
                "reason": "слишком коротко, чтобы это была мысль — записывать нечего",
            }
        if _thought_repeats(thought, recent_notes(lines=8)):
            return {"ok": False, "reason": "такая мысль уже записана — повтор не пишу"}
        # Срок, которого нет в данных, — это выдумка: «третью неделю» про
        # проект, заведённый сегодня утром. Такое переписывается, а если и
        # после переписки срок остался — записи не будет.
        from ...core.chronology import build_timeline, unsupported_period
        from ...solo import repair_period

        timeline = build_timeline(conn)
        claim = unsupported_period(thought, timeline)
        if claim:
            fixed = await repair_period(router, thought, claim, timeline)
            if not fixed:
                return {
                    "ok": False,
                    "reason": f"в мысли неподтверждённый срок: {claim}",
                }
            thought = fixed

        daily_note(conn, [f"мысль: {thought}"])
        record_activity(conn, "self", target="self.reflect", result=clamp(thought, activity_result_limit()))
        return {"ok": True, "thought": thought}


def _add_progress(
    conn: Any, project_id: int, note: str, *, next_step: str | None = None
) -> Any:
    from ...autonomy.projects import add_progress

    return add_progress(conn, project_id, note, next_step=next_step)


def _remember_project_note(conn: Any, project: dict[str, Any], note: str) -> dict[str, Any] | None:
    """Сделанное по проекту — ещё и в базу знаний: там его видят в разговоре."""
    from ...autonomy.projects import remember_in_knowledge

    try:
        return remember_in_knowledge(conn, project, note)
    except Exception:  # noqa: BLE001 - база знаний не должна отменять прогресс
        return None


# --- её файлы ----------------------------------------------------------------


def _register_files(registry: Registry) -> None:
    @registry.tool(
        "fs.write",
        "Записать файл в свою папку. Путь — относительно корня, например "
        "«data/her/заметка.md». Вне своей папки писать нельзя.",
        {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "путь файла"},
                "text": {"type": "string", "description": "что записать"},
                "append": {
                    "type": "integer",
                    "description": "1 — дописать в конец, 0 — перезаписать (по умолчанию)",
                },
            },
            "required": ["path", "text"],
        },
        policy=WRITE,
        tags=["autonomy"],
    )
    async def fs_write(
        path: str = "",
        text: str = "",
        append: int = 0,
        ctx: Any = None,
        **_: Any,
    ) -> dict[str, Any]:
        from ...tools.herfiles import write_file

        gateway = (ctx or {}).get("gateway")
        root = Path(getattr(gateway, "root", "."))
        # Сначала песочница, потом запись: иначе файл появился бы там, куда
        # писать нельзя.
        allowed, reason = gateway.check_path(str(root / path)) if gateway else (False, "нет шлюза")
        if not allowed:
            return {"ok": False, "reason": reason}
        return write_file(root, path, text, append=bool(int(append)))

    @registry.tool(
        "fs.read",
        "Прочитать свой файл.",
        {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "путь файла"},
                "limit": {"type": "integer", "description": "сколько строк, по умолчанию 400"},
            },
            "required": ["path"],
        },
        policy=READ,
        tags=["autonomy"],
    )
    async def fs_read(path: str = "", limit: int = 400, ctx: Any = None, **_: Any) -> dict[str, Any]:
        from ...tools.herfiles import read_file

        gateway = (ctx or {}).get("gateway")
        root = Path(getattr(gateway, "root", "."))
        allowed, reason = gateway.check_path(str(root / path)) if gateway else (False, "нет шлюза")
        if not allowed:
            return {"ok": False, "reason": reason}
        return read_file(root, path, limit=int(limit))

    @registry.tool(
        "fs.list",
        "Что лежит в папке: своей или вложенной.",
        {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "путь папки; пусто — своя папка"},
            },
        },
        policy=READ,
        tags=["autonomy"],
    )
    async def fs_list(path: str = "", ctx: Any = None, **_: Any) -> dict[str, Any]:
        from ...tools.herfiles import list_dir

        gateway = (ctx or {}).get("gateway")
        root = Path(getattr(gateway, "root", "."))
        target = str(root / path) if path else str(root)
        allowed, reason = gateway.check_path(target) if gateway else (False, "нет шлюза")
        if not allowed:
            return {"ok": False, "reason": reason}
        return list_dir(root, path)


# --- наблюдение за машиной ---------------------------------------------------


def _register_machine(registry: Registry) -> None:
    @registry.tool(
        "machine.observe",
        "Посмотреть, что сейчас происходит на компьютере (окно, нагрузка, простой)",
        {"type": "object", "properties": {}},
        policy=READ,
    )
    async def machine_observe(conn: Any = None, **_: Any) -> dict[str, Any]:
        from ...machine.sensors import snapshot

        data = snapshot()
        from ...memory.store import record_activity

        record_activity(conn, "machine", target="observe", result=str(data.get("summary", "")))
        return data


# --- одиночный чат -----------------------------------------------------------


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


# --- экран и окна -----------------------------------------------------------


async def _known_screen_names(ctx: Any) -> list[str]:
    """Настоящие названия для сверки: окна на экране и то, что есть в Discord.

    Сверять прочитанное не с чем, кроме как с этим списком: без него любое
    слово в кавычках выглядело бы выдумкой.
    """
    from ...machine.verify import known_windows

    names = [title for title in known_windows() if title]
    context = ctx or {}
    discord = context.get("discord")
    if discord is None:
        return names
    try:
        servers = await discord.list_servers()
        for server in servers.get("servers") or []:
            names.append(str(server.get("server") or ""))
            for channel in server.get("channels") or []:
                names.append(str(channel.get("channel") or ""))
        chats = await discord.list_chats()
        for chat in chats.get("chats") or []:
            names.append(str(chat.get("name") or ""))
    except Exception as exc:  # noqa: BLE001 - список имён не критичен
        log.debug("Список Discord не получился: %s", exc)
    return [name for name in names if name]


def _named_block(text: str, name: str) -> str:
    """Вырезать блок «ОПИСАНИЕ: ...» или «СЦЕНА: ...» из ответа модели."""
    match = re.search(
        rf"{re.escape(name)}\s*:\s*(.*?)(?=\n\s*(?:ОПИСАНИЕ|СЦЕНА)\s*:|\Z)",
        text or "",
        re.IGNORECASE | re.DOTALL,
    )
    return match.group(1).strip() if match else ""


def _register_screen(registry: Registry) -> None:
    @registry.tool(
        "screen.watch",
        "Включить или выключить режим слежения за экраном: снимок каждые "
        "несколько секунд, описание — когда картинка изменилась",
        {
            "type": "object",
            "properties": {
                "state": {
                    "type": "string",
                    "description": "включить | выключить | статус",
                },
                "window": {
                    "type": "string",
                    "description": (
                        "окно, за которым следить (например, «Discord»). "
                        "Пусто — следить за активным"
                    ),
                },
                "minutes": {
                    "type": "integer",
                    "description": "на сколько минут включить (по умолчанию — на полчаса)",
                },
            },
            "required": ["state"],
        },
        policy=READ,
        cooldown_s=5.0,
        tags=["autonomy"],
    )
    async def screen_watch(
        state: str = "статус",
        window: str = "",
        minutes: int = 0,
        conn: Any = None,
        ctx: Any = None,
        **_: Any,
    ) -> dict[str, Any]:
        from ...machine.watch import set_watch_mode, watch_mode
        from ...solo import screenshot_allowed_in

        context = ctx or {}
        policy = context.get("policy") or {}
        if not screenshot_allowed_in(policy):
            return {"ok": False, "reason": "снимки запрещены политикой"}
        action = str(state or "статус").strip().lower()
        if action in ("включить", "on", "вкл", "да", "start"):
            ttl = float(minutes) if int(minutes or 0) > 0 else 30.0
            result = set_watch_mode(conn, True, ttl, str(window or "").strip())
            where = f" за окном «{window}»" if window else ""
            result["description"] = (
                f"слежу за экраном{where}, пока не выключу сама"
            )
            return result
        if action in ("выключить", "off", "выкл", "нет", "stop"):
            result = set_watch_mode(conn, False)
            result["description"] = "больше не смотрю на экран сама"
            return result
        current = watch_mode(conn)
        current["description"] = (
            "слежу за экраном" if current.get("on") else "не слежу за экраном"
        )
        return current

    @registry.tool(
        "screen.look",
        "Посмотреть на экран своими глазами и сказать, что там происходит",
        {
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "что именно её интересует на экране",
                },
                "window": {
                    "type": "string",
                    "description": (
                        "окно, которое снять (например, «Discord»). Без этого "
                        "снимается то окно, в котором он сейчас работает: один "
                        "снимок читается в натуральную величину, и мелкий текст "
                        "виден. «весь экран» — снять весь рабочий стол, но мелкий "
                        "текст на нём прочитать не выйдет"
                    ),
                },
            },
        },
        policy=READ,
        cooldown_s=10.0,
    )
    async def screen_look(
        question: str = "", window: str = "", conn: Any = None, ctx: Any = None, **_: Any
    ) -> dict[str, Any]:
        from ...machine import privacy
        from ...machine.screen import (
            active_window_region,
            capture_scale,
            capture_screen,
            find_window,
            list_windows,
            read_text_in_image,
            shot_path,
            virtual_screen,
            window_rect,
        )
        from ...solo import SCREENSHOT_DIR, screenshot_allowed_in

        context = ctx or {}
        if not screenshot_allowed_in(context.get("policy")):
            return {"ok": False, "reason": "снимки экрана запрещены политикой"}
        router = context.get("router")
        if router is None:
            return {"ok": False, "reason": "нечем смотреть"}
        origin_x, origin_y, virtual_width, virtual_height = await asyncio.to_thread(
            virtual_screen
        )
        region: tuple[int, int, int, int] | None = None
        window_title = ""
        wide = False
        want = window.strip()
        if want and want.casefold() not in WHOLE_SCREEN_WORDS:
            found = await asyncio.to_thread(find_window, want)
            if found is None:
                return {"ok": False, "reason": f"окно «{want}» не нашлось"}
            hwnd, window_title = found
            rect = await asyncio.to_thread(window_rect, hwnd)
            if rect is None:
                return {"ok": False, "reason": f"окно «{window_title}» не показать нечем"}
            region = rect
        else:
            if want:
                # Попросили весь экран — так и делаем, но помечаем снимок
                # как ненадёжный для чтения текста.
                wide = True
            else:
                # Без явного окна берём то, в котором он сейчас работает:
                # снимок всего рабочего стола (два монитора в ряд) модель
                # уменьшает до своего размера, и мелкий текст рассыпается.
                active = await asyncio.to_thread(active_window_region)
                if active is not None:
                    region, window_title = active
                else:
                    wide = True
        denied = privacy.refusal_reason(region=region, title=window_title)
        if denied:
            # Личное окно: туда не смотрим, даже по прямой просьбе.
            return {"ok": False, "reason": denied}
        path = await asyncio.to_thread(
            capture_screen, shot_path(SCREENSHOT_DIR, "shot"), region=region
        )
        if path is None:
            return {"ok": False, "reason": "снимок не получился"}
        ask = question or (
            "Что сейчас происходит на экране? Опиши коротко: какие программы открыты, "
            "что видно в них и на что это похоже."
        )
        # Правило честности — всегда, даже когда вопрос задала она сама:
        # размытый текст модель додумывает, а потом говорит это как правду.
        # Про людей — тоже всегда: без одежды описание кадра молчит о том,
        # что персонаж почти голый.
        ask = f"{ask}\n\n{READ_SCREEN_RULES}\n\n{PEOPLE_RULES}"
        if privacy.last_masked():
            ask += (
                "\n\nЧасть кадра закрыта чёрным: там личное окно, его содержимое "
                "тебе не показывают. Про этот кусок ничего не говори и не "
                "выдумывай, что там было."
            )
        # Текст с экрана читает движок OCR: он не понимает картинку, но буквы
        # достаёт одинаково. Слова от него — настоящие, а всё, чего в списке
        # нет, модель не видела.
        ocr_text = await asyncio.to_thread(read_text_in_image, path)
        if ocr_text:
            ask += (
                "\n\nТекст на картинке, прочитанный движком OCR (буквы сняты с "
                "экрана буквально):\n"
                f"{ocr_text[:1200]}\n"
                "Слова отсюда написаны точно как на экране — на них опирайся. "
                "Движок мог пропустить мелкое или одиночное: если ты отчётливо "
                "видишь слово, которого в списке нет, напиши его, но добавь, что "
                "не уверена. Выдумывать то, чего нет ни в списке, ни на экране, "
                "нельзя."
            )
        if window_title:
            # Чтобы названные ею точки совпали с тем, куда кликает инструмент.
            ask += (
                f"\n\nЭто снимок окна «{window_title}» в натуральную величину. "
                "Точки на нём считаются от левого верхнего угла этого окна."
            )
        if wide:
            ask += (
                "\n\nЭто широкий снимок всего рабочего стола, а модель уменьшает "
                "его перед разбором. Мелкий текст на нём может быть нечитаем — "
                "пиши «неразборчиво» и не называй имён, которых не читаешь."
            )
        screen = {
            "width": virtual_width,
            "height": virtual_height,
            "left": origin_x,
            "top": origin_y,
            # Во сколько раз снимок меньше экрана: по этим координатам можно
            # потом нажать настоящую кнопку.
            "scale": round(capture_scale(), 3),
        }
        if window_title:
            # Снимок окна: координаты в нём — от левого верхнего угла окна.
            screen["window"] = window_title
            screen["origin"] = [region[0], region[1]] if region else []
            screen["size"] = [region[2], region[3]] if region else []
            screen["note"] = (
                "Снимок только этого окна, в натуральную величину. Точки на нём "
                "считаются от левого верхнего угла окна: нажимай через "
                f"input.click с window=«{window_title}» — так надёжнее."
            )
        from ...llm.router import VisionRefused

        frame = await asyncio.to_thread(path.read_bytes)
        try:
            description = await router.describe_image("vision", frame, ask)
        except VisionRefused:
            # Честный отказ: не выдаём его за описание и не делаем вид, что
            # кадр пуст. Она скажет, что не разглядела.
            return {
                "ok": False,
                "image": str(path),
                "description": "",
                "screen": screen,
                "reason": "все модели зрения отказались",
            }
        except Exception as exc:  # noqa: BLE001 - снимок есть, описания нет
            return {
                "ok": False,
                "image": str(path),
                "description": "",
                "screen": screen,
                "reason": str(exc) or type(exc).__name__,
            }
        text = (description or "").strip()
        # Сверка прочитанного: названные серверы и каналы сверяются с
        # настоящими. Не совпало — модель перечитывает кадр с подсказкой.
        known = await _known_screen_names(ctx)
        suspects = suspect_names(text, known) if known else []
        if suspects:
            listed = ", ".join(f"«{name}»" for name in suspects[:5])
            hint = (
                f"{ask}\n\nТы назвала {listed} — таких здесь нет. Настоящие названия: "
                f"{'; '.join(known[:12])}. Перечитай кадр и скажи без этих названий; "
                "если не уверена в слове — так и напиши «не уверена»."
            )
            try:
                fixed = await router.describe_image("vision", frame, hint)
            except Exception as exc:  # noqa: BLE001 - останется первый ответ
                log.info("Перечитать кадр с подсказкой не вышло: %s", exc)
                fixed = ""
            if fixed:
                text = str(fixed).strip()
                suspects = suspect_names(text, known)
        result: dict[str, Any] = {
            "ok": True,
            "image": str(path),
            "description": text,
            "ocr": ocr_text,
            "screen": screen,
            # Широкий снимок: текст на нём половина — догадка. Такое нельзя
            # класть в память как факт.
            "unverified": wide,
            # Названные имена, которых нет: она о них узнает, и это повод
            # не путать выдумку с правдой.
            "suspects": suspects,
            # Заголовки открытых окон — настоящие данные. Ими она отвечает
            # на вопрос «что у тебя открыто», не додумывая по мелкой картинке.
            # Личные окна в список не попадают: их названия — тоже личное.
            "windows": [
                str(item.get("title") or "")
                for item in await asyncio.to_thread(list_windows, limit=12)
                if not privacy.is_private_title(str(item.get("title") or ""))
            ],
        }
        # Кадр разбирается на части: в игре или программе может быть сразу
        # персонаж, место и стиль, и каждому нужен свой образ.
        parts = await _split_into_parts(
            router,
            conn,
            frame,
            ask=question,
            source="screen.look",
            source_path=str(path),
        )
        if parts.get("parts"):
            result["parts"] = parts["parts"]
            if parts.get("summary"):
                result["parts_summary"] = parts["summary"]
        return result

    @registry.tool(
        "screen.scene",
        (
            "Посмотреть на экран и, если хочется, представить сцену: что на кадре "
            "и как это могло произойти. Описание — факт, сцена — вымысел."
        ),
        {
            "type": "object",
            "properties": {
                "window": {
                    "type": "string",
                    "description": (
                        "окно, которое снять (например, «Discord»). Без этого "
                        "снимается активное окно"
                    ),
                },
            },
        },
        policy=READ,
        cooldown_s=10.0,
    )
    async def screen_scene(
        window: str = "", conn: Any = None, ctx: Any = None, **_: Any
    ) -> dict[str, Any]:
        from ...llm.router import VisionRefused
        from ...machine import privacy
        from ...machine.screen import (
            active_window_region,
            capture_screen,
            find_window,
            shot_path,
            window_rect,
        )
        from ...solo import SCREENSHOT_DIR, screenshot_allowed_in

        context = ctx or {}
        if not screenshot_allowed_in(context.get("policy")):
            return {"ok": False, "reason": "снимки экрана запрещены политикой"}
        router = context.get("router")
        if router is None:
            return {"ok": False, "reason": "нечем смотреть"}

        region: tuple[int, int, int, int] | None = None
        window_title = ""
        want = str(window or "").strip()
        if want and want.casefold() not in WHOLE_SCREEN_WORDS:
            found = await asyncio.to_thread(find_window, want)
            if found is None:
                return {"ok": False, "reason": f"окно «{want}» не нашлось"}
            hwnd, window_title = found
            region = await asyncio.to_thread(window_rect, hwnd)
            if region is None:
                return {"ok": False, "reason": f"окно «{window_title}» не показать нечем"}
        else:
            active = await asyncio.to_thread(active_window_region)
            if active is not None:
                region, window_title = active

        denied = privacy.refusal_reason(region=region, title=window_title)
        if denied:
            return {"ok": False, "reason": denied}
        path = await asyncio.to_thread(
            capture_screen, shot_path(SCREENSHOT_DIR, "scene"), region=region
        )
        if path is None:
            return {"ok": False, "reason": "снимок не получился"}
        ask = (
            "Посмотри на этот кадр. Сначала точно опиши, что видно: людей, позы, "
            "одежду, действия, текст. Не смягчай и не заменяй откровенное "
            "эвфемизмами: если на картинке взрослая сцена — назови её так, как "
            "видишь. Не выдумывай того, чего не видно; если деталь размыта, так и "
            "скажи «не видно». Потом, если хочется, придумай короткую сцену: как "
            "могло случиться то, что на кадре. Сцена — вымысел, а не факт. "
            "Раздели ответ строками «ОПИСАНИЕ:» и «СЦЕНА:»."
        )
        if privacy.last_masked():
            ask += (
                "\n\nЧасть кадра закрыта чёрным: там личное окно, его содержимое "
                "тебе не показывают. Про этот кусок ничего не говори."
            )
        if window_title:
            ask += f"\n\nЭто снимок окна «{window_title}»."
        try:
            data = await asyncio.to_thread(path.read_bytes)
            if hasattr(router, "describe_image_result"):
                result = await router.describe_image_result(
                    "vision_precise", data, ask, require_scene=True
                )
                text = result.text
            else:
                text = await router.describe_image("vision_precise", data, ask)
        except VisionRefused:
            return {
                "ok": False,
                "image": str(path),
                "reason": "все модели зрения отказались",
            }
        except Exception as exc:  # noqa: BLE001 - снимок есть, описания нет
            return {
                "ok": False,
                "image": str(path),
                "reason": str(exc) or type(exc).__name__,
            }

        text = str(text or "").strip()
        description = _named_block(text, "ОПИСАНИЕ") or text
        scene = _named_block(text, "СЦЕНА")
        return {
            "ok": True,
            "image": str(path),
            "window": window_title,
            "description": description.strip(),
            "scene": scene.strip(),
            # Сцену нельзя путать с увиденным: она вымышлена.
            "scene_is_fiction": True,
        }

    @registry.tool(
        "screen.capture",
        "Снимок экрана в файл: кусок экрана или одно окно.",
        {
            "type": "object",
            "properties": {
                "window": {
                    "type": "string",
                    "description": (
                        "окно, которое снять (например, «Discord»); "
                        "«весь экран» — значит снимок всего рабочего стола"
                    ),
                },
                "x": {"type": "integer", "description": "левая граница обрезки на экране"},
                "y": {"type": "integer", "description": "верхняя граница обрезки"},
                "width": {"type": "integer", "description": "ширина обрезки"},
                "height": {"type": "integer", "description": "высота обрезки"},
            },
        },
        policy=READ,
        cooldown_s=15.0,
    )
    async def screen_capture(
        window: str = "",
        x: int = 0,
        y: int = 0,
        width: int = 0,
        height: int = 0,
        conn: Any = None,
        ctx: Any = None,
        **_: Any,
    ) -> dict[str, Any]:
        from ...machine import privacy
        from ...machine.screen import (
            capture_screen,
            find_window,
            shot_path,
            virtual_screen,
            window_rect,
        )
        from ...solo import SCREENSHOT_DIR, screenshot_allowed_in

        if not screenshot_allowed_in((ctx or {}).get("policy")):
            return {"ok": False, "reason": "снимки экрана запрещены политикой"}
        region: tuple[int, int, int, int] | None = None
        title = ""
        want = str(window or "").strip()
        if want.casefold() in WHOLE_SCREEN_WORDS:
            # «Весь экран» — это не имя окна: значит, снимок всего рабочего стола.
            want = ""
        if want:
            found = await asyncio.to_thread(find_window, want)
            if found is None:
                return {"ok": False, "reason": f"окно «{want}» не нашлось"}
            _, title = found
            rect = await asyncio.to_thread(window_rect, found[0])
            if rect is None:
                return {"ok": False, "reason": f"окно «{title}» не показать нечем"}
            region = rect
        elif int(width) > 0 and int(height) > 0:
            # Обрезка: кусок экрана в его пикселях.
            left, top, screen_w, screen_h = await asyncio.to_thread(virtual_screen)
            x0 = max(int(x), left)
            y0 = max(int(y), top)
            x1 = min(int(x) + int(width), left + screen_w)
            y1 = min(int(y) + int(height), top + screen_h)
            if x1 - x0 < 8 or y1 - y0 < 8:
                return {"ok": False, "reason": "обрезать нечего: кусок слишком мал"}
            region = (x0, y0, x1 - x0, y1 - y0)
        denied = privacy.refusal_reason(region=region, title=title)
        if denied:
            return {"ok": False, "reason": denied}
        path = await asyncio.to_thread(
            capture_screen, shot_path(SCREENSHOT_DIR, "shot"), region=region
        )
        if path is None:
            return {"ok": False, "reason": "снимок не получился"}
        result: dict[str, Any] = {"ok": True, "image": str(path)}
        if region is not None:
            result["region"] = list(region)
        if title:
            result["window"] = title
        return result

    @registry.tool(
        "screen.send",
        "Отправить снимок экрана в Discord, не видя его самого: файл уходит "
        "в беседу сразу, а ты получаешь только подтверждение. Содержимое "
        "снимка тебе не показывают — не описывай его и не выдумывай. Если он "
        "просит снимок — это screen.send, а не screen.look.",
        {
            "type": "object",
            "properties": {
                "caption": {
                    "type": "string",
                    "description": "подпись к снимку (необязательно)",
                },
                "friend": {
                    "type": "string",
                    "description": "имя беседы или друга; пусто — его личка",
                },
                "server": {
                    "type": "string",
                    "description": "сервер Discord (если снимок идёт в канал сервера)",
                },
                "channel": {
                    "type": "string",
                    "description": "канал сервера",
                },
                "window": {
                    "type": "string",
                    "description": (
                        "окно, которое снять (название или часть названия); "
                        "пусто или «весь экран» — весь рабочий стол"
                    ),
                },
                "primary": {
                    "type": "boolean",
                    "description": "снять только основной монитор (если мониторов два)",
                },
                "delay_seconds": {
                    "type": "number",
                    "description": (
                        "сколько секунд подождать перед снимком («через 5 секунд»); "
                        "предел задан политикой"
                    ),
                },
            },
        },
        policy=WRITE,
        cooldown_s=10.0,
    )
    async def screen_send(
        caption: str = "",
        friend: str = "",
        server: str = "",
        channel: str = "",
        window: str = "",
        primary: bool = False,
        delay_seconds: float = 0.0,
        conn: Any = None,
        ctx: Any = None,
        **_: Any,
    ) -> dict[str, Any]:
        from ...config import load_config
        from ...machine import direct_send

        context = ctx or {}
        config = load_config()
        policy = context.get("policy") or config.tool_policy
        return await direct_send.send_screen(
            context.get("discord"),
            root=config.root,
            policy=policy,
            caption=caption,
            friend=friend,
            server=server,
            channel=channel,
            # Цель по умолчанию — та беседа, где он сейчас пишет.
            chat_id=str(context.get("chat_id") or ""),
            window=window,
            primary=bool(primary),
            delay_seconds=float(delay_seconds or 0.0),
        )

    @registry.tool(
        "image.parts",
        "Разложить картинку на части: персонаж, место, стиль, предмет, "
        "интерфейс. Каждая часть сохраняется отдельной картинкой и может "
        "стать опорой своего образа — так одна картинка даёт несколько "
        "образов сразу. url — адрес картинки или путь к файлу.",
        {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "адрес картинки (http/https) или путь к сохранённому файлу",
                },
                "question": {
                    "type": "string",
                    "description": "что именно её интересует на картинке",
                },
            },
            "required": ["url"],
        },
        policy=READ,
        cooldown_s=10.0,
    )
    async def image_parts(
        url: str = "", question: str = "", conn: Any = None, ctx: Any = None, **_: Any
    ) -> dict[str, Any]:
        from ...channels.attachments import fetch_image, read_saved_image
        from ...solo import screenshot_allowed_in

        context = ctx or {}
        if not screenshot_allowed_in(context.get("policy")):
            return {"ok": False, "reason": "смотреть запрещено политикой"}
        address = (url or "").strip()
        if not address:
            return {"ok": False, "reason": "нужен адрес картинки или путь к файлу"}
        if address.startswith(("http://", "https://")):
            fetched = await fetch_image(address)
            if fetched is None:
                return {"ok": False, "reason": "не скачалось или это не картинка"}
            data = fetched[0]
        else:
            saved = read_saved_image(address)
            if saved is None:
                return {"ok": False, "reason": "не нашла такой картинки"}
            data = saved[0]
        router = context.get("router")
        parts = await _split_into_parts(
            router,
            conn,
            data,
            ask=question,
            source="image.parts",
        )
        if not parts.get("parts"):
            return {
                "ok": False,
                "reason": str(parts.get("reason") or "разобрать кадр не вышло"),
            }
        return {
            "ok": True,
            "summary": str(parts.get("summary") or ""),
            "parts": parts.get("parts") or [],
            "skipped": parts.get("skipped") or [],
        }

    @registry.tool(
        "image.look",
        "Посмотреть на картинку и сказать, что на ней: по адресу или по пути к файлу",
        {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "адрес картинки (http/https) или путь к сохранённому файлу",
                },
                "question": {
                    "type": "string",
                    "description": "что именно её интересует на картинке",
                },
            },
            "required": ["url"],
        },
        policy=READ,
        cooldown_s=5.0,
    )
    async def image_look(
        url: str = "", question: str = "", conn: Any = None, ctx: Any = None, **_: Any
    ) -> dict[str, Any]:
        from ...channels.attachments import (
            describe_image,
            fetch_image,
            read_saved_image,
            save_image,
        )
        from ...solo import screenshot_allowed_in

        context = ctx or {}
        # Смотреть вообще — по тому же правилу, что и снимки экрана.
        if not screenshot_allowed_in(context.get("policy")):
            return {"ok": False, "reason": "смотреть запрещено политикой"}
        address = (url or "").strip()
        if not address:
            return {"ok": False, "reason": "нужен адрес картинки или путь к файлу"}
        path = ""
        if address.startswith(("http://", "https://")):
            fetched = await fetch_image(address)
            if fetched is None:
                return {"ok": False, "reason": "не скачалось или это не картинка"}
            data, _kind = fetched
        else:
            # Уже сохранённая картинка: то, что она видела раньше.
            saved = read_saved_image(address)
            if saved is None:
                return {"ok": False, "reason": "не нашла такой картинки"}
            data, _kind = saved
        router = context.get("router")
        description = await describe_image(router, data, ask=question)
        if not description:
            return {"ok": False, "reason": "не разглядела"}
        if not path:
            name = address.split("?")[0].rsplit("/", 1)[-1] or "image.png"
            path = save_image(data, name)
        result: dict[str, Any] = {"ok": True, "description": description, "image": path}
        # Кадр разбирается на части: в одной картинке может быть сразу
        # персонаж, место и стиль, и каждому нужен свой образ.
        parts = await _split_into_parts(
            router,
            conn,
            data,
            ask=question,
            source="image.look",
            source_path=path,
        )
        if parts.get("parts"):
            result["parts"] = parts["parts"]
            if parts.get("summary"):
                result["parts_summary"] = parts["summary"]
        return result

    @registry.tool(
        "apps.windows",
        "Посмотреть, какие окна сейчас открыты на компьютере",
        {"type": "object", "properties": {}},
        policy=READ,
    )
    async def apps_windows(conn: Any = None, **_: Any) -> dict[str, Any]:
        from ...machine import privacy
        from ...machine.screen import list_windows

        windows = [
            item
            for item in await asyncio.to_thread(list_windows, limit=20)
            if not privacy.is_private_title(str(item.get("title") or ""))
        ]
        return {
            "ok": True,
            "count": len(windows),
            "windows": [item["title"] for item in windows],
        }


# --- управление машиной -------------------------------------------------------
#
# Переключать окна, запускать приложения, печатать и нажимать. Всё это —
# вмешательство, поэтому правила лежат в политике, а ввод и нажатия
# спрашивают подтверждения: человек в этот момент может печатать сам.


def _control_denied(tool_name: str, ctx: Any) -> str:
    """Политика запретила действие? Вернём причину, иначе — пусто."""
    from ...machine.control import check_action

    allowed, reason = check_action((ctx or {}).get("policy"), tool_name)
    return "" if allowed else reason


def _register_control(registry: Registry) -> None:
    @registry.tool(
        "apps.focus",
        "Переключиться на другое окно: указать часть названия окна",
        {
            "type": "object",
            "properties": {
                "title": {
                    "type": "string",
                    "description": "часть названия окна, например «Блокнот»",
                }
            },
            "required": ["title"],
        },
        policy=WRITE,
        cooldown_s=3.0,
    )
    async def apps_focus(
        title: str = "", conn: Any = None, ctx: Any = None, **_: Any
    ) -> dict[str, Any]:
        from ...machine.input import active_window_title, focus_window

        denied = _control_denied("apps.focus", ctx)
        if denied:
            return {"ok": False, "reason": denied}
        result = await asyncio.to_thread(focus_window, title)
        if not result.get("ok"):
            return result
        result["active_window"] = await asyncio.to_thread(active_window_title)
        return result

    @registry.tool(
        "apps.launch",
        "Запустить приложение из разрешённого списка",
        {
            "type": "object",
            "properties": {
                "app": {
                    "type": "string",
                    "description": "имя приложения из списка разрешённых",
                }
            },
            "required": ["app"],
        },
        policy=WRITE,
        cooldown_s=5.0,
    )
    async def apps_launch(
        app: str = "", conn: Any = None, ctx: Any = None, **_: Any
    ) -> dict[str, Any]:
        from ...machine.control import launch_allowlist, launch_commands, resolve_launch
        from ...machine.input import launch_app

        denied = _control_denied("apps.launch", ctx)
        if denied:
            return {"ok": False, "reason": denied}
        policy = (ctx or {}).get("policy") or {}
        allowed = launch_allowlist(policy)
        if not allowed:
            # Пустой список — значит, запуск выключен: как и с действиями
            # машины. Раньше пустой список снимал проверку целиком, и
            # запускалось что угодно.
            return {
                "ok": False,
                "reason": "запуск приложений выключен политикой",
                "allowed": [],
            }
        # «Блокнот» — это notepad из списка: она говорит по-русски, а имена
        # в политике английские. Синонимы не расширяют список разрешённых.
        name = resolve_launch(policy, app)
        if not name:
            return {
                "ok": False,
                "reason": f"«{app}» не в списке разрешённых",
                "allowed": allowed,
            }
        return await asyncio.to_thread(launch_app, name, launch_commands(policy))

    @registry.tool(
        "input.type",
        "Напечатать текст в окне: указать окно, чтобы текст не ушёл в чужое",
        {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "что напечатать"},
                "window": {
                    "type": "string",
                    "description": "окно, в котором печатать: часть названия",
                },
            },
            "required": ["text"],
        },
        policy=WRITE,
        cooldown_s=2.0,
    )
    async def input_type(
        text: str = "",
        window: str = "",
        conn: Any = None,
        ctx: Any = None,
        **_: Any,
    ) -> dict[str, Any]:
        from ...machine.input import active_window_title, focus_window, type_text

        denied = _control_denied("input.type", ctx)
        if denied:
            return {"ok": False, "reason": denied}
        if window:
            # Окно указано — печатаем только в него. Не переключились: печатать
            # нельзя, иначе текст уйдёт туда, куда человек не ждёт.
            focused = await asyncio.to_thread(focus_window, window)
            if not focused.get("ok"):
                return {
                    "ok": False,
                    "reason": focused.get("reason") or "не переключилась",
                    "active_window": await asyncio.to_thread(active_window_title),
                }
        result = await asyncio.to_thread(type_text, text)
        result["active_window"] = await asyncio.to_thread(active_window_title)
        return result

    @registry.tool(
        "input.click",
        "Нажать кнопкой мыши в точке снимка экрана",
        {
            "type": "object",
            "properties": {
                "x": {
                    "type": "number",
                    "description": "координата по горизонтали на снимке экрана",
                },
                "y": {
                    "type": "number",
                    "description": "координата по вертикали на снимке экрана",
                },
                "button": {
                    "type": "string",
                    "description": "left, right или middle",
                },
                "window": {
                    "type": "string",
                    "description": "окно: координаты считаются от его угла",
                },
                "space": {
                    "type": "string",
                    "description": "image — по снимку (по умолчанию), screen — по экрану",
                },
            },
            "required": ["x", "y"],
        },
        policy=WRITE,
        cooldown_s=2.0,
    )
    async def input_click(
        x: float = 0,
        y: float = 0,
        button: str = "left",
        window: str = "",
        space: str = "image",
        conn: Any = None,
        ctx: Any = None,
        **_: Any,
    ) -> dict[str, Any]:
        from ...machine.input import active_window_title, click

        denied = _control_denied("input.click", ctx)
        if denied:
            return {"ok": False, "reason": denied}
        result = await asyncio.to_thread(
            click, int(x), int(y), button=button, window=window, space=space
        )
        result["active_window"] = await asyncio.to_thread(active_window_title)
        return result

    @registry.tool(
        "input.key",
        "Нажать клавишу или сочетание клавиш: enter, ctrl+s, alt+tab",
        {
            "type": "object",
            "properties": {
                "key": {"type": "string", "description": "клавиша или сочетание"},
            },
            "required": ["key"],
        },
        policy=WRITE,
        cooldown_s=2.0,
    )
    async def input_key(
        key: str = "", conn: Any = None, ctx: Any = None, **_: Any
    ) -> dict[str, Any]:
        from ...machine.input import active_window_title, press_key

        denied = _control_denied("input.key", ctx)
        if denied:
            return {"ok": False, "reason": denied}
        result = await asyncio.to_thread(press_key, key)
        result["active_window"] = await asyncio.to_thread(active_window_title)
        return result


# --- Steam ------------------------------------------------------------------


def _register_steam(registry: Registry) -> None:
    """Steam: библиотека, профиль, достижения, новости и запуск игры.

    Клиент умеет переключать вкладки сам — по ссылке steam://, а не кликами
    по пикселям. Установленные игры читаются из манифестов Steam, профиль и
    достижения — из открытых страниц сообщества: она видит настоящие названия
    и числа, а не догадки по снимку экрана.
    """

    def _named(query: str) -> tuple[dict[str, Any] | None, str]:
        """Одна игра по названию или appid. Несколько — честный вопрос."""
        from ..steam import find_games, installed_games

        games = installed_games()
        if not games:
            return None, "не нашла Steam с установленными играми на этой машине"
        text = str(query or "").strip()
        if not text:
            return None, "какую игру? назови её или appid"
        found = find_games(text, games)
        if not found:
            names = ", ".join(game["name"] for game in games[:12])
            return None, f"не нашла «{text}» среди установленных. Есть: {names}"
        if len(found) > 1:
            names = ", ".join(game["name"] for game in found[:8])
            return None, f"под «{text}» подходит несколько игр: {names}. Уточни, какая"
        return found[0], ""

    @registry.tool(
        "steam.library",
        "Мои игры в Steam: что установлено, сколько занимает и сколько наиграно",
        {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "часть названия, если нужна одна игра",
                }
            },
        },
        policy=READ,
        cooldown_s=2.0,
    )
    async def steam_library(query: str = "", **_: Any) -> dict[str, Any]:
        from datetime import UTC, datetime

        from ..steam import find_games, installed_games, playtime

        games = installed_games()
        if not games:
            return {"ok": False, "reason": "не нашла игры Steam на этой машине"}
        usage = playtime()
        for game in games:
            stats = usage.get(game["appid"]) or {}
            minutes = int(stats.get("minutes") or 0)
            game["hours"] = round(minutes / 60, 1)
            stamp = int(stats.get("last_played") or 0)
            game["last_played"] = (
                datetime.fromtimestamp(stamp, UTC).strftime("%Y-%m-%d") if stamp > 0 else ""
            )
        text = str(query or "").strip()
        if text:
            games = find_games(text, games)
            if not games:
                return {"ok": False, "reason": f"не нашла «{text}» среди установленных"}
        return {"ok": True, "count": len(games), "games": games}

    @registry.tool(
        "steam.profile",
        "Мой профиль Steam: ник, статус, сколько играл за две недели, во что больше всего",
        {"type": "object", "properties": {}},
        policy=READ,
        cooldown_s=5.0,
    )
    async def steam_profile(**_: Any) -> dict[str, Any]:
        from ..steam import profile

        return await profile()

    @registry.tool(
        "steam.achievements",
        "Достижения по игре: сколько открыто, сколько всего и какие недавно",
        {
            "type": "object",
            "properties": {
                "game": {
                    "type": "string",
                    "description": "название установленной игры или appid",
                }
            },
            "required": ["game"],
        },
        policy=READ,
        cooldown_s=3.0,
    )
    async def steam_achievements(game: str = "", **_: Any) -> dict[str, Any]:
        from ..steam import achievements

        found, reason = _named(game)
        if found is None:
            return {"ok": False, "reason": reason}
        result = await achievements(found["appid"], _steam_limit("achievements_limit"))
        result["name"] = found["name"]
        return result

    @registry.tool(
        "steam.news",
        "Последние новости и патчи по игре Steam",
        {
            "type": "object",
            "properties": {
                "game": {
                    "type": "string",
                    "description": "название установленной игры или appid",
                }
            },
            "required": ["game"],
        },
        policy=READ,
        cooldown_s=3.0,
    )
    async def steam_news(game: str = "", **_: Any) -> dict[str, Any]:
        from ..steam import news

        found, reason = _named(game)
        if found is None:
            return {"ok": False, "reason": reason}
        result = await news(found["appid"], _steam_limit("news_limit"))
        result["name"] = found["name"]
        return result

    @registry.tool(
        "steam.open",
        "Открыть вкладку в Steam: библиотеку, магазин, сообщество, друзей, "
        "загрузки, скриншоты, профиль — или страницу игры",
        {
            "type": "object",
            "properties": {
                "page": {
                    "type": "string",
                    "description": "библиотека, магазин, сообщество, друзья, "
                    "загрузки, скриншоты, профиль или игра",
                },
                "game": {
                    "type": "string",
                    "description": "название игры, если открываешь её страницу",
                },
            },
        },
        policy=WRITE,
        cooldown_s=2.0,
    )
    async def steam_open(page: str = "", game: str = "", **_: Any) -> dict[str, Any]:
        from ..steam import client_url, open_client

        appid = ""
        name = ""
        if str(game or "").strip():
            found, reason = _named(game)
            if found is None:
                return {"ok": False, "reason": reason}
            appid, name = found["appid"], found["name"]
        url = client_url(page or ("игра" if appid else ""), appid)
        if not url:
            return {
                "ok": False,
                "reason": f"не знаю такую вкладку: «{page}». Умею: библиотека, магазин, "
                "сообщество, друзья, загрузки, скриншоты, профиль, игра",
            }
        result = open_client(url)
        if result.get("ok") and name:
            result["name"] = name
        return result

    @registry.tool(
        "steam.launch",
        "Запустить установленную игру в Steam",
        {
            "type": "object",
            "properties": {
                "game": {
                    "type": "string",
                    "description": "название установленной игры или appid",
                }
            },
            "required": ["game"],
        },
        policy=WRITE,
        cooldown_s=3.0,
    )
    async def steam_launch(game: str = "", **_: Any) -> dict[str, Any]:
        from ..steam import open_client

        found, reason = _named(game)
        if found is None:
            return {"ok": False, "reason": reason}
        result = open_client(f"steam://rungameid/{found['appid']}")
        if result.get("ok"):
            result["name"] = found["name"]
        return result


def _steam_limit(name: str) -> int:
    """Порог из config.yaml: сколько достижений или новостей показывать."""
    from ...config import load_config

    return int(getattr(load_config().steam, name, 0) or 0)


__all__ = ["register_all"]
