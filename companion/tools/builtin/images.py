"""Инструменты картинок: поиск, образы, важность, ссылки."""

from __future__ import annotations

import asyncio
from typing import Any

from ...db.db import fetch_all_async, fetch_one_async, run_db
from ..registry import READ, WRITE, Registry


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
    """Картинки: поиск, похожие, важность, образы."""
    _register_images_search(registry)
    _register_images_importance(registry)
    _register_images_profiles(registry)
    _register_images_profiles_read(registry)
    _register_images_forget(registry)


def _register_images_search(registry: Registry) -> None:
    """Поиск картинок в памяти и похожих к ним."""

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


def _register_images_importance(registry: Registry) -> None:
    """Важность картинки и забвение."""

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


def _register_images_profiles(registry: Registry) -> None:
    """Образы: создание и работа с опорами."""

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


def _register_images_profiles_read(registry: Registry) -> None:
    """Чтение образов: список и проверка картинки."""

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


def _register_images_forget(registry: Registry) -> None:
    """Забыть картинку."""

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
