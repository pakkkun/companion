"""Инструменты её заметок и проектов: дневник, дела, хроника."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ...config import load_limits
from ...db.db import fetch_all_async, fetch_one_async, run_db
from ...text import clamp
from ..registry import READ, WRITE, Registry
from .common import activity_result_limit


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
    """Заметки, проекты и размышления о своём дне."""
    _register_notes_diary(registry)
    _register_notes_projects(registry)
    _register_notes_materials(registry)
    _register_notes_attach(registry)
    _register_notes_plan(registry)
    _register_notes_reflect(registry)


def _register_notes_diary(registry: Registry) -> None:
    """Дневник: запись и зачёркивание."""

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


def _register_notes_projects(registry: Registry) -> None:
    """Проекты: начать, закрыть, отметить сделанное."""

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


def _register_notes_materials(registry: Registry) -> None:
    """Материалы проекта: источники, картинки и следующий шаг."""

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


def _register_notes_attach(registry: Registry) -> None:
    """Картинка как материал проекта."""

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


def _register_notes_plan(registry: Registry) -> None:
    """Следующий шаг по проекту."""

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


def _register_notes_reflect(registry: Registry) -> None:
    """Размышление о своём дне."""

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
