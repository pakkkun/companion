"""Её собственные проекты.

Проект — это то, что она делает сама, между разговорами: разобраться в чём-то,
вести свои заметки, нарисовать картинку. Темы выбирает она сама: завести
проект можно инструментом `projects.start`. Прогресс записывается честно,
потому что истории о себе она рассказывает из этого журнала.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime
from typing import Any

# Сколько проектов может быть одновременно и сколько она может завести за
# день. Ограничение техническое: «по сотне каждый день» — это уже не замысел,
# а мусор в базе.
MAX_ACTIVE = 10
MAX_PER_DAY = 10


def list_projects(conn: sqlite3.Connection, only_active: bool = False) -> list[dict[str, Any]]:
    sql = "SELECT * FROM projects"
    if only_active:
        sql += " WHERE status = 'active'"
    sql += " ORDER BY last_progress_ts IS NULL DESC, last_progress_ts DESC, id DESC"
    return [dict(row) for row in conn.execute(sql).fetchall()]


def create_project(
    conn: sqlite3.Connection, title: str, goal: str = ""
) -> dict[str, Any]:
    """Звести проект: она сама решает, чем будет заниматься.

    Темы придумывает она: заготовок нет, потому что чужие темы ей не её.
    """
    name = str(title or "").strip()[:120]
    if not name:
        return {"ok": False, "reason": "не названо, чем заниматься"}
    active = int(
        conn.execute(
            "SELECT COUNT(*) AS c FROM projects WHERE status = 'active'"
        ).fetchone()["c"]
    )
    if active >= MAX_ACTIVE:
        return {
            "ok": False,
            "reason": f"проектов уже {active}, новый не заводя: закончи старые",
        }
    today = int(
        conn.execute(
            "SELECT COUNT(*) AS c FROM projects "
            "WHERE created_at >= datetime('now', 'start of day')"
        ).fetchone()["c"]
    )
    if today >= MAX_PER_DAY:
        return {
            "ok": False,
            "reason": f"сегодня уже {today} новых проектов — это слишком много",
        }
    existing = conn.execute(
        "SELECT id, title FROM projects WHERE lower(title) = lower(?)", (name,)
    ).fetchone()
    if existing is not None:
        return {
            "ok": False,
            "reason": f"такой уже есть: «{existing['title']}»",
            "project_id": int(existing["id"]),
        }
    conn.execute(
        "INSERT INTO projects(title, goal, status, created_at) VALUES (?, ?, 'active', datetime('now'))",
        (name, str(goal or "").strip()[:400]),
    )
    row = conn.execute("SELECT * FROM projects WHERE id = last_insert_rowid()").fetchone()
    return {"ok": True, "project": dict(row)}


def close_project(conn: sqlite3.Connection, project_id: int) -> dict[str, Any]:
    """Закрыть проект: он не удаляется, а просто больше не тянет её.

    Закрытое можно открыть снова — поэтому в базе видно, что было и чем
    она закончила.
    """
    row = conn.execute("SELECT id, title, status FROM projects WHERE id = ?", (int(project_id),)).fetchone()
    if row is None:
        return {"ok": False, "reason": "нет такого проекта"}
    conn.execute(
        "UPDATE projects SET status = 'done', last_progress_ts = datetime('now') WHERE id = ?",
        (int(project_id),),
    )
    return {
        "ok": True,
        "project_id": int(row["id"]),
        "title": str(row["title"] or ""),
        "status": "done",
    }


def seed_projects(conn: sqlite3.Connection, seeds: list[dict[str, Any]] | None) -> int:
    """Посеять проекты из конфига — только если у неё их ещё нет.

    Заготовки в коде убрали: темы должны быть её. Но если человек описал
    проект в конфиге — это его слово, и оно выполняется.
    """
    if not seeds:
        return 0
    row = conn.execute("SELECT COUNT(*) AS c FROM projects").fetchone()
    if row and int(row["c"]) > 0:
        return 0
    created = 0
    for item in seeds:
        result = create_project(conn, str(item.get("title") or ""), str(item.get("goal") or ""))
        if result.get("ok"):
            created += 1
    return created


def add_progress(
    conn: sqlite3.Connection,
    project_id: int,
    note: str,
    *,
    next_step: str | None = None,
) -> dict[str, Any] | None:
    """Отметить продвижение. Это и есть «биография» проекта."""
    row = conn.execute("SELECT * FROM projects WHERE id = ?", (int(project_id),)).fetchone()
    if row is None:
        return None
    text = str(note or "").strip()[:400]
    merged = (row["notes"] or "").strip()
    stamp = datetime.now().strftime("%d.%m %H:%M")
    if text:
        merged = f"{merged}\n- [{stamp}] {text}".strip()
    fields = ["notes = ?", "last_progress_ts = datetime('now')"]
    params: list[Any] = [merged]
    if next_step is not None:
        fields += ["next_step = ?", "next_step_ts = datetime('now')"]
        params.append(str(next_step or "").strip()[:300])
    params.append(int(project_id))
    conn.execute(f"UPDATE projects SET {', '.join(fields)} WHERE id = ?", params)
    return dict(conn.execute("SELECT * FROM projects WHERE id = ?", (int(project_id),)).fetchone())


def set_next_step(
    conn: sqlite3.Connection, project_id: int, next_step: str
) -> dict[str, Any] | None:
    """Поставить себе следующий шаг, не выдавая его за уже сделанное."""
    row = conn.execute("SELECT id FROM projects WHERE id = ?", (int(project_id),)).fetchone()
    if row is None:
        return None
    conn.execute(
        "UPDATE projects SET next_step = ?, next_step_ts = datetime('now') WHERE id = ?",
        (str(next_step or "").strip()[:300], int(project_id)),
    )
    return dict(conn.execute("SELECT * FROM projects WHERE id = ?", (int(project_id),)).fetchone())


def rotate(conn: sqlite3.Connection) -> dict[str, Any] | None:
    """Выбрать проект, над которым есть смысл поработать: самый давно без прогресса."""
    projects = list_projects(conn, only_active=True)
    if not projects:
        return None
    projects.sort(key=lambda p: (p["last_progress_ts"] or "", p["created_at"] or ""))
    return projects[0]


__all__ = [
    "MAX_ACTIVE",
    "MAX_PER_DAY",
    "add_progress",
    "close_project",
    "create_project",
    "list_projects",
    "rotate",
    "seed_projects",
    "set_next_step",
]