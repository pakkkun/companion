"""Её собственные проекты.

Проект — это то, что она делает сама, между разговорами: написать рассказ, выучить
правила игры, разобраться в чём-то. Прогресс записывается честно, потому что
истории о себе она рассказывает из этого журнала.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime
from typing import Any

STARTERS = [
    {
        "title": "выучить правила игры",
        "goal": "сыграть десять партий и перестать проигрывать всё подряд",
    },
    {
        "title": "разобраться во сне",
        "goal": "прочитать, как устроен сон, и написать по этому заметку",
    },
    {
        "title": "свой рассказ",
        "goal": "писать по абзацу за день, пока не будет три страницы",
    },
]


def ensure_starter_projects(conn: sqlite3.Connection) -> int:
    """Если проектов нет — заводим первые. Иначе у неё не будет своей жизни."""
    row = conn.execute("SELECT COUNT(*) AS c FROM projects").fetchone()
    if row and int(row["c"]) > 0:
        return 0
    created = 0
    for item in STARTERS:
        conn.execute(
            "INSERT INTO projects(title, goal, status, created_at) VALUES (?, ?, 'active', datetime('now'))",
            (item["title"], item["goal"]),
        )
        created += 1
    return created


def list_projects(conn: sqlite3.Connection, only_active: bool = False) -> list[dict[str, Any]]:
    sql = "SELECT * FROM projects"
    if only_active:
        sql += " WHERE status = 'active'"
    sql += " ORDER BY last_progress_ts IS NULL DESC, last_progress_ts DESC, id DESC"
    return [dict(row) for row in conn.execute(sql).fetchall()]


def add_progress(conn: sqlite3.Connection, project_id: int, note: str) -> dict[str, Any] | None:
    """Отметить продвижение. Это и есть «биография» проекта."""
    row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
    if row is None:
        return None
    merged = (row["notes"] or "").strip()
    stamp = datetime.now().strftime("%d.%m %H:%M")
    merged = f"{merged}\n- [{stamp}] {note}".strip()
    conn.execute(
        "UPDATE projects SET notes = ?, last_progress_ts = datetime('now') WHERE id = ?",
        (merged, project_id),
    )
    return dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())


def rotate(conn: sqlite3.Connection) -> dict[str, Any] | None:
    """Выбрать проект, над которым есть смысл поработать: самый давно без прогресса."""
    projects = list_projects(conn, only_active=True)
    if not projects:
        return None
    projects.sort(key=lambda p: (p["last_progress_ts"] or "", p["created_at"] or ""))
    return projects[0]