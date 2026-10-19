"""Что она может делать сама.

Никаких выдуманных событий: каждая активность выполняется по-настоящему и попадает
в журнал, который потом видит и она, и панель.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime
from typing import Any

from ..memory.store import record_activity

# Что доступно без разрешения пользователя (совпадает с tools_policy.yaml)
SELF_ACTIVITY = (
    "games.play",
    "web.read_news",
    "web.find_books",
    "notes.write",
    "machine.observe",
    "projects.progress",
    "self.reflect",
)

WEIGHTS = {
    "games.play": 3,
    "web.read_news": 2,
    "web.find_books": 1,
    "notes.write": 1,
    "machine.observe": 1,
    "projects.progress": 2,
    "self.reflect": 1,
}

# О чём ей интересно подумать, когда она сама выбирает тему
READ_TOPICS = ("новости", "книги", "то, что он любит", "сны", "свои проекты")


async def do_activity(
    kind: str,
    gateway,  # noqa: ANN001 - ToolGateway
    conn: sqlite3.Connection,
    *,
    args: dict[str, Any] | None = None,
    channel: str = "system",
    ctx: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Выполнить активность через обычный шлюз — значит, те же правила и аудит."""
    if kind not in SELF_ACTIVITY:
        return {"ok": False, "reason": f"нечем заняться: {kind}"}
    result = await gateway.execute(kind, args or {}, channel=channel, ctx=ctx or {})
    record_activity(
        conn,
        kind="self",
        target=kind,
        result=str(result.value)[:200] if result.ok else f"не вышло: {result.reason}",
        note="сама, без просьбы",
    )
    return result.to_dict()


def weighted_choice(exclude: list[str] | None = None) -> str:
    """Взвешенный выбор занятия: игры и проекты любит больше, чем чтение."""
    import random

    pool = {k: v for k, v in WEIGHTS.items() if k not in (exclude or [])}
    if not pool:
        return "games.play"
    return random.choices(list(pool), weights=list(pool.values()))[0]


def daily_note(conn: sqlite3.Connection, lines: list[str]) -> str:
    """Оставить себе заметку в data/notes. Это её собственный дневник."""
    from ..config import load_config

    cfg = load_config()
    notes_dir = cfg.paths.data_dir / "notes"
    notes_dir.mkdir(parents=True, exist_ok=True)
    path = notes_dir / f"{datetime.now():%Y-%m}.md"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"\n## {datetime.now():%d.%m %H:%M}\n" + "\n".join(f"- {line}" for line in lines) + "\n")
    return str(path)


def recent_notes(lines: int = 6) -> list[str]:
    """Последние строки её дневника — то, что она реально записала.

    Читаем файлы, а не базу: дневник это обычные файлы, их можно открыть и почитать
    глазами, и он остаётся понятным человеку.
    """
    from ..config import load_config

    notes_dir = load_config().paths.data_dir / "notes"
    if not notes_dir.exists():
        return []
    files = sorted(notes_dir.glob("*.md"), reverse=True)
    out: list[str] = []
    for path in files:
        try:
            content = path.read_text(encoding="utf-8")
        except OSError:
            continue
        for raw in content.splitlines():
            line = raw.strip()
            if line.startswith("- "):
                out.append(f"{path.stem}: {line[2:].strip()}")
        if len(out) >= lines:
            break
    return out[-lines:][::-1]