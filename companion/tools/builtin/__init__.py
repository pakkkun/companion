"""Встроенные инструменты компаньона.

Здесь только безопасные по умолчанию действия: время, память, игры и наблюдение.
Действия с доступом к файлам и командами появятся позже и тоже закроются песочницей.
"""

from __future__ import annotations

import random
from datetime import datetime
from typing import Any

from ..registry import READ, WRITE, Registry

WEEKDAYS = ("понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье")


def register_all(registry: Registry) -> Registry:
    _register_clock(registry)
    _register_memory(registry)
    _register_games(registry)
    _register_web(registry)
    _register_notes(registry)
    _register_machine(registry)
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
        "Запомнить факт о пользователе или об отношениях",
        {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "факт коротко, своими словами"},
                "subject": {
                    "type": "string",
                    "description": "user | her | relationship | project",
                },
            },
            "required": ["text"],
        },
        policy=WRITE,
    )
    async def memory_remember(
        text: str, subject: str = "user", conn: Any = None, **_: Any
    ) -> dict[str, Any]:
        from ...memory.store import add_fact, record_activity

        fact_id = add_fact(conn, text, subject=subject)
        record_activity(conn, "notes", target="memory", result=text[:120], note="запомнила сама")
        return {"fact_id": fact_id, "saved": text}

    @registry.tool(
        "memory.recall",
        "Найти в памяти то, что она помнит по запросу",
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

        fragments = retrieve(conn, query, limit=int(limit))
        return [fragment.to_dict() for fragment in fragments]


# --- игры ------------------------------------------------------------------

_GAMES = {
    "tic_tac_toe": "крестики-нолики",
    "coin_flip": "монетка",
    "dice": "кубик",
}


def _winner(board: list[str]) -> str:
    lines = (
        (0, 1, 2),
        (3, 4, 5),
        (6, 7, 8),
        (0, 3, 6),
        (1, 4, 7),
        (2, 5, 8),
        (0, 4, 8),
        (2, 4, 6),
    )
    for a, b, c in lines:
        if board[a] != "." and board[a] == board[b] == board[c]:
            return board[a]
    return ""


def _play_tic_tac_toe() -> dict[str, Any]:
    board = ["."] * 9
    moves: list[str] = []
    mark, turn = "X", "O"  # она X, соперник O
    for _ in range(9):
        if (win := _winner(board)) or "." not in board:
            result = {"win": "ничья"}
            if win == "X":
                result = {"win": "она"}
            elif win == "O":
                result = {"win": "соперник"}
            break
        index = random.randrange(9)
        while board[index] != ".":
            index = random.randrange(9)
        board[index] = mark
        moves.append(f"она: {index}")
        mark, turn = turn, mark
    else:
        result = {"win": "ничья"}

    cells = " ".join(board)
    return {
        "game": "tic_tac_toe",
        "board": cells,
        "moves": len(moves),
        "result": result["win"],
        "score": f"{cells}",
    }


def _register_games(registry: Registry) -> None:
    @registry.tool(
        "games.play",
        "Сыграть партию в простую игру (tic_tac_toe, coin_flip, dice)",
        {
            "type": "object",
            "properties": {"game": {"type": "string"}},
            "required": ["game"],
        },
        policy=READ,
        tags=["autonomy"],
    )
    async def games_play(game: str, conn: Any = None, **_: Any) -> dict[str, Any]:
        from ...memory.store import record_activity, record_game

        choice = game if game in _GAMES else random.choice(list(_GAMES))
        if choice == "tic_tac_toe":
            outcome = _play_tic_tac_toe()
            record_game(
                conn,
                "tic_tac_toe",
                opponent="случайный",
                score=outcome["board"],
                result=outcome["result"],
                moves=outcome["moves"],
            )
        elif choice == "coin_flip":
            side = random.choice(["орёл", "решка"])
            outcome = {"game": "coin_flip", "result": side}
            record_game(conn, "coin_flip", "случайный", side, side, 1)
        else:
            value = random.randint(1, 6)
            outcome = {"game": "dice", "result": value}
            record_game(conn, "dice", "случайный", str(value), "выпало", 1)
        record_activity(conn, "game", target=choice, result=str(outcome.get("result")))
        return outcome


# --- интернет (только чтение, без ключей) ----------------------------------
# Википедия с этого адреса отвечает 403 («robot policy»), поэтому источники другие:
# RSS-ленты новостей и каталог книг. Оба бесплатны и не требуют регистрации.

NEWS_FEEDS = {
    "lenta": "https://lenta.ru/rss/news",
    "tass": "https://tass.ru/rss/v2.xml",
    "nplus1": "https://nplus1.ru/rss",
    "habr": "https://habr.com/ru/rss/news/?fl=ru",
}
BOOKS_API = "https://openlibrary.org/search.json"
# Заголовки HTTP обязаны быть ASCII: кириллица в User-Agent роняет запрос целиком,
# и лента выглядит «сломанной», хотя сеть в порядке.
USER_AGENT = "companion/0.1 (local ai companion)"


def _register_web(registry: Registry) -> None:
    import httpx

    def _rss_text(xml: str, limit: int) -> list[str]:
        """Заголовки из RSS. Разбор — без внешних библиотек: ленты простые."""
        import re

        items = re.findall(r"<item>(.*?)</item>", xml, re.DOTALL)
        out: list[str] = []
        for item in items[:limit]:
            title = re.search(r"<title>(?:<!\[CDATA\[)?(.*?)(?:\]\]>)?</title>", item, re.DOTALL)
            link = re.search(r"<link>(?:<!\[CDATA\[)?(.*?)(?:\]\]>)?</link>", item, re.DOTALL)
            if not title:
                continue
            clean = re.sub(r"<[^>]+>", "", title.group(1)).strip()
            url = link.group(1).strip() if link else ""
            out.append(f"{clean} — {url}" if url else clean)
        return out

    @registry.tool(
        "web.read_news",
        "Прочитать свежие новости из русских RSS-лент",
        {
            "type": "object",
            "properties": {
                "source": {"type": "string", "description": "лента: lenta | tass | nplus1 | habr"},
                "limit": {"type": "integer", "description": "сколько заголовков, по умолчанию 5"},
            },
        },
        policy=READ,
        tags=["autonomy"],
    )
    async def web_read_news(source: str = "", limit: int = 5, **_: Any) -> dict[str, Any]:
        name = source if source in NEWS_FEEDS else random.choice(list(NEWS_FEEDS))
        async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
            resp = await client.get(NEWS_FEEDS[name], headers={"User-Agent": USER_AGENT})
            resp.raise_for_status()
        return {"source": name, "items": _rss_text(resp.text, max(1, min(int(limit), 10)))}

    @registry.tool(
        "web.find_books",
        "Найти книги по теме в открытом каталоге",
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
        async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
            resp = await client.get(
                BOOKS_API,
                params={"q": query, "limit": max(1, min(int(limit), 8)), "fields": "title,author_name,first_publish_year"},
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
        return {"query": query, "books": books}


# --- свои заметки и проекты -------------------------------------------------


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
        "projects.progress",
        "Отметить, что сделала по своему проекту",
        {
            "type": "object",
            "properties": {
                "project_id": {"type": "integer"},
                "note": {"type": "string"},
            },
            "required": ["note"],
        },
        policy=WRITE,
        tags=["autonomy"],
    )
    async def projects_progress(
        project_id: int = 0, note: str = "", conn: Any = None, **_: Any
    ) -> dict[str, Any]:
        from ...autonomy.projects import list_projects, rotate

        target = project_id or (rotate(conn) or {}).get("id", 0)
        if not target:
            active = list_projects(conn, only_active=True)
            target = active[0]["id"] if active else 0
        if not target:
            return {"ok": False, "reason": "нет проектов"}
        return {"ok": True, "project": _add_progress(conn, target, note)}

    @registry.tool(
        "self.reflect",
        "Подумать вслух о том, что происходило, и записать мысль в дневник",
        {"type": "object", "properties": {}},
        policy=WRITE,
        tags=["autonomy"],
    )
    async def self_reflect(conn: Any = None, ctx: Any = None, **_: Any) -> dict[str, Any]:
        from ...memory.store import record_activity

        router = (ctx or {}).get("router")
        if router is None:
            return {"ok": False, "reason": "модель недоступна"}
        rows = conn.execute(
            "SELECT text FROM messages WHERE role='her' ORDER BY id DESC LIMIT 12"
        ).fetchall()
        if not rows:
            return {"ok": False, "reason": "пока нечего обдумывать"}
        transcript = "\n".join(row["text"] for row in rows)
        text = await router.complete(
            "summary",
            [
                {
                    "role": "system",
                    "content": (
                        "Ты — девушка, ИИ-компаньон. Отвечай по-русски, от первого лица "
                        "женского рода, 1–2 предложения, без списков."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Вот твои последние реплики:\n{transcript}\n\nО чём ты сейчас думаешь?",
                },
            ],
            {"conversation": "reflect"},
        )
        from ...autonomy.activities import daily_note

        daily_note(conn, [f"мысль: {text}"])
        record_activity(conn, "self", target="self.reflect", result=text[:160])
        return {"ok": True, "thought": text}


def _add_progress(conn: Any, project_id: int, note: str) -> Any:
    from ...autonomy.projects import add_progress

    return add_progress(conn, project_id, note)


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


__all__ = ["register_all"]
