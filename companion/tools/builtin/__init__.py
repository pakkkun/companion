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
    _register_empathy(registry)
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

    @registry.tool(
        "memory.retract",
        "Перекрыть прежний факт, который оказался ложным или устаревшим. "
        "Факт не удаляется, а перестаёт попадать в память — оригинал остаётся. "
        "fact_id берётся из memory.recall (поле id). Удалить нельзя, только перекрыть.",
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
        from ...memory.store import add_fact, record_activity

        row = conn.execute(
            "SELECT id, text, importance, pinned, superseded_by FROM facts WHERE id = ?",
            (int(fact_id),),
        ).fetchone()
        if row is None:
            return {"ok": False, "error": "нет такого факта"}
        if row["superseded_by"]:
            return {"ok": False, "error": "факт уже перекрыт"}
        if row["pinned"]:
            return {"ok": False, "error": "закреплённый факт перекрывать нельзя"}
        why = f": {reason}" if reason.strip() else ""
        correction = add_fact(
            conn,
            f"факт «{row['text']}» перекрыт как ложный{why}",
            subject="correction",
        )
        conn.execute("UPDATE facts SET superseded_by = ? WHERE id = ?", (correction, row["id"]))
        record_activity(
            conn, "notes", target="facts", result=f"перекрыла факт #{row['id']}", note="перекрыла сама"
        )
        return {
            "ok": True,
            "fact_id": row["id"],
            "correction_id": correction,
            "importance": float(row["importance"] or 0.6),
        }


# --- чтение людей ------------------------------------------------------------


def _register_empathy(registry: Registry) -> None:
    @registry.tool(
        "emotions.read",
        "Прочитать, что чувствуют люди в тексте: в отрывке книги, в новости, в чужом "
        "сообщении. Возвращает по каждому: кто, что чувствует, насколько сильно и по каким "
        "словам это видно. Работает и на вымышленных персонажах.",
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
                result=summary[:160],
                note=(source or "текст")[:60],
            )
        dominant = max(people, key=lambda person: person.intensity, default=None)
        return {
            "ok": True,
            "source": via,
            "people": [person.to_dict() for person in people],
            "dominant": dominant.to_dict() if dominant else None,
            "summary": summary,
        }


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
        "Сыграть партию: tic_tac_toe (с ним по очереди, поле передаётся по номерам клеток), "
        "coin_flip, dice. В чате его ход ставится по его словам, а не через этот инструмент.",
        {
            "type": "object",
            "properties": {
                "game": {"type": "string"},
                "move": {"type": "integer", "minimum": 1, "maximum": 9},
            },
            "required": ["game"],
        },
        policy=READ,
        tags=["autonomy"],
    )
    async def games_play(
        game: str, move: int | None = None, conn: Any = None, ctx: dict[str, Any] | None = None, **_: Any
    ) -> dict[str, Any]:
        from ...memory.store import record_activity, record_game
        from ..games import load, render, start

        choice = game if game in _GAMES else random.choice(list(_GAMES))
        chat_id = str((ctx or {}).get("chat_id") or "")

        if choice == "tic_tac_toe" and chat_id:
            state = load(conn, chat_id)
            if move is not None:
                # Его ход ставится только по его словам — разбирает код, а не она.
                # Иначе она начинает отвечать за него: «вниз» превращается в
                # «поставлю в левый нижний», и партия идёт не туда.
                return {
                    "ok": False,
                    "reason": "твой ход ставится только по твоим словам («ставлю 5», «клетка 5»), я не решаю за тебя",
                    "board": render(state.board, with_numbers=True) if state is not None else "",
                }
            # партия уже идёт — показываем поле, а не начинаем заново
            if state is not None and not state.finished:
                return {
                    "game": "tic_tac_toe",
                    "board": render(state.board, with_numbers=True),
                    "your_move": True,
                    "outcome": "твой ход",
                }
            start(conn, chat_id)
            return {
                "game": "tic_tac_toe",
                "board": render(["."] * 9, with_numbers=True),
                "your_move": True,
                "outcome": "партия началась, твой ход",
            }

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
        from ...autonomy.activities import ACTIVITY_WORDS, daily_note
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
        # Журнал её собственных дел: мысль должна быть о том, что правда было.
        # Без этого она сочиняет прошлое («вчера вечером ты был занят»).
        journal_rows = conn.execute(
            "SELECT target, result FROM activities WHERE kind='self' ORDER BY id DESC LIMIT 12"
        ).fetchall()
        journal = "\n".join(
            f"- {ACTIVITY_WORDS.get(row['target'], row['target'])}: {str(row['result'])[:120]}"
            for row in journal_rows
        ) or "пока ничего"
        text = await router.complete(
            "summary",
            [
                {
                    "role": "system",
                    "content": (
                        "Ты — девушка, ИИ-компаньон. Отвечай по-русски, от первого лица "
                        "женского рода, 1–2 предложения, без списков. Не выдумывай: пиши "
                        "только о том, что есть в списке дел и в его словах. Прошедшее "
                        "не придумывай — вчерашнего дня в списке нет."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Вот что ты на самом деле делала сегодня:\n{journal}\n\n"
                        f"Вот твои последние реплики:\n{transcript}\n\n"
                        "О чём ты сейчас думаешь?"
                    ),
                },
            ],
            {"conversation": "reflect"},
        )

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
