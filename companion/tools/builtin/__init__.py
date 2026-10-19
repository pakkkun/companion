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


__all__ = ["register_all", "GAMES"]
