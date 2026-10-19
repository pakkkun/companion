"""Партия с человеком, а не имитация.

Модель не должна угадывать правила и вести очередь: она плохо считает ходы,
а «давай сыграем» не значит «сыграй сама с собой и расскажи». Поэтому правила
и очередь живут здесь, а модель только комментирует то, что уже произошло.

Состояние лежит в kv по ключу `games:tic_tac_toe:<канал>:<чат>`, поэтому партия
не теряется между запросами и не попадает в один канал из другого.
"""

from __future__ import annotations

import logging
import random
import sqlite3
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger(__name__)

CELLS = 9
LINES = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6))
SHE = "O"  # она — нолики, он — крестики. Так она и играет с ним.
HE = "X"
NAMES = {"O": "я", "X": "ты", ".": "пусто"}

# Клетки словами. Порядок важен: длинные формулировки проверяем первыми,
# иначе «верхний левый» превратится в «верхний».
_CELL_WORDS: tuple[tuple[str, int], ...] = (
    ("верхний левый", 1),
    ("левый верхний", 1),
    ("верхний правый", 3),
    ("правый верхний", 3),
    ("нижний левый", 7),
    ("левый нижний", 7),
    ("нижний правый", 9),
    ("правый нижний", 9),
    ("левый край", 4),
    ("правый край", 6),
    ("верхний край", 2),
    ("нижний край", 8),
    ("середина", 5),
    ("середину", 5),
    ("центр", 5),
    ("верхний", 2),
    ("нижний", 8),
    ("левый", 4),
    ("правый", 6),
)
_STOP_VERBS = (
    "ставлю",
    "ставь",
    "ход",
    "беру",
    "берь",
    "занимаю",
    "займу",
    "играю",
    "играй",
    "плюс",
    "икс",
)
# Намёки, что реплика про партию, хотя клетка так и не названа.
_POSITION_HINTS = (
    "игр",
    "вниз",
    "снизу",
    "вверх",
    "сверху",
    "слева",
    "справа",
    "угол",
    "середин",
    "по центру",
)
# Что он хочет: перезапустить партию или закончить её сдачей.
_RESTART_HINTS = ("заново", "новая партия", "начинаем", "начинай", "ещё партию", "еще партию")
_SURRENDER_HINTS = ("сдаюсь", "сдался", "проиграл", "твоя победа", "твой выигрыш")


def _key(chat_id: str) -> str:
    return f"games:tic_tac_toe:{chat_id}"


@dataclass
class GameState:
    board: list[str] = field(default_factory=lambda: ["."] * CELLS)
    turn: str = HE
    winner: str = ""
    surrendered: bool = False
    history: list[str] = field(default_factory=list)

    @property
    def finished(self) -> bool:
        return bool(self.winner) or self.surrendered or "." not in self.board

    def to_dict(self) -> dict[str, Any]:
        return {
            "board": self.board,
            "turn": self.turn,
            "winner": self.winner,
            "surrendered": self.surrendered,
            "history": self.history[-12:],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GameState:
        board = [str(c) for c in data.get("board", [])]
        if len(board) != CELLS:
            return cls()
        return cls(
            board=board,
            turn=str(data.get("turn") or HE),
            winner=str(data.get("winner") or ""),
            surrendered=bool(data.get("surrendered")),
            history=[str(h) for h in data.get("history", [])],
        )


def load(conn: sqlite3.Connection, chat_id: str) -> GameState | None:
    from ..db.db import get_kv

    raw = get_kv(conn, _key(chat_id))
    if not raw:
        return None
    import json

    try:
        return GameState.from_dict(json.loads(raw))
    except (json.JSONDecodeError, TypeError):
        return None


def save(conn: sqlite3.Connection, chat_id: str, state: GameState) -> None:
    import json

    from ..db.db import set_kv

    set_kv(conn, _key(chat_id), json.dumps(state.to_dict(), ensure_ascii=False))


def active(conn: sqlite3.Connection, chat_id: str) -> bool:
    """Есть ли партия, которую ещё не доиграли."""
    state = load(conn, chat_id)
    return bool(state and not state.finished)


def render(board: list[str], with_numbers: bool = False) -> str:
    """Поле словами: модель читает такое надёжнее, чем девять символов подряд."""
    rows = []
    for start in (0, 3, 6):
        cells = [NAMES.get(board[i], board[i]) for i in range(start, start + 3)]
        rows.append(" | ".join(cells))
    text = " / ".join(rows)
    if with_numbers:
        text += "  (нумерация: 1 2 3 / 4 5 6 / 7 8 9)"
    return text


def winner_of(board: list[str]) -> str:
    for a, b, c in LINES:
        if board[a] != "." and board[a] == board[b] == board[c]:
            return board[a]
    return ""


def looks_like_move(text: str) -> bool:
    """Похоже ли сообщение на попытку сделать ход — пусть неудачную.

    Нужно, чтобы напомнить про партию только тогда, когда он действительно
    играет, а не когда рассказывает про свой день.
    """
    lowered = (text or "").strip().lower()
    if not lowered:
        return False
    if any(verb in lowered for verb in _STOP_VERBS):
        return True
    if len(lowered.split()) <= 4 and any(hint in lowered for hint in _POSITION_HINTS):
        return True
    if any(phrase in lowered for phrase, _ in _CELL_WORDS):
        return True
    return lowered.strip(" .,!?:;-").isdigit()


def parse_command(text: str) -> str:
    """Что он хочет с партией: 'restart' | 'surrender' | ''."""
    lowered = (text or "").strip().lower()
    if not lowered:
        return ""
    if any(hint in lowered for hint in _RESTART_HINTS):
        return "restart"
    if any(hint in lowered for hint in _SURRENDER_HINTS):
        return "surrender"
    return ""


def parse_move(text: str) -> int | None:
    """На какой клетке он поставил крестик. Только однозначные формулировки.

    Ошибиться опаснее, чем промолчать: «у меня 3 кота» — это не ход. Поэтому
    число берётся либо рядом со словом-ходом, либо из совсем короткой реплики,
    а клетка, названная словами, — уже ход.
    """
    lowered = (text or "").strip().lower().replace("–", "-")
    if not lowered:
        return None

    head = lowered[:60]
    explicit = any(verb in head for verb in _STOP_VERBS)
    # Словами клетку называют либо рядом со словом-ходом, либо короткой фразой:
    # «он левый» про кота — это всё-таки не ход.
    if explicit or len(lowered.split()) <= 4:
        for phrase, cell in _CELL_WORDS:
            if phrase in lowered:
                return cell

    for verb in _STOP_VERBS:
        head = head.replace(verb, " ")
    if not explicit:
        # без слова-хода принимаем только голое число или «клетка N»
        bare = lowered.strip(" .,!?:;-")
        if not (bare.isdigit() or bare.startswith("клетка ")):
            return None
    for word in head.split():
        cleaned = word.strip(".,!?;:«»\"'()")
        if cleaned.isdigit():
            cell = int(cleaned)
            return cell if 1 <= cell <= CELLS else None
    return None


def _her_move(state: GameState) -> int:
    """Её ход: выигрыш, иначе помеха, иначе вилка, иначе середина, угол, случайно."""
    empty = [i for i, c in enumerate(state.board) if c == "."]
    if not empty:
        return -1

    def would_win(mark: str) -> int:
        for i in empty:
            board = list(state.board)
            board[i] = mark
            if winner_of(board) == mark:
                return i
        return -1

    win = would_win(SHE)
    if win >= 0:
        return win
    block = would_win(HE)
    if block >= 0:
        return block
    # вилка: ход, который даёт две линии, и выиграть можно только закрывая обе
    for i in empty:
        board = list(state.board)
        board[i] = SHE
        threats = {
            [x for x in (a, b, c) if board[x] == "."][0]
            for a, b, c in LINES
            if [board[x] for x in (a, b, c)].count(SHE) == 2
            and [board[x] for x in (a, b, c)].count(".") == 1
        }
        if len(threats) >= 2:
            return i
    if state.board[4] == ".":
        return 4
    for i in (0, 2, 6, 8):
        if state.board[i] == ".":
            return i
    return random.choice(empty)


def start(conn: sqlite3.Connection, chat_id: str) -> GameState:
    """Начать партию заново."""
    state = GameState()
    save(conn, chat_id, state)
    return state


def surrender(conn: sqlite3.Connection, chat_id: str) -> dict[str, Any]:
    """Он сдался: партия считается доигранной, а не висит вечно."""
    state = load(conn, chat_id)
    if state is None or state.finished:
        return {"ok": False, "reason": "партия и так закончена"}
    state.surrendered = True
    state.history.append("ты: сдался")
    save(conn, chat_id, state)
    return {
        "ok": True,
        "outcome": "выиграла я (он сдался)",
        "board": render(state.board),
        "moves": len(state.history),
        "finished": True,
    }


def apply_move(conn: sqlite3.Connection, chat_id: str, cell: int) -> dict[str, Any]:
    """Его ход и её ответ. Возвращает, что произошло, словами."""
    state = load(conn, chat_id)
    if state is None or state.finished:
        state = start(conn, chat_id)

    index = cell - 1
    if not 1 <= cell <= CELLS:
        return {"ok": False, "reason": f"клетки {cell} на поле нет", "board": render(state.board)}
    if state.board[index] != ".":
        return {"ok": False, "reason": f"клетка {cell} уже занята", "board": render(state.board)}

    state.board[index] = HE
    state.history.append(f"ты: {cell}")
    state.winner = winner_of(state.board)

    if not state.winner and "." in state.board:
        her = _her_move(state)
        if her >= 0:
            state.board[her] = SHE
            state.history.append(f"я: {her + 1}")
            state.winner = winner_of(state.board)

    finished = bool(state.winner) or "." not in state.board
    save(conn, chat_id, state)

    if state.winner == HE:
        outcome = "ты выиграл"
    elif state.winner == SHE:
        outcome = "выиграла я"
    elif finished:
        outcome = "ничья"
    else:
        outcome = "твой ход"
    return {
        "ok": True,
        "game": "tic_tac_toe",
        "board": render(state.board),
        "your_cell": cell,
        "outcome": outcome,
        "finished": finished,
        "moves": len(state.history),
    }


__all__ = [
    "GameState",
    "active",
    "apply_move",
    "load",
    "looks_like_move",
    "parse_command",
    "parse_move",
    "render",
    "save",
    "start",
    "surrender",
]