"""Партия с человеком: правила считает код, а не модель."""

from __future__ import annotations

import sqlite3

import pytest

from companion.config import load_config
from companion.db.db import connect, init_db
from companion.tools import games

REPO_ROOT = load_config().root


@pytest.fixture()
def db(tmp_path):
    conn = connect(tmp_path / "g.db")
    init_db(conn)
    yield conn
    conn.close()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("ставлю 5", 5),
        ("ход 3", 3),
        ("беру 9", 9),
        ("7", 7),
        ("играю центр", 5),
        ("ставлю в верхний левый", 1),
        ("верхний правый", 3),
        ("куда-нибудь вниз", None),
        ("у меня кот, он левый", None),
        ("у меня 3 кота и 5 лет", None),
        ("мне 5 лет", None),
        ("клетка 6", 6),
        ("ставлю 42", None),
        ("ок", None),
        ("", None),
    ],
)
def test_move_is_read_only_when_unambiguous(text: str, expected: int | None):
    """Ошибиться опаснее, чем промолчать: «у меня 3 кота» — не ход."""
    assert games.parse_move(text) == expected


def test_she_answers_every_move_and_keeps_the_queue(db: sqlite3.Connection):
    games.start(db, "local")
    first = games.apply_move(db, "local", 1)
    assert first["ok"] is True
    state = games.load(db, "local")
    assert state.board[0] == games.HE, "его клетка занята крестиком"
    assert state.board.count(games.SHE) == 1, "она ходит в ответ"
    assert state.turn == games.HE, "снова его ход"


def test_he_cannot_take_a_busy_cell(db: sqlite3.Connection):
    games.start(db, "local")
    games.apply_move(db, "local", 5)
    again = games.apply_move(db, "local", 5)
    assert again["ok"] is False
    assert "занята" in again["reason"]


def _state_with(db: sqlite3.Connection, marks: dict[int, str]) -> None:
    """Подставить позицию на доске: так проверяем её решения, а не случайность."""
    state = games.GameState()
    for index, mark in marks.items():
        state.board[index] = mark
    games.save(db, "local", state)


def test_she_blocks_his_line(db: sqlite3.Connection):
    """Крестики 1 и 2 — она обязана закрыть третью клетку, а не думать о красоте."""
    _state_with(db, {0: games.HE, 1: games.HE, 4: games.SHE})
    games.apply_move(db, "local", 6)
    assert games.load(db, "local").board[2] == games.SHE


def test_she_takes_the_win(db: sqlite3.Connection):
    """Нолики 1 и 2 — она забирает третью и выигрывает, а не блокирует."""
    _state_with(db, {0: games.SHE, 1: games.SHE, 3: games.HE})
    result = games.apply_move(db, "local", 5)
    assert result["outcome"] == "выиграла я"
    assert result["finished"] is True


async def test_she_cannot_move_for_him_in_a_chat(db: sqlite3.Connection):
    """Она не решает за него: «вниз» — не ход, а просьба назвать клетку."""
    from companion.config import load_config
    from companion.tools.builtin import register_all
    from companion.tools.gateway import ToolGateway
    from companion.tools.registry import Registry

    gateway = ToolGateway(register_all(Registry()), load_config(REPO_ROOT).tool_policy, db)
    games.start(db, "local")

    result = await gateway.execute(
        "games.play", {"game": "tic_tac_toe", "move": 7}, channel="web", ctx={"chat_id": "local"}
    )
    assert result.value.get("ok") is False, "ход за него не должен применяться"
    assert "не решаю" in result.value["reason"]
    assert games.load(db, "local").board[6] == ".", "клетка 7 должна остаться пустой"


def test_finished_game_is_not_active(db: sqlite3.Connection):
    """Доигранная партия не должна ловить его следующие ходы."""
    games.start(db, "local")
    for cell in (1, 4, 2):
        games.apply_move(db, "local", cell)
    games.apply_move(db, "local", 5)
    games.apply_move(db, "local", 6)
    state = games.load(db, "local")
    if state.finished:
        assert games.active(db, "local") is False


def test_board_is_rendered_in_words(db: sqlite3.Connection):
    """Модель читает «пусто | я | ты» надёжнее девяти точек подряд."""
    text = games.render(["."] * 9, with_numbers=True)
    assert "пусто" in text and "1 2 3" in text


async def test_dialogue_only_counts_a_move_while_a_game_is_on(db: sqlite3.Connection):
    """Вне партии число в реплике не должно превращаться в ход."""
    from companion.dialogue import Dialogue

    dialogue = Dialogue.__new__(Dialogue)
    dialogue.conn = db
    note, moved = await dialogue._maybe_play_move("local", "ставлю 5")
    assert note == "" and moved is False, "вне партии хода не бывает"

    games.start(db, "local")
    note, moved = await dialogue._maybe_play_move("local", "ставлю 5")
    assert moved is True, "ход применён — модель права не ходить второй раз"
    assert "клетка 5" in note and "Поле" in note
    assert "вторую не придумывай" in note, "иначе она объявляет ход, которого на поле нет"

    note, moved = await dialogue._maybe_play_move("local", "а ты устала?")
    assert note == "" and moved is False

    # напоминание — только про игровую реплику, а не на каждое сообщение
    assert "Партия идёт" in await dialogue._game_status_note("local", "вниз")
    assert await dialogue._game_status_note("local", "у меня сегодня 5 дел") == ""


async def test_hanging_game_can_be_restarted_and_given_up(db: sqlite3.Connection):
    """Недоигранная партия не должна висеть вечно и ловить чужие слова."""
    from companion.dialogue import Dialogue

    dialogue = Dialogue.__new__(Dialogue)
    dialogue.conn = db
    games.start(db, "local")
    games.apply_move(db, "local", 1)
    assert games.active(db, "local") is True

    note, _ = await dialogue._maybe_play_move("local", "давай заново")
    lowered = note.lower()
    assert "пустое" in lowered and "ход его" in lowered
    assert "не заявляй" in lowered, "она не должна обещать ход, которого ещё нет"
    state = games.load(db, "local")
    assert state.board == ["."] * 9, "новая партия начинается с чистого поля"

    games.apply_move(db, "local", 1)
    note, _ = await dialogue._maybe_play_move("local", "ладно, сдаюсь")
    assert "сдался" in note
    assert games.active(db, "local") is False, "после сдачи партия не должна висеть"


async def test_restart_does_not_create_a_game_out_of_thin_air(db: sqlite3.Connection):
    """«Заново» в обычном разговоре не должно вдруг включать партию."""
    from companion.dialogue import Dialogue

    dialogue = Dialogue.__new__(Dialogue)
    dialogue.conn = db
    note, _ = await dialogue._maybe_play_move("local", "давай заново")
    assert note == ""
    assert games.load(db, "local") is None


def test_move_is_announced_in_the_prompt():
    from companion.core.prompt_builder import ContextBundle

    bundle = ContextBundle(game="Его ход: клетка 5. Поле: я | ты | пусто / пусто | пусто | пусто")
    text = bundle.as_text()
    assert "Партия в крестики-нолики" in text
    assert "не перечисляй клетки" in text