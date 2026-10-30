"""Остановка хода и порядок ходов в беседе.

Человек должен уметь прервать её на полуслове: слово остановки гасит текущий
ход в любом канале, а следующий ход в той же беседе ждёт конца предыдущего —
иначе модель отвечает на второе сообщение, забыв первое.
"""

from __future__ import annotations

import asyncio
import sqlite3
from dataclasses import replace

import pytest

from companion.config import load_config
from companion.core.bus import DialogueStream
from companion.db.db import connect, init_db
from companion.dialogue import STOP_REPLY, Dialogue

REPO_ROOT = load_config().root


@pytest.fixture()
def db(tmp_path):
    conn = connect(tmp_path / "d.db")
    init_db(conn)
    yield conn
    conn.close()


@pytest.fixture()
def cfg():
    base = load_config(REPO_ROOT)
    # Мысль — тоже вызов модели: в тестах про остановку она только мешает.
    return replace(base, solo=replace(base.solo, think_before_reply=False))


class _DeadRouter:
    """Модели нет: тест проверяет порядок ходов, а не ответы."""

    def last_call(self, role: str):
        return None

    def chain(self, *args, **kwargs):
        return []

    def in_slow_lane(self, threshold_ms: int) -> bool:
        return False

    def role_timeout_seconds(self, role: str) -> float:
        return 5.0

    def supports_vision(self, role: str, *, personal: bool = True) -> bool:
        return True

    async def structured(self, role: str, *args, **kwargs):
        raise RuntimeError("Модель недоступна")

    async def stream(self, role: str, messages, params=None, **kwargs):
        raise RuntimeError("Модель недоступна")
        yield  # pragma: no cover - нужен, чтобы функция осталась генератором


def _events(stream: DialogueStream) -> list:
    """Собрать события потока: очередь читают до конца."""
    out = []
    while not stream.queue.empty():
        out.append(stream.queue.get_nowait())
    return out


# --- остановка хода ------------------------------------------------------------


@pytest.mark.asyncio()
async def test_stop_interrupts_running_turn(db: sqlite3.Connection, cfg):
    """Слово остановки гасит ход, который ещё идёт."""
    dialogue = Dialogue(cfg, db, _DeadRouter())
    started = asyncio.Event()

    async def slow_turn(*args, **kwargs):
        started.set()
        await asyncio.sleep(30)
        return args[3]

    dialogue._turn = slow_turn
    stream = DialogueStream()
    task = asyncio.create_task(dialogue.handle("web", "local", "расскажи", stream))
    await asyncio.wait_for(started.wait(), timeout=5)

    # Стоп приходит в ту же беседу, пока ход ещё идёт.
    await dialogue.handle("web", "local", "стоп")

    await asyncio.wait_for(task, timeout=5)
    errors = [event for event in _events(stream) if event.type == "error"]
    assert errors, "прерванный ход должен сказать, что остановилась"
    assert errors[-1].data["reason"] == STOP_REPLY


@pytest.mark.asyncio()
async def test_stop_without_running_turn_is_harmless(db: sqlite3.Connection, cfg):
    """Останавливать нечего — это не ошибка, а тишина."""
    dialogue = Dialogue(cfg, db, _DeadRouter())
    stream = DialogueStream()
    await dialogue.handle("web", "local", "стоп", stream)
    events = _events(stream)
    assert [event.type for event in events] == ["done"]
    assert stream.final_text


@pytest.mark.asyncio()
async def test_stop_ends_the_turn_of_another_channel(db: sqlite3.Connection, cfg):
    """Ход в вебе и ход в Discord — разные беседы: стоп в вебе не гасит Discord."""
    dialogue = Dialogue(cfg, db, _DeadRouter())
    started = asyncio.Event()

    async def slow_turn(*args, **kwargs):
        started.set()
        await asyncio.sleep(30)
        return args[3]

    dialogue._turn = slow_turn
    task = asyncio.create_task(
        dialogue.handle("discord", "discord:42", "расскажи", DialogueStream())
    )
    await asyncio.wait_for(started.wait(), timeout=5)

    assert dialogue.stop("web", "local") is False
    assert dialogue.stop("discord", "discord:42") is True
    await asyncio.wait_for(task, timeout=5)


# --- порядок ходов в беседе ----------------------------------------------------


@pytest.mark.asyncio()
async def test_two_turns_in_one_chat_do_not_overlap(db: sqlite3.Connection, cfg):
    """Второе сообщение ждёт первого: иначе модель отвечает не на то."""
    dialogue = Dialogue(cfg, db, _DeadRouter())
    inside = 0
    max_inside = 0

    async def counted_turn(*args, **kwargs):
        nonlocal inside, max_inside
        inside += 1
        max_inside = max(max_inside, inside)
        await asyncio.sleep(0.05)
        inside -= 1
        return args[3]

    dialogue._turn = counted_turn
    await asyncio.gather(
        dialogue.handle("web", "local", "первое", DialogueStream()),
        dialogue.handle("web", "local", "второе", DialogueStream()),
    )
    assert max_inside == 1


@pytest.mark.asyncio()
async def test_turns_in_different_chats_run_together(db: sqlite3.Connection, cfg):
    """Разные беседы не ждут друг друга: иначе весь сервис встаёт в очередь."""
    dialogue = Dialogue(cfg, db, _DeadRouter())
    inside = 0
    max_inside = 0

    async def counted_turn(*args, **kwargs):
        nonlocal inside, max_inside
        inside += 1
        max_inside = max(max_inside, inside)
        await asyncio.sleep(0.05)
        inside -= 1
        return args[3]

    dialogue._turn = counted_turn
    await asyncio.gather(
        dialogue.handle("web", "local", "первое", DialogueStream()),
        dialogue.handle("web", "other", "второе", DialogueStream()),
    )
    assert max_inside == 2
