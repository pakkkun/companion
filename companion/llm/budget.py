"""Бюджет хода: сколько весь ход может длиться.

У каждой роли есть свой часовой лимит, но он отвечает на другой вопрос:
«сколько вызовов вообще можно сделать за час». Человек же ждёт не лимит, а
конкретную реплику. Без общего дедлайна ход расползается: оценка эмоции,
размышление, ответ, разбор картинки и каждый круг инструментов укладываются
в свой таймаут по отдельности, а вместе ход длится в несколько раз дольше,
чем человек готов ждать.

Бюджет один на весь ход: ответ, размышление и инструменты внутри него делят
одно и то же время. Кто-то должен следить за этим честно — значит, дедлайн
проверяется перед каждой попыткой модели, а таймаут запроса подрезается до
оставшегося времени.

Бюджет хранится в переменной контекста: ход — это одна задача asyncio, и
вложенные вызовы (размышление, починка ответа) видят тот же дедлайн, что и
сам ответ.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from .client import LLMError


class TurnBudgetExceeded(LLMError):
    """Ход не уложился в отведённое время.

    Это не поломка: модель просто не успевает. Вызывающий код должен сказать
    об этом честно («не успела»), а не выдумывать ответ.
    """


@dataclass
class TurnBudget:
    """Общий дедлайн хода.

    deadline — время в секундах от старта отсчёта `time.monotonic`.
    """

    deadline: float
    label: str = ""
    attempts: int = 0

    @classmethod
    def seconds(cls, seconds: float, *, label: str = "") -> TurnBudget:
        """Бюджет на столько секунд отныне."""
        return cls(deadline=time.monotonic() + max(0.0, float(seconds)), label=label)

    @classmethod
    def unlimited(cls, *, label: str = "") -> TurnBudget:
        """Бюджет без предела: для фоновых дел, где дедлайн не нужен."""
        return cls(deadline=float("inf"), label=label)

    def remaining(self) -> float:
        """Сколько времени ещё осталось на ход."""
        return max(0.0, self.deadline - time.monotonic())

    def expired(self) -> bool:
        return self.remaining() <= 0.0

    def check(self) -> None:
        """Проверить, что время ещё есть. Иначе — отказ."""
        if self.expired():
            where = self.label or "ход"
            raise TurnBudgetExceeded(f"Не уложилась во время: {where}")

    def clamp(self, timeout: float) -> float:
        """Подрезать таймаут до того, что осталось от бюджета.

        Таймаут запроса длиннее остатка времени бессмыслен: он всё равно не
        успеет, а человек будет ждать впустую.
        """
        remaining = self.remaining()
        if remaining <= 0:
            return 0.0
        return max(0.0, min(float(timeout), remaining))

    def note_attempt(self) -> None:
        """Отметить попытку: сколько раз модель звали в этом ходе."""
        self.attempts += 1


# Бюджет текущего хода: его видят все вложенные вызовы модели.
_current: ContextVar[TurnBudget | None] = ContextVar("llm_turn_budget", default=None)


def current_budget() -> TurnBudget | None:
    """Бюджет хода, если он есть."""
    return _current.get()


@contextmanager
def use_budget(budget: TurnBudget) -> Iterator[TurnBudget]:
    """Объявить бюджет текущего хода."""
    token = _current.set(budget)
    try:
        yield budget
    finally:
        _current.reset(token)


__all__ = [
    "TurnBudget",
    "TurnBudgetExceeded",
    "current_budget",
    "use_budget",
]
