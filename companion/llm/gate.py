"""Общий вход к моделям: сколько запросов одновременно и кто ждёт дольше.

Бесплатные шлюзы душат при параллельных запросах, а человек ждёт один. Раньше
каждый вызов шёл к провайдеру сам по себе: мысль, оценка эмоции, слежение и
автономия могли лезть одновременно, и шлюз отвечал 429 или зависал.

Теперь все запросы проходят через один «вход»:
* одновременно идёт не больше `max_concurrency` запросов;
* очередь обслуживается по приоритету: человек, слежение, проба, фон;
* часть мест зарезервирована под человека — фон не занимает их, пока
  человек ждёт (иначе реплика стояла бы в очереди за фоновой работой).
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

log = logging.getLogger(__name__)

# Группа, к которой роль не отнесена: считаем её фоновой.
DEFAULT_GROUP = "background"


@dataclass(order=False)
class _Waiter:
    """Запрос, который ждёт место."""

    priority: int
    seq: int
    role: str
    reserved: bool
    future: asyncio.Future[None] | None = field(default=None, repr=False)


class LLMGate:
    """Очередь к провайдеру с приоритетами."""

    def __init__(
        self,
        *,
        max_concurrency: int = 3,
        reserved_slots: int = 1,
        priorities: Mapping[str, int] | None = None,
        groups: Mapping[str, str] | None = None,
        reserved_groups: tuple[str, ...] | list[str] | None = None,
    ) -> None:
        self.max_concurrency = max(1, int(max_concurrency))
        # Резерв не может съесть все места: иначе фон встанет совсем.
        self.reserved_slots = max(0, min(int(reserved_slots), self.max_concurrency - 1))
        self._priorities = {str(k): int(v) for k, v in (priorities or {}).items()}
        self._groups = {str(k): str(v) for k, v in (groups or {}).items()}
        self._reserved_groups = {str(name) for name in (reserved_groups or ())}
        self._active = 0
        self._waiters: list[_Waiter] = []
        self._seq = 0
        # Сколько раз пришлось ждать: видно, что вход стал узким местом.
        self.waited = 0

    # --- Кто мы ----------------------------------------------------------------

    def group_for(self, role: str) -> str:
        return self._groups.get(role, DEFAULT_GROUP)

    def priority_for(self, role: str) -> int:
        group = self.group_for(role)
        if group in self._priorities:
            return self._priorities[group]
        # Роль без группы: приоритет берём из её собственного имени, если
        # такое есть в списке приоритетов, иначе — самый низкий.
        return self._priorities.get(role, min(self._priorities.values(), default=0))

    def _is_reserved(self, role: str) -> bool:
        return self.group_for(role) in self._reserved_groups

    # --- Место ----------------------------------------------------------------

    def _can_enter(self, waiter: _Waiter) -> bool:
        if self._active >= self.max_concurrency:
            return False
        if waiter.reserved:
            return True
        # Фон не занимает зарезервированные места: иначе человек, пришедший
        # чуть позже, снова окажется в очереди за фоновой работой.
        return self._active < self.max_concurrency - self.reserved_slots

    async def acquire(self, role: str) -> None:
        """Занять место. Возвращает управление, когда место получено."""
        waiter = _Waiter(
            priority=self.priority_for(role),
            seq=self._seq,
            role=role,
            reserved=self._is_reserved(role),
        )
        self._seq += 1
        if self._can_enter(waiter):
            self._active += 1
            return
        waiter.future = asyncio.get_running_loop().create_future()
        self._waiters.append(waiter)
        self.waited += 1
        log.info(
            "Роль %s ждёт место у провайдера (занято %d/%d, в очереди %d)",
            role,
            self._active,
            self.max_concurrency,
            len(self._waiters),
        )
        try:
            await waiter.future
        except asyncio.CancelledError:
            if waiter in self._waiters:
                self._waiters.remove(waiter)
            raise

    def release(self) -> None:
        """Отпустить место и позвать следующего."""
        if self._active > 0:
            self._active -= 1
        self._wake_next()

    def _wake_next(self) -> None:
        while self._waiters and self._active < self.max_concurrency:
            self._waiters.sort(key=lambda item: (-item.priority, item.seq))
            for index, waiter in enumerate(self._waiters):
                if not self._can_enter(waiter):
                    continue
                self._waiters.pop(index)
                self._active += 1
                if waiter.future is not None:
                    waiter.future.set_result(None)
                return
            # Никто из очереди не может войти: ждём, пока освободится место.
            return

    @asynccontextmanager
    async def slot(self, role: str) -> AsyncIterator[None]:
        """Место у провайдера на время одной попытки."""
        await self.acquire(role)
        try:
            yield
        finally:
            self.release()

    # --- Что видно снаружи ------------------------------------------------------

    def stats(self) -> dict[str, int]:
        return {
            "active": self._active,
            "max": self.max_concurrency,
            "reserved": self.reserved_slots,
            "waiting": len(self._waiters),
            "waited_total": self.waited,
        }


__all__ = ["DEFAULT_GROUP", "LLMGate"]
