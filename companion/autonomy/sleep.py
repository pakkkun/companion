"""Жизненный цикл: бодрствует, бездельничает, дремлет, спит.

Она не должна быть «всегда онлайн». Молчание пользователя — повод успокоиться,
а не ошибка. Ночи в часах нет: если человек за компьютером, спать ей незачем,
поэтому сон приходит по тишине и по его отсутствию, а не по часам.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from dataclasses import asdict, dataclass
from datetime import datetime
from datetime import time as dt_time
from enum import StrEnum
from typing import Any

log = logging.getLogger(__name__)

STATE_KEY = "autonomy:lifecycle"


class Phase(StrEnum):
    AWAKE = "бодрствует"      # идёт разговор
    IDLE = "свободна"         # ждёт, но активна: играет, читает, думает
    DORMANT = "дремлет"       # почти не тратит, только реагирует
    ASLEEP = "спит"           # спит по часам или по своему решению


@dataclass
class LifecycleState:
    phase: str = Phase.IDLE.value
    since: float = 0.0
    last_user_ts: float = 0.0
    last_message: str = ""
    last_message_ts: float = 0.0
    curiosity_on: str = ""     # дата, когда уже пользовалась любопытством
    sleep_reason: str = ""
    wake_reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class SleepController:
    """Решает, когда она засыпает и когда просыпается.

    Настройки сна и автономии живут в разных разделах конфига, поэтому принимаем
    весь AppConfig: правила сна читаются из `sleep`, порог присутствия — из
    `autonomy`. Часов тишины как таковых нет: важно, рядом ли человек.
    """

    def __init__(self, config, conn: sqlite3.Connection) -> None:  # noqa: ANN001 - AppConfig
        self.config = config
        self.conn = conn
        raw = self._read()
        self.state = LifecycleState(**raw) if raw else LifecycleState()

    def _read(self) -> dict[str, Any]:
        from ..db.db import get_kv

        raw = get_kv(self.conn, STATE_KEY, "{}")
        try:
            data = json.loads(raw or "{}")
        except json.JSONDecodeError:
            return {}
        known = set(LifecycleState().__dataclass_fields__)
        return {k: v for k, v in data.items() if k in known}

    def save(self) -> None:
        from ..db.db import set_kv

        set_kv(self.conn, STATE_KEY, json.dumps(self.state.as_dict(), ensure_ascii=False))

    # --- события -------------------------------------------------------------

    def on_message(self, ts: float | None = None, text: str = "") -> str:
        """Любое сообщение пользователя будит её.

        Текст запоминаем коротким — в панели видно, чем закончился разговор,
        и это же служит проверкой: пустое поле означает, что клиент прислал
        пустую реплику.
        """
        ts = ts or datetime.now().timestamp()
        woke = ""
        if self.state.phase != Phase.AWAKE.value:
            woke = f"сообщение ({self.state.phase})"
        self.state.last_user_ts = ts
        self.state.last_message_ts = ts
        self.state.last_message = " ".join(text.split())[:120]
        self.state.phase = Phase.AWAKE.value
        self.state.since = ts
        self.state.sleep_reason = ""
        self.state.wake_reason = woke
        self.save()
        return woke

    def on_user_return(self, idle_seconds: float) -> str:
        """Он вернулся за компьютер — можно проснуться."""
        if not self.config.sleep.wake_on_user_return:
            return ""
        if idle_seconds < 300:
            return ""
        if self.state.phase == Phase.AWAKE.value:
            return ""
        self.state.phase = Phase.IDLE.value
        self.state.since = datetime.now().timestamp()
        self.state.wake_reason = "он вернулся за компьютер"
        self.save()
        return self.state.wake_reason

    def mark_idle(self, now: float | None = None) -> None:
        now = now or datetime.now().timestamp()
        if self.state.phase == Phase.AWAKE.value:
            self.state.phase = Phase.IDLE.value
            self.state.since = now
            self.save()

    # --- решения -------------------------------------------------------------

    def should_sleep(self, now: float | None = None, around: bool = True) -> tuple[bool, str]:
        """Условия сна: его рядом нет и он давно не отвечает.

        Ночи в часах больше нет: человек бывает за компьютером и в два часа,
        и ждать его есть кого. Сон приходит по отсутствию: он отошёл и молчит.
        """
        now = now or datetime.now().timestamp()
        if not self.state.last_user_ts:
            # Свежий запуск: она ещё ни разу не слышала его, «молчать полвека» не считается
            return False, ""
        if around:
            # Он за компьютером: спать ей незачем, сколько бы тишины ни было.
            return False, ""
        silent_hours = (now - self.state.last_user_ts) / 3600.0
        if silent_hours >= float(self.config.sleep.idle_hours_before_sleep):
            return True, f"тишина {int(silent_hours)} ч"
        return False, ""

    def may_be_curious(self) -> bool:
        """Раз в сутки она может проснуться сама — но не раньше заданного часа."""
        today = datetime.now().date().isoformat()
        if self.state.curiosity_on == today:
            return False
        try:
            gate = dt_time.fromisoformat(str(self.config.sleep.curiosity_after))
        except ValueError:
            gate = dt_time(9, 0)
        return datetime.now().time() >= gate

    def spend_curiosity(self) -> None:
        self.state.curiosity_on = datetime.now().date().isoformat()
        self.save()

    def tick(self, now: float | None = None, around: bool = True) -> dict[str, Any]:
        """Пересчёт фазы. Возвращает, что изменилось.

        Пока идёт разговор, фазу не трогаем: переход в «свободна» делает
        `mark_idle` по окончании реплики — иначе тик успевал бы решить,
        что она свободна, прямо посреди диалога.
        """
        now = now or datetime.now().timestamp()
        changed = ""

        if self.state.phase == Phase.AWAKE.value:
            self.save()
            return {
                "phase": self.state.phase,
                "changed": "",
                "sleep_reason": self.state.sleep_reason,
            }

        should, reason = self.should_sleep(now, around=around)
        if should and self.state.phase not in (Phase.ASLEEP.value,):
            self.state.phase = Phase.ASLEEP.value
            self.state.since = now
            self.state.sleep_reason = reason
            changed = f"ушла спать: {reason}"
        elif not should and self.state.phase == Phase.ASLEEP.value:
            self.state.phase = Phase.IDLE.value
            self.state.since = now
            changed = "проснулась"

        if changed:
            log.info("Жизненный цикл: %s", changed)
        self.save()
        return {
            "phase": self.state.phase,
            "changed": changed,
            "sleep_reason": self.state.sleep_reason,
        }


__all__ = ["Phase", "LifecycleState", "SleepController"]