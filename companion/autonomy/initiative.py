"""Инициатива: она пишет первая.

Самое рискованное место проекта: легко превратить «живую девушку» в спам-бота.
Поэтому условия жёсткие: молчать в разговоре нельзя, ночь — нельзя, а повод
обязан быть настоящим (что-то реально сделала, он вернулся за компьютер,
прошло много времени тишины).

Ограничений по времени больше нет: ни паузы между репликами, ни «не больше
двух за день». Сколько она может написать первой — решает бюджет часа
(autonomy.hourly_call_budget) и настоящий повод. Фильтры по частоте были
лишь заменой живого повода: повод всё равно остаётся главным условием.

Текст тоже не выдумывается: модель получает факты и должна сказать о них.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from datetime import UTC, datetime
from datetime import time as dt_time
from typing import Any

from ..memory.store import record_activity, save_message
from ..tools.builtin import activity_result_limit
from .sleep import Phase, SleepController

log = logging.getLogger(__name__)

META_KEY = "initiated"


class Initiator:
    """Решает, стоит ли сейчас написать первой, и пишет."""

    def __init__(self, config, conn: sqlite3.Connection, router) -> None:  # noqa: ANN001
        self.config = config
        self.conn = conn
        self.router = router
        self.last_message: dict[str, Any] = {}

    # --- правила -------------------------------------------------------------

    def _initiative_state(self) -> dict[str, Any]:
        from ..db.db import get_kv

        try:
            return json.loads(get_kv(self.conn, "autonomy:initiative", "{}") or "{}")
        except json.JSONDecodeError:
            return {}

    def _save_state(self, data: dict[str, Any]) -> None:
        from ..db.db import set_kv

        set_kv(self.conn, "autonomy:initiative", json.dumps(data, ensure_ascii=False))

    def may_write(
        self,
        phase: str,
        now: float | None = None,
        *,
        force: bool = False,
        reason: str | None = None,
    ) -> tuple[bool, str]:
        """Условия, при которых первая реплика уместна. Порядок — от дешёвых к дорогим.

        Ограничений по частоте здесь нет: сколько она успеет написать первой —
        решает бюджет часа в петле автономии, а не счётчики здесь. Главное
        условие остаётся настоящим: повод обязан быть.

        force — это его личная просьба написать сейчас. Ночь и разговор при
        этом отменяются: человек позвал — значит, ждать нечего.

        reason — готовый повод (например, она увидела, что он отошёл от
        компьютера). Тогда проверка «есть ли настоящий повод» не нужна, но все
        остальные ограничения остаются в силе.
        """
        from .sleep import SleepController

        now = now or time.time()
        if not self.config.autonomy.write_first:
            return False, "выключено в конфиге"
        if phase == Phase.AWAKE.value:
            return False, "идёт разговор"
        if not force and SleepController.in_quiet_hours(tuple(self.config.autonomy.quiet_hours)):
            return False, "тихие часы"

        if reason is None:
            reason = self._reason_to_write(now)
            if not reason:
                if not force:
                    return False, "нет настоящего повода"
                # Его личная просьба — тоже настоящий повод.
                reason = "он попросил написать"
        return True, reason

    def _reason_to_write(self, now: float) -> str:
        """Повод должен быть настоящим. Пустая строка — молчим."""
        last_user_ts = float(self._last_user_ts())
        if not last_user_ts:
            # Молчание никогда не измеряли: выдумывать «он молчал 99 часов» нельзя.
            return ""
        silent_hours = (now - last_user_ts) / 3600.0
        if silent_hours >= float(self.config.sleep.idle_hours_before_sleep):
            return f"он молчит уже {int(silent_hours)} ч"

        activity = self._last_activity()
        if activity and self._activity_is_worth_mentioning(activity):
            from .activities import ACTIVITY_WORDS

            verb = ACTIVITY_WORDS.get(str(activity.get("target") or ""), str(activity.get("target")))
            return f"она только что {verb}"

        if silent_hours >= float(self.config.autonomy.write_first_absence_hours):
            if self._recent_user_return():
                return "он вернулся за компьютер"
        return ""

    def _last_user_ts(self) -> float:
        from ..db.db import get_kv

        try:
            return float(json.loads(get_kv(self.conn, "autonomy:lifecycle", "{}") or "{}").get(
                "last_user_ts", 0.0
            ))
        except (json.JSONDecodeError, TypeError, ValueError):
            return 0.0

    def _recent_user_return(self) -> bool:
        from ..machine import sensors

        snapshot = sensors.snapshot(self.config.tool_policy.get("machine_observation") or {})
        idle = float(snapshot.get("idle_seconds") or 0.0)
        # Он только что вернулся: компьютер не простаивал, а сообщений давно не было
        return 0 < idle < 120

    def _last_activity(self) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT ts, target, result FROM activities WHERE kind='self' AND result NOT LIKE 'не вышло%' "
            "ORDER BY id DESC LIMIT 1"
        ).fetchone()
        return dict(row) if row else None

    def _activity_is_worth_mentioning(self, activity: dict[str, Any]) -> bool:
        """Скучную рутину она пересказывать не станет. И вчерашнее — тоже."""
        target = str(activity.get("target") or "")
        if target not in {
            "games.play",
            "projects.progress",
            "web.find_books",
            "web.read_news",
            "web.read_twitter",
            "browser.open",
            "browser.read",
            "self.reflect",
        }:
            return False
        try:
            when = datetime.strptime(str(activity.get("ts") or ""), "%Y-%m-%d %H:%M:%S")
        except ValueError:
            return False
        now_utc = datetime.now(UTC).replace(tzinfo=None)
        return (now_utc - when).total_seconds() <= 8 * 3600

    # --- текст ---------------------------------------------------------------

    async def compose(self, reason: str) -> str:
        """Попросить модель сказать о причине. Без модели — молчит, а не выдумывает."""
        activity = self._last_activity() or {}
        facts = [
            row["text"]
            for row in self.conn.execute(
                "SELECT text FROM facts WHERE pinned = 1 ORDER BY importance DESC LIMIT 3"
            ).fetchall()
        ]
        prompt = (
            f"Причина, по которой ты пишешь первой: {reason}.\n"
            f"Чем ты занималась последней: {activity.get('target', 'ничем')} — "
            f"{str(activity.get('result', ''))[:activity_result_limit()]}\n"
            f"Сейчас {datetime.now():%H:%M}.\n"
            f"Что ты точно знаешь о нём: {'; '.join(facts) or 'почти ничего'}\n\n"
            "Напиши ему ОДНУ короткую реплику от первого лица женского рода, 1–2 предложения, "
            "как в чате. Ты пишешь ЕМУ, поэтому обращайся к нему на «ты» и не говори о нём "
            "в третьем лице: он читает твоё сообщение, а не разбор поведения. "
            "Без приветствия «привет», без вопроса в конце и без обещаний. "
            "Не выдумывай события: опирайся только на перечисленное."
        )
        try:
            from ..core.persona import load_persona
            from ..core.prompt_builder import build_system_prompt

            # Личность — та же, что и в диалоге: иначе инициативная реплика
            # звучит чужим голосом. Файлы промптов читаются каждый раз, поэтому
            # правка характера действует сразу.
            system = (
                build_system_prompt(load_persona(self.config))
                + "\n\nСейчас ты пишешь первой, без его вопроса. Одна короткая "
                "реплика от первого лица женского рода, 1–2 предложения, по-русски."
            )
            text = await self.router.complete(
                "dialog",
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                {"conversation": "initiative"},
            )
        except Exception as exc:  # noqa: BLE001 - нет модели = нет инициативы
            log.info("Инициативная реплика не удалась (%s): %s", type(exc).__name__, exc)
            return ""
        return (text or "").strip()[:400]

    async def write(
        self, channel: str = "web", chat_id: str = "local", *, force: bool = False
    ) -> dict[str, Any]:
        """Основной вход: можно ли, о чём, и запись в чат. Возвращает, что вышло."""
        phase = self._current_phase()
        allowed, reason = self.may_write(phase, force=force)
        if not allowed:
            return {"wrote": False, "reason": reason}

        text = await self.compose(reason)
        if not text:
            return {"wrote": False, "reason": "нечего сказать"}
        return self._save(text, reason, channel, chat_id)

    async def speak(
        self, reason: str, text: str, channel: str = "web", chat_id: str = "local"
    ) -> dict[str, Any]:
        """Написать по конкретному поводу: например, увидела, что он отошёл.

        Текст уже есть — его составили не из пустоты, а из того, что она
        увидела. Ограничения те же: не в разговоре и не в тихие часы.
        """
        phase = self._current_phase()
        allowed, why = self.may_write(phase, reason=reason)
        if not allowed:
            return {"wrote": False, "reason": why}
        clean = (text or "").strip()[:400]
        if not clean:
            return {"wrote": False, "reason": "нечего сказать"}
        return self._save(clean, reason, channel, chat_id)

    def _save(
        self, text: str, reason: str, channel: str = "web", chat_id: str = "local"
    ) -> dict[str, Any]:
        """Записать реплику и обновить счётчики инициативы."""
        message_id = save_message(
            self.conn,
            channel=channel,
            chat_id=chat_id,
            role="her",
            text=text,
            meta={META_KEY: True, "reason": reason},
        )
        state = self._initiative_state()
        today = datetime.now().date().isoformat()
        state["count"] = int(state.get("count", 0)) + 1 if state.get("date") == today else 1
        state["date"] = today
        state["last_ts"] = time.time()
        self._save_state(state)
        record_activity(
            self.conn, "self", target="initiative", result=text[:activity_result_limit()], note=reason
        )
        self.last_message = {"id": message_id, "ts": state["last_ts"], "text": text, "reason": reason}
        SleepController(self.config, self.conn).spend_curiosity()
        log.info("Она написала первой: %s (%s)", text[:80], reason)
        return {"wrote": True, **self.last_message}

    def _current_phase(self) -> str:
        from ..db.db import get_kv

        try:
            return str(json.loads(get_kv(self.conn, "autonomy:lifecycle", "{}") or "{}").get("phase", ""))
        except json.JSONDecodeError:
            return ""

    def count_today(self) -> int:
        """Сколько раз она уже написала первой сегодня."""
        state = self._initiative_state()
        if state.get("date") != datetime.now().date().isoformat():
            return 0
        return int(state.get("count", 0))

    def next_possible(self) -> str:
        """Когда она сможет написать первой снова — по-человечески.

        Ограничений по частоте нет, поэтому мешает только ночь: в тихие часы
        она не пишет, а в остальное время может хоть каждый час.
        """
        quiet = tuple(self.config.autonomy.quiet_hours)
        if not SleepController.in_quiet_hours(quiet):
            return "сейчас"
        start = dt_time.fromisoformat(str(quiet[0]))
        end = dt_time.fromisoformat(str(quiet[1]))
        now = datetime.now().time()
        if start <= end:
            # Окно не переходит через полночь: конец сегодня.
            return end.strftime("%H:%M")
        if now >= start:
            # Окно началось вчера и кончится завтра.
            return f"завтра {end.strftime('%H:%M')}"
        return end.strftime("%H:%M")

    def recent(self, limit: int = 10) -> list[dict[str, Any]]:
        """Её собственные реплики, написанные первой.

        Отбор прямо в SQL: если искать их среди последних N её реплик, то
        инициатива пропадёт из панели, как только пройдёт обычный разговор.
        """
        rows = self.conn.execute(
            "SELECT id, ts, text, meta FROM messages "
            "WHERE role='her' AND meta LIKE '%initiated%' ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            try:
                meta = json.loads(row["meta"] or "{}")
            except json.JSONDecodeError:
                meta = {}
            if meta.get(META_KEY):
                out.append({"id": row["id"], "ts": row["ts"], "text": row["text"], "reason": meta.get("reason", "")})
        return out


__all__ = ["Initiator", "META_KEY"]
