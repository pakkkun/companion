"""Инициатива: она пишет первая.

Самое рискованное место проекта: легко превратить «живую девушку» в спам-бота.
Поэтому условия жёсткие: молчать в разговоре нельзя, в пустоту писать нельзя
(если его нет рядом), а повод обязан быть настоящим (что-то реально сделала,
он вернулся за компьютер, прошло много времени тишины).

Ночи в часах нет: человек бывает за компьютером и в два часа, и спать ей в это
время незачем. Спит она, когда его рядом нет, — тогда же отдыхает и думает.

Ограничений по времени почти нет: ни дневного лимита, ни «не больше двух
за день». Сколько она может написать первой — решает бюджет часа
(autonomy.hourly_call_budget) и настоящий повод. Единственная пауза — после
её собственной реплики: второе сообщение подряд читается как эхо, даже если
повод настоящий.

Текст тоже не выдумывается: модель получает факты и должна сказать о них.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from ..db.db import fetch_all_async
from ..memory.store import record_activity, save_message
from ..text import clamp
from ..tools.builtin import activity_result_limit
from .sleep import Phase, SleepController

if TYPE_CHECKING:
    from ..config import AppConfig
    from ..llm.router import Router

log = logging.getLogger(__name__)

META_KEY = "initiated"


def _tool_call_markup(text: str) -> bool:
    """Сырой вызов инструмента вместо живой реплики.

    Импорт внутри функции: dialogue тянет за собой autonomy.activities, и
    модульный импорт замкнул бы круг.
    """
    from ..dialogue import NATIVE_TOOL_MARKERS, Dialogue

    body = text or ""
    return bool(Dialogue.parse_tool_call(body) or NATIVE_TOOL_MARKERS.search(body))

# После этих чувств она первая не пишет: молчание — её ответ.
SILENT_AFTER_HURT = ("обида", "раздражение")
# А после этих ей хочется ему написать.
WARM_TO_WRITE = ("тепло", "радость", "облегчение")
# Как часто тёплое состояние даёт повод написать первой.
WARM_WRITE_KEY = "initiative:warm_write"
WARM_WRITE_COOLDOWN = 120.0


class Initiator:
    """Решает, стоит ли сейчас написать первой, и пишет."""

    def __init__(
        self, config: AppConfig, conn: sqlite3.Connection, router: Router
    ) -> None:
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
        around: bool = True,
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

        around — он сейчас за компьютером. Если его рядом нет, она не пишет:
        отправлять реплику в пустоту — не «жизнь», а шум в журнале.
        """
        now = now or time.time()
        if not self.config.autonomy.write_first:
            return False, "выключено в конфиге"
        if phase == Phase.AWAKE.value:
            return False, "идёт разговор"
        if not force and not around:
            return False, "он отошёл"
        if not force and self._said_just_now():
            return False, "она только что сказала"

        label, intensity = self._mood()
        if not force and label in SILENT_AFTER_HURT and intensity >= 0.5:
            # После обиды она не пишет первой: молчание — её ответ.
            return False, f"после {label} она не пишет первой"

        if reason is None:
            reason = self._reason_to_write(now)
            if not reason:
                if not force:
                    return False, "нет настоящего повода"
                # Его личная просьба — тоже настоящий повод.
                reason = "он попросил написать"
        return True, reason

    def _mood(self) -> tuple[str, float]:
        """Её состояние: метка и сила."""
        from ..emotions.core import EmotionCore

        state = EmotionCore(self.config.emotions).load(self.conn)
        return state.label, state.intensity

    def _reason_to_write(self, now: float) -> str:
        """Повод должен быть настоящим. Пустая строка — молчим."""
        # Тёплое состояние — повод сам по себе, но не каждый час: иначе после
        # одного хорошего разговора она писала бы первая без устали.
        label, intensity = self._mood()
        if label in WARM_TO_WRITE and intensity >= 0.4 and self._warm_write_allowed(now):
            return f"после разговора {label}"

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

        if (
            silent_hours >= float(self.config.autonomy.write_first_absence_hours)
            and self._recent_user_return()
        ):
            return "он вернулся за компьютер"
        return ""

    def _warm_write_allowed(self, now: float) -> bool:
        """Тёплый повод — раз в два часа. Чаще это уже навязчивость."""
        from ..db.db import get_kv, set_kv

        last = get_kv(self.conn, WARM_WRITE_KEY, "")
        if last:
            try:
                if now - float(last) < WARM_WRITE_COOLDOWN * 60:
                    return False
            except ValueError:
                pass
        set_kv(self.conn, WARM_WRITE_KEY, str(now))
        return True

    def _last_user_ts(self) -> float:
        from ..db.db import get_kv

        try:
            return float(json.loads(get_kv(self.conn, "autonomy:lifecycle", "{}") or "{}").get(
                "last_user_ts", 0.0
            ))
        except (json.JSONDecodeError, TypeError, ValueError):
            return 0.0

    def _said_just_now(self) -> bool:
        """Её последняя реплика была только что: второе сообщение подряд — эхо.

        Было: ответ в 04:42:00 и инициатива в 04:42:48 с поводом «после
        разговора облегчение». Повод настоящий, но человек получал две реплики
        об одном и том же. Пауза меряется от её реплики в любом канале: если
        она только что ответила в Discord, писать первой в панель тоже рано.
        """
        minutes = float(self.config.autonomy.write_first_after_reply_minutes)
        if minutes <= 0:
            return False
        from ..core.clock import seconds_since
        from ..memory.store import not_fallback_sql, not_probe_sql

        row = self.conn.execute(
            "SELECT MAX(ts) AS ts FROM messages WHERE role = 'her' "
            f"AND {not_probe_sql()} AND {not_fallback_sql()}"
        ).fetchone()
        if row is None or not row["ts"]:
            return False
        age = seconds_since(row["ts"])
        if age is None:
            return False
        return age < minutes * 60.0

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
            "projects.progress",
            "web.find_books",
            "web.read_news",
            "web.read_twitter",
            "browser.open",
            "browser.read",
            "self.reflect",
        }:
            return False
        if self._already_mentioned(activity):
            # Одну и ту же новость два раза пересказывать нельзя.
            return False
        try:
            when = datetime.strptime(str(activity.get("ts") or ""), "%Y-%m-%d %H:%M:%S")
        except ValueError:
            return False
        now_utc = datetime.now(UTC).replace(tzinfo=None)
        return (now_utc - when).total_seconds() <= 8 * 3600

    def _already_mentioned(self, activity: dict[str, Any]) -> bool:
        """Говорила ли она уже об этом занятии.

        Смотрим её последние реплики по всем каналам: если там уже есть слова
        этого занятия («крестики-нолики», «читала новости»), второй раз
        пересказывать нечего.
        """
        from ..memory.store import recent_messages_anywhere
        from .activities import ACTIVITY_WORDS

        verb = ACTIVITY_WORDS.get(str(activity.get("target") or ""), "")
        marker = str(activity.get("result") or "").strip()
        needles: list[str] = []
        for source in (verb, marker):
            for word in source.replace(";", " ").split():
                word = word.strip().casefold()
                if len(word) >= 5 and word.isalpha():
                    needles.append(word)
                    break
        if not needles:
            return False
        for row in recent_messages_anywhere(self.conn, limit=14):
            text = str(row["text"] or "").casefold()
            if any(needle in text for needle in needles):
                return True
        return False

    # --- текст ---------------------------------------------------------------

    def _last_look(self) -> str:
        """Что она видела на экране глазами: чтобы реплика была про кадр, а не про ощущение."""
        row = self.conn.execute(
            "SELECT payload, ts FROM machine_observations WHERE kind = 'screen' "
            "ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if row is None:
            return ""
        text = str(row["payload"] or "").strip()
        if not text:
            return ""
        from ..core.clock import seconds_since

        age = float(seconds_since(str(row["ts"] or "")) or 0.0)
        if age < 90:
            stamp = "только что"
        elif age < 3600:
            stamp = f"{int(age // 60)} мин назад"
        else:
            stamp = f"{int(age // 3600)} ч назад"
        # Наблюдение уже обрезано по границе слова при записи. Второй срез
        # здесь резал бы имена: «Болотный лорд» превращался в «Болотный лор».
        return f"{stamp} — {text}"

    async def compose(self, reason: str) -> str:
        """Попросить модель сказать о причине. Без модели — молчит, а не выдумывает."""
        activity = self._last_activity() or {}
        facts = [
            row["text"]
            for row in await fetch_all_async(
                self.conn,
                "SELECT text FROM facts WHERE pinned = 1 ORDER BY importance DESC LIMIT 3",
            )
        ]
        prompt = (
            f"Причина, по которой ты пишешь первой: {reason}.\n"
            f"Чем ты занималась последней: {activity.get('target', 'ничем')} — "
            f"{clamp(str(activity.get('result', '')), activity_result_limit())}\n"
            f"Что ты видела на экране недавно: {self._last_look() or 'ничего'}\n"
            f"Сейчас {datetime.now():%H:%M}.\n"
            f"Что ты точно знаешь о нём: {'; '.join(facts) or 'почти ничего'}\n\n"
            "Напиши ему ОДНУ короткую реплику от первого лица женского рода, 1–2 предложения, "
            "как в чате. Ты пишешь ЕМУ, поэтому обращайся к нему на «ты» и не говори о нём "
            "в третьем лице: он читает твоё сообщение, а не разбор поведения. "
            "Без приветствия «привет», без вопроса в конце и без обещаний. "
            "Если сказать нечего — не пиши вовсе: молчание лучше пустого сообщения. "
            "Не выдумывай события: опирайся только на перечисленное. "
            "Пиши о том, что видела своими глазами, а не о том, что тебе кажется."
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
        # Обрезка по границе предложения: срез по символам рвал реплику
        # посреди слова («…я, конечно, не сп»), и это читалось как поломка.
        return clamp((text or "").strip(), int(self.config.limits.initiative_max_chars))

    async def write(
        self,
        channel: str = "web",
        chat_id: str = "local",
        *,
        force: bool = False,
        around: bool = True,
    ) -> dict[str, Any]:
        """Основной вход: можно ли, о чём, и запись в чат. Возвращает, что вышло."""
        phase = self._current_phase()
        allowed, reason = self.may_write(phase, force=force, around=around)
        if not allowed:
            return {"wrote": False, "reason": reason}

        text = await self.compose(reason)
        if not text:
            return {"wrote": False, "reason": "нечего сказать"}
        return self._save(text, reason, channel, chat_id)

    async def speak(
        self,
        reason: str,
        text: str,
        channel: str = "web",
        chat_id: str = "local",
        *,
        around: bool = True,
    ) -> dict[str, Any]:
        """Написать по конкретному поводу: например, увидела, что он отошёл.

        Текст уже есть — его составили не из пустоты, а из того, что она
        увидела. Ограничения те же: не в разговоре и не когда его нет рядом.
        """
        phase = self._current_phase()
        allowed, why = self.may_write(phase, reason=reason, around=around)
        if not allowed:
            return {"wrote": False, "reason": why}
        # Здесь тоже режем по границе, а не по символам: обрыв на полуслове
        # выглядит как ошибка, а не как «она не успела договорить».
        clean = clamp((text or "").strip(), int(self.config.limits.initiative_speak_max_chars))
        if not clean:
            return {"wrote": False, "reason": "нечего сказать"}
        return self._save(clean, reason, channel, chat_id)

    def _save(
        self, text: str, reason: str, channel: str = "web", chat_id: str = "local"
    ) -> dict[str, Any]:
        """Записать реплику и обновить счётчики инициативы."""
        # Модель иногда вместо реплики зовёт инструмент. В диалоге такой вызов
        # исполняется, а здесь исполнять его некому — и сырой JSON улетел бы
        # человеку как её слова. Лучше промолчать.
        if _tool_call_markup(text):
            log.info("Инициатива: вместо реплики пришёл вызов инструмента — не отправляю")
            return {"wrote": False, "reason": "вместо реплики вызов инструмента"}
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
            self.conn, "self", target="initiative", result=clamp(text, activity_result_limit()), note=reason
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

    def next_possible(self, around: bool = True) -> str:
        """Когда она сможет написать первой снова — по-человечески.

        Ограничений по частоте нет, поэтому мешает только одно: его нет рядом.
        """
        return "сейчас" if around else "когда он вернётся"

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
