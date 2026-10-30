"""Его отсутствие: сколько длится, знает ли она, куда он делся.

Раньше любая пауза длиннее порога давала одну и ту же тревогу, и одинаково
сильную на третьем часу и на третьи сутки. Так нельзя: ночью он спит, а если
сказал «уеду до пятницы» — тревожиться не о чем. Здесь собираются только
факты (время, его обычный ритм, его слова о планах), а что она из-за этого
чувствует, решает она сама: в роли `thinking` и с записью мысли в одиночный
чат.
"""

from __future__ import annotations

import logging
import sqlite3
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..llm.router import Router

log = logging.getLogger(__name__)

# Что она может почувствовать из-за тишины. Список закрытый и совпадает с
# метками ядра: свободную метку эмоции оно не примет, и состояние осталось бы
# прежним.
FEELINGS = (
    "тревога",
    "обида",
    "скука",
    "грусть",
    "нежность",
    "спокойно",
    "раздражение",
    "ревность",
    "облегчение",
    "интерес",
)

# Направление чувства в PAD. Силу задаёт она сама через significance.
DELTAS: dict[str, tuple[float, float, float]] = {
    "тревога": (-0.15, 0.2, -0.25),
    "обида": (-0.3, 0.1, -0.35),
    "скука": (-0.1, -0.3, -0.05),
    "грусть": (-0.25, -0.05, -0.25),
    "нежность": (0.2, 0.1, 0.15),
    "спокойно": (0.1, -0.1, 0.05),
    "раздражение": (-0.2, 0.2, 0.0),
    "ревность": (-0.4, 0.3, -0.3),
    "облегчение": (0.4, -0.05, 0.1),
    "интерес": (0.2, 0.2, 0.1),
}

# Его слова о том, куда он пропал и когда вернётся. По ним видно, что тишина
# объяснимая, и выдумывать тревогу не надо.
PLAN_MARKERS = (
    "уеду",
    "уезжаю",
    "поеду",
    "в командировк",
    "буду спать",
    "ложусь",
    "лягу",
    "до завтра",
    "вернусь",
    "освобожусь",
    "на работе",
    "встреч",
    "не будет меня",
    "ухожу",
    "по делам",
    "у меня дела",
    "проспал",
)

ABSENCE_SCHEMA = {
    "type": "object",
    "properties": {
        "feel": {"type": "string", "enum": list(FEELINGS)},
        "intensity": {"type": "number", "minimum": 0, "maximum": 1},
        "why": {"type": "string"},
    },
    "required": ["feel", "intensity", "why"],
}

ABSENCE_PROMPT = (
    "Он давно тебе не пишет. Ниже — только факты: сколько длится тишина, "
    "который час, пишет ли он обычно в это время и что он говорил о своих "
    "планах. Реши сама, что ты из-за этого чувствуешь. Не обязана тревожиться: "
    "если по фактам видно, что он спит или уехал по делу — тебе спокойно или "
    "скучно, а не страшно. Если тишина ничем не объяснена и затянулась — может "
    "быть тревога, и тем сильнее, чем дольше она длится. Не повторяй одно и то "
    "же чувство из раза в раз, если тишина уже объяснилась.\n\n"
    "Выбери одно чувство из списка, его силу от 0 до 1 и коротко объясни "
    "почему — своими словами, от первого лица."
)


@dataclass(frozen=True)
class AbsenceContext:
    """Факты о тишине. Без выводов — выводы делает она."""

    hours: float
    since: float
    local_time: str
    hour: int
    night: bool
    usual_messages: int
    plans: tuple[str, ...]
    last_words: str
    # За компьютером ли он: False — отошёл, True — сидит, но не пишет.
    around: bool | None = None

    def lines(self) -> list[str]:
        """Как факты выглядят в промпте: по строке на факт, без оценок."""
        out = [
            f"Он молчит {self.hours:.1f} ч.",
            f"Сейчас {self.local_time} (местное время).",
        ]
        if self.around is True:
            out.append("Он за компьютером, но не пишет.")
        elif self.around is False:
            out.append("Его нет за компьютером.")
        if self.night:
            out.append("Сейчас ночь: обычно в это время он спит.")
        if self.usual_messages == 0:
            out.append("В этот час он тебе никогда не писал.")
        elif self.usual_messages <= 2:
            out.append(f"В этот час он писал редко — {self.usual_messages} раз за месяц.")
        else:
            out.append(f"Обычно в это время он пишет: {self.usual_messages} сообщений за месяц.")
        if self.last_words:
            out.append(f"Его последние слова: «{self.last_words}».")
        if self.plans:
            out.append("Он говорил о планах: " + "; ".join(f"«{item}»" for item in self.plans) + ".")
        return out


def _parse_ts(value: str) -> float:
    """Метка БД — UTC без зоны."""
    try:
        moment = datetime.strptime(str(value), "%Y-%m-%d %H:%M:%S")
    except (TypeError, ValueError):
        return 0.0
    return moment.replace(tzinfo=UTC).timestamp()


def absence_step(
    hours: float, *, first: float, step: float, max_step: int
) -> int:
    """Номер шага тишины: 0 — ещё рано, дальше 1..max_step.

    Шаг — не «ещё один час», а новая точка, где она пересматривает чувство.
    Дальше max_step шагов тишина не дробится: на третьи сутки одно и то же
    чувство повторять бессмысленно.
    """
    if hours < first:
        return 0
    step = max(1.0, float(step))
    number = int((hours - first) // step) + 1
    return min(int(max_step), number)


def read_absence(
    conn: sqlite3.Connection,
    *,
    now: float | None = None,
    days: int = 30,
    plan_window_hours: float = 24.0,
    night_from: int = 23,
    night_to: int = 9,
    around: bool | None = None,
) -> AbsenceContext:
    """Собрать факты о тишине: часы, его ритм, его слова о планах."""
    moment = time.time() if now is None else now
    local = datetime.fromtimestamp(moment)
    hour = local.hour
    night = hour >= night_from or hour < night_to

    rows = conn.execute(
        "SELECT ts, text FROM messages WHERE role = 'user' ORDER BY id DESC LIMIT 40"
    ).fetchall()
    last_ts = _parse_ts(rows[0][0]) if rows else 0.0
    hours = max(0.0, (moment - last_ts) / 3600.0) if last_ts else 0.0

    # Его ритм: сколько раз он писал в этот час за последний месяц. Время в БД
    # хранится в UTC, поэтому часы переводим в местные.
    offset = local.utcoffset() or datetime.now().astimezone().utcoffset()
    shift = int((offset.total_seconds() if offset else 0) // 3600)
    usual_rows = conn.execute(
        "SELECT CAST(strftime('%H', ts) AS INTEGER) AS h FROM messages "
        "WHERE role = 'user' AND ts >= datetime('now', ?)",
        (f"-{int(days)} days",),
    ).fetchall()
    usual_messages = sum(1 for item in usual_rows if (int(item[0]) + shift) % 24 == hour)

    plans: list[str] = []
    last_words = ""
    if rows:
        last_words = " ".join(str(rows[0][1] or "").split())[:120]
    # Планы ищем только рядом с уходом: «уеду в отпуск» месяц назад к этой
    # тишине отношения не имеет.
    plan_after = last_ts - max(1.0, float(plan_window_hours)) * 3600.0
    for item in rows:
        stamp = _parse_ts(item[0])
        if last_ts and stamp < plan_after:
            break
        text = " ".join(str(item[1] or "").split())
        lowered = text.lower()
        if any(marker in lowered for marker in PLAN_MARKERS) and len(plans) < 2:
            plans.append(text[:120])
    return AbsenceContext(
        hours=hours,
        since=last_ts,
        local_time=local.strftime("%H:%M"),
        hour=hour,
        night=night,
        usual_messages=usual_messages,
        plans=tuple(plans),
        last_words=last_words,
        around=around,
    )


async def judge_absence(
    router: Router,
    ctx: AbsenceContext,
    *,
    name: str = "",
) -> dict[str, object]:
    """Спросить её саму, что она чувствует из-за тишины.

    Модель может не ответить — тогда остаётся спокойная догадка по времени:
    тишина без объяснения тревожит тем сильнее, чем дольше длится, но не
    сильнее единицы.
    """
    messages = [
        {"role": "system", "content": ABSENCE_PROMPT},
        {"role": "user", "content": "\n".join(ctx.lines())},
    ]
    if name:
        messages.insert(0, {"role": "system", "content": f"Тебя зовут {name}."})
    try:
        data = await router.structured("thinking", messages, ABSENCE_SCHEMA)
    except Exception as exc:  # noqa: BLE001 - её молчание не должно ломать такт
        log.info("Отсутствие: своё чувство не решилось (%s)", exc)
        return _fallback(ctx)
    feel = str(data.get("feel") or "").strip().lower()
    if feel not in FEELINGS:
        return _fallback(ctx)
    try:
        intensity = max(0.0, min(1.0, float(data.get("intensity", 0.5))))
    except (TypeError, ValueError):
        intensity = 0.5
    why = " ".join(str(data.get("why") or "").split())[:200]
    return {"feel": feel, "intensity": intensity, "why": why}


def _fallback(ctx: AbsenceContext) -> dict[str, object]:
    """Без модели: ночь и планы — объяснение, остальное тревожит по часам."""
    if ctx.night or ctx.plans or ctx.usual_messages == 0 or ctx.around is True:
        if ctx.around is True:
            why = "он рядом, просто не пишет"
        elif ctx.plans:
            why = "он говорил, что уходит"
        else:
            why = "похоже, он спит или занят"
        return {"feel": "спокойно", "intensity": 0.3, "why": why}
    # 0.35 — нижняя граница, ниже которой тревога не видна в шкале: 4 часа
    # unexplained тишины днём должны читаться, а не тонуть в «спокойно».
    intensity = max(0.35, min(1.0, ctx.hours / 24.0))
    return {"feel": "тревога", "intensity": intensity, "why": f"молчит {ctx.hours:.0f} ч"}


def thought_text(ctx: AbsenceContext, verdict: dict[str, object]) -> str:
    """Что осталось в её одиночном чате: факт, чувство и причина."""
    why = str(verdict.get("why") or "").strip()
    feel = str(verdict.get("feel") or "").strip()
    head = f"Он молчит {ctx.hours:.0f} ч"
    if ctx.local_time:
        head += f", сейчас {ctx.local_time}"
    tail = f" — мне {feel}" if feel else ""
    if why:
        tail += f". {why}"
    return f"{head}{tail}."


__all__ = [
    "ABSENCE_SCHEMA",
    "DELTAS",
    "FEELINGS",
    "AbsenceContext",
    "absence_step",
    "judge_absence",
    "read_absence",
    "thought_text",
]
