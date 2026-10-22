"""Её собственная жизнь как источник чувств.

Пока эмоции приходили только из его реплик, у неё не было своей погоды:
злость, стыд и обида были в списке меток, но наступить им было нечем — а
значит, и проверить их невозможно. Здесь — события её собственной жизни и то,
что она из них чувствует.

События живут в коде, а не в промпте: чувство наступает по факту (проект
стоит, он молчит, инструмент не сработал), а не потому, что модель решила
его изобразить.
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass

from .core import EmotionCore, EmotionState


@dataclass(frozen=True)
class LifeEvent:
    """Событие её жизни и то, что оно в ней вызывает."""

    kind: str
    label: str
    deltas: tuple[float, float, float]
    significance: float
    reason: str


# Её жизнь. Порядок: сначала то, что случается с ним, потом — с её делами.
LIFE_EVENTS: dict[str, LifeEvent] = {
    "молчание": LifeEvent(
        "молчание",
        "тревога",
        (-0.15, 0.2, -0.25),
        0.5,
        "он давно не пишет",
    ),
    "вернулся": LifeEvent(
        "вернулся",
        "облегчение",
        (0.4, -0.05, 0.1),
        0.6,
        "он вернулся",
    ),
    "короткий_ответ": LifeEvent(
        "короткий_ответ",
        "раздражение",
        (-0.2, 0.2, 0.0),
        0.45,
        "ответил одним словом",
    ),
    "не_ответил": LifeEvent(
        "не_ответил",
        "обида",
        (-0.4, 0.1, -0.45),
        0.55,
        "не ответил на моё сообщение",
    ),
    "прогресс": LifeEvent(
        "прогресс",
        "интерес",
        (0.35, 0.25, 0.25),
        0.55,
        "двинула свой проект",
    ),
    "ошибка": LifeEvent(
        "ошибка",
        "раздражение",
        (-0.2, 0.25, -0.15),
        0.45,
        "инструмент не сработал",
    ),
    "пусто": LifeEvent(
        "пусто",
        "скука",
        (-0.1, -0.35, -0.05),
        0.45,
        "нечем заняться",
    ),
    "стыд": LifeEvent(
        "стыд",
        "стыд",
        (-0.45, 0.2, -0.45),
        0.6,
        "опозорилась своим же текстом",
    ),
    "его_потеря": LifeEvent(
        "его_потеря",
        "грусть",
        (-0.4, -0.1, -0.3),
        0.45,
        "у него плохая новость, и я переживаю её вместе с ним",
    ),
}

# Его потеря — по словам, а не по настроению модели. Слова узкие: «умер» в
# игре говорят иначе («убит», «сдох»), а «скончался» — это про людей.
LOSS_WORDS = (
    "умер",
    "умерла",
    "умерло",
    "умерли",
    "скончал",
    "скончалась",
    "скончалось",
    "похоронили",
    "не стало",
    "траур",
)


def life_event(kind: str) -> LifeEvent | None:
    """Событие по имени. Неизвестное имя — просто ничего не происходит."""
    return LIFE_EVENTS.get(str(kind or "").strip())


def is_silence_reason(reason: str) -> bool:
    """Повод «он давно не пишет».

    Такой повод отменяет любая его реплика: она сама доказывает, что он не
    молчит, даже если пауза была короткой и новое событие слишком слабое,
    чтобы сдвинуть состояние.
    """
    text = " ".join(str(reason or "").lower().split())
    if not text:
        return False
    return LIFE_EVENTS["молчание"].reason in text


def apply_life_event(
    core: EmotionCore,
    conn: sqlite3.Connection,
    state: EmotionState,
    kind: str,
    *,
    detail: str = "",
    scale: float = 1.0,
    now: float | None = None,
) -> EmotionState:
    """Событие её жизни сдвигает состояние так же, как его реплика.

    Повод записывается в состояние: он виден в промпте и в панели, и по нему
    видно, что у неё сегодня было — а не только что он сказал.
    """
    event = life_event(kind)
    if event is None:
        return state
    moment = time.time() if now is None else now
    # Повод — короткая заметка, а не пересказ дела: в промпте он занимает
    # строку, и длинный повод выглядит как отчёт.
    note = " ".join(str(detail or "").split())
    room = max(0, 60 - len(event.reason) - 2)
    if len(note) > room:
        note = note[:room].rstrip() + "…"
    reason = f"{event.reason}: {note}" if note else event.reason
    return core.apply_event(
        state,
        event.deltas,
        event.label,
        min(1.0, event.significance * max(0.0, scale)),
        reason,
        moment,
    )


def save_state(core: EmotionCore, conn: sqlite3.Connection, state: EmotionState, context: str) -> None:
    """Сохранить состояние и записать его в историю — как это делает диалог."""
    core.save(conn, state)
    core.log(conn, state, context=context)


def mentions_loss(text: str) -> bool:
    """Говорит ли он о потере.

    По его словам, а не по настроению модели: чужую потерю она переживает
    вместе с ним, и это должно происходить одинаково.
    """
    lowered = " ".join(str(text or "").lower().split())
    return any(word in lowered for word in LOSS_WORDS)


# --- короткие ответы ---------------------------------------------------------

# Ответы, от которых её раздражает: по характеру («Бесит: когда отвечают
# "ага", "угу", "ладно"»).
FILLER_REPLIES = ("ага", "угу", "ладно", "ок", "ага.", "угу.", "ладно.", "ок.", "хм", "угум")


def short_reply_streak(conn: sqlite3.Connection, channel: str, chat_id: str, limit: int = 5) -> int:
    """Сколько коротких ответов подряд он дал в конце разговора.

    Один «ага» — это ещё не раздражение: человек занят. Три подряд — уже
    привычка, и она начинает её задевать.
    """
    rows = conn.execute(
        "SELECT text FROM messages WHERE channel = ? AND chat_id = ? AND role = 'user' "
        "ORDER BY id DESC LIMIT ?",
        (channel, chat_id, max(1, int(limit))),
    ).fetchall()
    streak = 0
    for row in rows:
        text = " ".join(str(row["text"] or "").split()).lower().strip(" .!…")
        if text in FILLER_REPLIES:
            streak += 1
            continue
        break
    return streak


__all__ = [
    "FILLER_REPLIES",
    "LIFE_EVENTS",
    "LOSS_WORDS",
    "LifeEvent",
    "apply_life_event",
    "is_silence_reason",
    "life_event",
    "mentions_loss",
    "save_state",
    "short_reply_streak",
]
