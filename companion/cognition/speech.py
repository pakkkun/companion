"""План речи и проверка: не потерялась ли мысль при формулировании.

Внутреннее состояние и текст ответа — разные вещи. Здесь состояние
превращается в короткий план высказывания (намерение, фокус, сомнение,
тон), а готовая реплика проверяется на типичные потери: отсутствие
оговорки при неуверенности и слишком сильное сжатие сложного входа.

Проверка диагностическая, не цензурная и не исправляющая: она пишет
наблюдение в журнал, чтобы по нему можно было обучать носитель речи.
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from .concepts import _tokens

FIDELITY_KIND = "speech_fidelity"
_SOURCE_UNCERTAINTY = {
    "model": 0.35,
    "learned": 0.3,
    "fast": 0.15,
    "heuristic": 0.5,
}
_HEDGES = (
    "может",
    "может быть",
    "кажется",
    "похоже",
    "возможно",
    "не уверен",
    "не знаю",
    "не совсем понимаю",
    "пока не понимаю",
)
_GENERIC = (
    "понятно",
    "мне жаль",
    "я тебя слушаю",
    "я рядом",
    "хорошо",
    "ок",
)
_WORD = re.compile(r"[a-zа-яё0-9]+", re.IGNORECASE)
_ACTIVITY_WORDS = (
    "читаю",
    "читала",
    "смотрю",
    "смотрела",
    "листаю",
    "листала",
    "рисую",
    "рисовала",
    "играю",
    "играла",
    "пишу",
    "писала",
    "работаю",
    "работала",
    "слушаю",
    "слушала",
    "изучаю",
    "изучала",
    "гуляю",
    "гуляла",
    "нашла",
    "сделала",
    "закончила",
)
_ACTIVITY_RE = re.compile(r"\b(" + "|".join(_ACTIVITY_WORDS) + r")\b", re.IGNORECASE)


_ACTIVITY_ROOTS = (
    (("чит",), ("чит", "чтен")),
    (("смотр", "лист"), ("смотр", "лист", "видео")),
    (("рис",), ("рис",)),
    (("игр",), ("игр",)),
    (("пис",), ("пис", "запис")),
    (("работ",), ("работ", "проект")),
    (("слуш",), ("слуш", "музык")),
    (("изуч",), ("изуч", "разбор", "чтен")),
    (("гул",), ("гул", "прогул")),
    (("наш",), ("наш", "поиск")),
)


def _activity_roots(verb: str) -> tuple[str, ...]:
    """Какие следы в журнале подтверждают конкретное занятие."""
    word = verb.casefold()
    return next(
        (roots for prefixes, roots in _ACTIVITY_ROOTS if word.startswith(prefixes)),
        ("сдел", "законч", "заверш"),
    )


@dataclass(frozen=True)
class SpeechPlan:
    """Что важно сохранить при переходе от состояния к речи."""

    intent: str
    focus: str
    evidence: tuple[str, ...] = field(default_factory=tuple)
    uncertainty: float = 0.0
    tone: str = "спокойно"
    questions: tuple[str, ...] = field(default_factory=tuple)
    # Фактические занятия из журнала, а не предположения модели.
    activities: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SpeechPlan:
        return cls(
            intent=str(raw.get("intent") or "answer"),
            focus=str(raw.get("focus") or ""),
            evidence=tuple(str(item) for item in raw.get("evidence") or ()),
            uncertainty=float(raw.get("uncertainty") or 0.0),
            tone=str(raw.get("tone") or "спокойно"),
            questions=tuple(str(item) for item in raw.get("questions") or ()),
            activities=tuple(str(item) for item in raw.get("activities") or ()),
        )

    def render(self) -> str:
        """План для модели, а не готовый текст ответа."""
        parts = [
            f"План речи (не текст ответа): намерение — {self.intent}; "
            f"фокус — {self.focus or 'общий разговор'}.",
            f"Тон: {self.tone}.",
        ]
        if self.uncertainty >= 0.4:
            parts.append(
                "Есть неопределённость: не выдавай догадку за факт, "
                "при необходимости назови её сомнением."
            )
        if self.questions:
            parts.append(
                "Вопросы, которые тебя занимают (не обязательно задавать их сейчас): "
                + "; ".join(self.questions[:2])
            )
        parts.append(
            "Сложную мысль можно выразить по частям; не выдумывай то, "
            "чего в твоём опыте нет."
        )
        return " ".join(parts)


@dataclass(frozen=True)
class FidelityReport:
    """Диагностика соответствия плана и реплики."""

    score: float
    topic_overlap: float
    evidence_overlap: float = 0.0
    hedge_missing: bool = False
    compression: bool = False
    empty: bool = False
    warnings: tuple[str, ...] = field(default_factory=tuple)
    unsupported_activity: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_plan(
    *,
    user_text: str,
    appraisal: Any,
    cognitive_state: Any,
    action: str,
    activity: str = "",
) -> SpeechPlan:
    """Собрать план из её состояния, не порождая новых фактов."""
    focus = str(getattr(appraisal, "reason", "") or getattr(appraisal, "label", ""))
    uncertainty = _SOURCE_UNCERTAINTY.get(
        str(getattr(appraisal, "source", "")), 0.4
    )
    if float(getattr(appraisal, "significance", 0.0) or 0.0) < 0.2:
        uncertainty *= 0.7
    relationship = cognitive_state.relationship
    affect = cognitive_state.affect
    tone = "спокойно"
    if relationship.resentment >= 0.5 or affect.stress >= 0.65:
        tone = "сдержанно"
    elif relationship.trust >= 0.65 and affect.energy >= 0.45:
        tone = "тепло"
    if affect.energy < 0.3:
        tone = "коротко и бережно"
    questions = tuple(cognitive_state.working_memory.unresolved[:2])
    evidence = (" ".join(str(user_text or "").split())[:240],) if user_text else ()
    return SpeechPlan(
        intent=action or "answer",
        focus=focus,
        evidence=evidence,
        uncertainty=max(0.0, min(1.0, uncertainty)),
        tone=tone,
        questions=questions,
        activities=(activity[:240],) if activity.strip() else (),
    )


def unsupported_activities(plan: SpeechPlan, text: str) -> tuple[str, ...]:
    """Явные занятия в реплике, которых нет в фактическом журнале плана."""
    evidence = " ".join(plan.activities).casefold()
    return tuple(
        sorted(
            {
                match.group(1).casefold()
                for match in _ACTIVITY_RE.finditer(text)
                if not any(root in evidence for root in _activity_roots(match.group(1)))
            }
        )
    )


def evaluate(plan: SpeechPlan, reply: str) -> FidelityReport:
    """Оценить, не превратилась ли содержательная мысль в пустой шаблон."""
    text = " ".join(str(reply or "").split()).strip()
    if not text:
        return FidelityReport(
            score=0.0,
            topic_overlap=0.0,
            empty=True,
            warnings=("пустая реплика",),
        )
    lowered = text.casefold()
    warnings: list[str] = []
    hedge_missing = plan.uncertainty >= 0.4 and not any(
        hedge in lowered for hedge in _HEDGES
    )
    if hedge_missing:
        warnings.append("нет оговорки при неуверенности")
    reply_words = set(_tokens(text))
    plan_words = set(_tokens(plan.focus))
    meaningful = {word for word in plan_words if len(word) >= 4}
    focus_overlap = (
        len(meaningful & reply_words) / len(meaningful) if meaningful else 0.0
    )
    evidence_words = set(_tokens(" ".join(plan.evidence)))
    evidence_meaningful = {word for word in evidence_words if len(word) >= 4}
    evidence_overlap = (
        len(evidence_meaningful & reply_words) / len(evidence_meaningful)
        if evidence_meaningful
        else 0.0
    )
    # Внутренний фокус не обязан повторяться дословно: на «он заглянул»
    # естественный ответ — «привет», то есть связь с исходной репликой тоже
    # является сохранением темы, а не потерей мысли.
    overlap = (
        max(focus_overlap, evidence_overlap)
        if meaningful or evidence_meaningful
        else 1.0
    )
    if (meaningful or evidence_meaningful) and overlap < 0.2:
        warnings.append("фокус и исходная реплика почти не отражены в ответе")
    compression = (
        len(plan.evidence) > 0
        and len(plan.evidence[0]) >= 180
        and len(text) < 70
        and any(mark in lowered for mark in _GENERIC)
    )
    if compression:
        warnings.append("сложный вход сжат до общего шаблона")
    unsupported = unsupported_activities(plan, text)
    if unsupported:
        warnings.append("неподтверждённые занятия: " + ", ".join(unsupported))
    score = max(0.0, min(1.0, overlap))
    if hedge_missing:
        score *= 0.75
    if compression:
        score *= 0.7
    if unsupported:
        score *= 0.5
    return FidelityReport(
        score=round(score, 3),
        topic_overlap=round(overlap, 3),
        evidence_overlap=round(evidence_overlap, 3),
        hedge_missing=hedge_missing,
        compression=compression,
        warnings=tuple(warnings),
        unsupported_activity=bool(unsupported),
    )


def log_fidelity(
    conn: sqlite3.Connection,
    *,
    plan: SpeechPlan,
    reply: str,
    channel: str = "",
    chat_id: str = "",
) -> FidelityReport:
    """Записать диагностику в сырой журнал, не меняя саму реплику."""
    report = evaluate(plan, reply)
    payload = {
        "channel": channel,
        "chat_id": chat_id,
        "plan": plan.to_dict(),
        "reply": " ".join(str(reply or "").split())[:600],
        "report": report.to_dict(),
        "ts": time.time(),
    }
    conn.execute(
        "INSERT INTO machine_observations(ts, kind, payload) "
        "VALUES (datetime('now'), ?, ?)",
        (FIDELITY_KIND, json.dumps(payload, ensure_ascii=False)),
    )
    return report


def recent_reports(
    conn: sqlite3.Connection, *, limit: int = 50
) -> list[dict[str, Any]]:
    """Последние наблюдения за качеством выражения."""
    rows = conn.execute(
        "SELECT payload FROM machine_observations WHERE kind = ? "
        "ORDER BY id DESC LIMIT ?",
        (FIDELITY_KIND, max(1, int(limit))),
    ).fetchall()
    result: list[dict[str, Any]] = []
    for row in rows:
        try:
            result.append(json.loads(row["payload"]))
        except (TypeError, json.JSONDecodeError):
            continue
    return result
