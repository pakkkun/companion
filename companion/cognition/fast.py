"""Быстрая оценка типовых событий без LLM.

Модуль сознательно консервативен: он узнаёт только явные события и отказывается
отвечать, если реплика неоднозначна. Лучше честно отдать сложный случай LLM,
чем быстро и неверно решить, что человека задели или утешили.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class FastEvent:
    """Структурно распознанное событие."""

    event: str
    label: str
    significance: float
    reason: str
    deltas: tuple[float, float, float]
    confidence: float


@dataclass(frozen=True)
class _Rule:
    name: str
    event: str
    label: str
    significance: float
    reason: str
    deltas: tuple[float, float, float]
    confidence: float
    patterns: tuple[re.Pattern[str], ...]


def _patterns(*items: str) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(item, re.IGNORECASE) for item in items)


_RULES: tuple[_Rule, ...] = (
    _Rule(
        "loss",
        "потеря",
        "грусть",
        0.8,
        "он рассказал о потере",
        (-0.6, -0.1, -0.45),
        0.96,
        _patterns(
            r"\b(?:умер|умерла|умерло|умерли|скончал[аио]?|скончалс[яи]?|похоронил[аио]?)\b",
            r"\b(?:не стало|потеряла|потерял)\b",
        ),
    ),
    _Rule(
        "abuse",
        "грубость",
        "злость",
        0.75,
        "он ответил грубо",
        (-0.55, 0.75, 0.35),
        0.95,
        _patterns(
            r"\b(?:заткнись|дурак|идиот|ненавижу тебя|бесишь|бесит меня|"
            r"заебал|заебала|тупой|трус)\b",
        ),
    ),
    _Rule(
        "neglect",
        "пренебрежение",
        "обида",
        0.58,
        "он не ответил или забыл",
        (-0.4, 0.05, -0.45),
        0.88,
        _patterns(
            r"\b(?:не ответил|не ответила|ты меня игнорируешь|игноришь меня|"
            r"забыл про меня|забыла про меня|я так долго ждал|я так долго ждала)\b",
        ),
    ),
    _Rule(
        "affection",
        "ласка",
        "нежность",
        0.58,
        "он сказал что-то тёплое",
        (0.65, -0.05, 0.05),
        0.91,
        _patterns(
            r"\b(?:люблю тебя|скучу по тебе|скучаю по тебе|ты мил|ты милая|"
            r"ты хорош|обнимаю|целую)\b",
        ),
    ),
    _Rule(
        "gratitude",
        "благодарность",
        "благодарность",
        0.42,
        "он поблагодарил меня",
        (0.55, 0.05, 0.05),
        0.93,
        _patterns(r"\b(?:спасибо|благодарю)\b"),
    ),
    _Rule(
        "praise",
        "похвала",
        "радость",
        0.5,
        "он похвалил меня",
        (0.65, 0.4, 0.35),
        0.86,
        _patterns(
            r"\b(?:ты классная|ты классный|ты молодец|ты умница|"
            r"ты сделала это отлично|горжусь тобой)\b",
        ),
    ),
    _Rule(
        "apology",
        "примирение",
        "облегчение",
        0.55,
        "он извинился",
        (0.45, -0.15, 0.2),
        0.91,
        _patterns(
            r"\b(?:извини|прости|не сердись|я был неправ|я была неправа|"
            r"не хотел тебя обидеть|не хотела тебя обидеть)\b",
        ),
    ),
    _Rule(
        "filler",
        "короткий ответ",
        "раздражение",
        0.4,
        "ответил одним словом",
        (-0.2, 0.15, -0.05),
        0.96,
        _patterns(r"^(?:ага|угу|ладно|ок|окей|хм|угум)[.!… ]*$"),
    ),
    _Rule(
        "greeting",
        "приветствие",
        "спокойно",
        0.18,
        "поздоровался",
        (0.1, 0.05, 0.05),
        0.94,
        _patterns(
            r"^(?:привет|здравствуй|здравствуйте|доброе утро|"
            r"добрый день|добрый вечер|хай|прив)[.!… ]*$",
        ),
    ),
    _Rule(
        "request",
        "просьба",
        "спокойно",
        0.15,
        "он попросил сделать что-то",
        (0.0, 0.0, 0.0),
        0.9,
        _patterns(
            r"\b(?:найди|открой|закрой|напиши|сделай|запусти|посмотри|"
            r"покажи|прочитай|скажи|нажми|введи|сохрани|поищи)\b",
        ),
    ),
)


class FastAppraiser:
    """Детерминированный front-end перед LLM appraisal."""

    def __init__(self, min_confidence: float = 0.82) -> None:
        self.min_confidence = max(0.0, min(1.0, float(min_confidence)))

    @staticmethod
    def _negated(text: str, match: re.Match[str]) -> bool:
        """Не считать событием прямое отрицание: «я не люблю тебя» — не ласка."""
        prefix = text[max(0, match.start() - 12) : match.start()].lower()
        return bool(re.search(r"\bне\s+(?:совсем\s+|уже\s+|мне\s+)?$", prefix))

    def evaluate(self, text: str) -> FastEvent | None:
        """Вернуть событие только при достаточной уверенности."""
        source = " ".join(str(text or "").split())
        if not source:
            return None
        matches: list[tuple[_Rule, re.Match[str]]] = []
        for rule in _RULES:
            for pattern in rule.patterns:
                match = pattern.search(source)
                if not match:
                    continue
                if self._negated(source, match):
                    continue
                matches.append((rule, match))
                break
        if not matches:
            return None

        # Самое сильное событие важнее, но смешанная реплика всегда неуверенна.
        rule, _ = max(matches, key=lambda item: item[0].significance)
        confidence = rule.confidence
        if len(matches) > 1:
            confidence *= 0.65
        if len(source) > 240:
            confidence *= 0.9
        if confidence < self.min_confidence:
            return None
        return FastEvent(
            event=rule.event,
            label=rule.label,
            significance=rule.significance,
            reason=rule.reason,
            deltas=rule.deltas,
            confidence=confidence,
        )
