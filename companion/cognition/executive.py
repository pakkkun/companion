"""Исполнительный контроль: типизированное решение до генерации речи.

Контроллер не пишет текст и не вызывает модель. Он решает только, что
сделать с текущим событием: ответить, уточнить, действовать, промолчать,
запомнить или передать сложный случай большой модели. Решение зависит не
только от текста, но и от Personality Kernel, Relationship State и аффекта.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .models import CognitiveState

if TYPE_CHECKING:
    from ..config import CognitionConfig
    from ..emotions.appraisal import Appraisal

ACTION_ANSWER = "answer"
ACTION_ASK = "ask"
ACTION_ACT = "act"
ACTION_SILENT = "silent"
ACTION_DEFER = "defer"
ACTION_REMEMBER = "remember"

_ACTIONS = frozenset(
    {
        ACTION_ANSWER,
        ACTION_ASK,
        ACTION_ACT,
        ACTION_SILENT,
        ACTION_DEFER,
        ACTION_REMEMBER,
    }
)

_ACTION_WORDS = re.compile(
    r"\b(?:"
    r"открой|открыть|запусти|запустить|найди|найти|поищи|прочитай|прочитать|"
    r"запиши|записать|поставь|включи|выключи|удали|удать|перемести|скачай|"
    r"зайди|посмотри|исправь|покажи|напиши|отправь|задай|разберись|"
    r"сделай|сделать|помоги|помочь|почини|починить|создай|создать"
    r")\b",
    re.IGNORECASE,
)

_REMEMBER_WORDS = re.compile(
    r"\b(?:запомни|запомнить|не забудь|не забывай|имей в виду)\b",
    re.IGNORECASE,
)

_VAGUE_OBJECT = re.compile(
    r"\b(?:это|этим|этого|тут|там|вот это|разберись с этим|помоги с этим)\b",
    re.IGNORECASE,
)

_CHATTER = re.compile(
    r"^\s*(?:"
    r"привет(?: всем)?|всем привет|здравствуй(?:те)?(?: всем)?|"
    r"спасибо(?: всем)?|ага|угу|ок|окей|кк|спокойной ночи|доброе утро|"
    r"добрый день|добрый вечер"
    r")\s*[.!]?\s*$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ExecutiveDecision:
    """Одно типизированное решение и уверенность в нём."""

    action: str
    confidence: float
    reason: str

    def __post_init__(self) -> None:
        if self.action not in _ACTIONS:
            raise ValueError(f"Неизвестное исполнительное решение: {self.action}")

    @property
    def uses_llm(self) -> bool:
        """Нужна ли большая модель для выбранного поведения."""
        return self.action in {ACTION_ANSWER, ACTION_ASK, ACTION_ACT, ACTION_DEFER}


class ExecutiveController:
    """Дешёвый выбор поведения по состоянию, а не только по промпту."""

    def __init__(self, config: CognitionConfig) -> None:
        self.config = config

    def decide(
        self,
        user_text: str,
        *,
        appraisal: Appraisal,
        cognitive_state: CognitiveState,
        may_silence: bool = False,
        addressed: bool = False,
    ) -> ExecutiveDecision:
        text = str(user_text or "").strip()
        lowered = text.casefold()
        traits = cognitive_state.personality.traits
        warmth = float(traits.get("warmth", 0.5))
        assertiveness = float(traits.get("assertiveness", 0.5))
        anxiety = float(traits.get("attachment_anxiety", 0.3))
        autonomy = float(traits.get("autonomy", 0.7))
        energy = cognitive_state.affect.energy
        trust = cognitive_state.relationship.trust

        if _REMEMBER_WORDS.search(lowered):
            confidence = 0.9 + 0.05 * assertiveness
            return ExecutiveDecision(
                ACTION_REMEMBER,
                min(0.99, confidence),
                "он прямо попросил сохранить это",
            )

        if _ACTION_WORDS.search(lowered):
            # Уверенность падает, если объект просьбы расплывчатый: тогда
            # сначала нужно уточнение, а не рискованное действие.
            vague = bool(_VAGUE_OBJECT.search(lowered))
            confidence = 0.86 + 0.06 * assertiveness - 0.35 * vague
            confidence -= 0.2 * max(0.0, 0.45 - energy)
            if vague:
                return ExecutiveDecision(
                    ACTION_ASK,
                    max(0.0, min(0.95, confidence)),
                    "просьба есть, но её предмет неясен",
                )
            return ExecutiveDecision(
                ACTION_ACT,
                max(0.0, min(0.98, confidence)),
                "явная просьба выполнить действие",
            )

        # Личная беседа: молчание без объяснения ранит сильнее ответа.
        if not may_silence:
            if appraisal.source == "model":
                # Смысл разобрала большая модель: это сложный случай, и его
                # решение не подменяется простым «ответить».
                return ExecutiveDecision(
                    ACTION_DEFER,
                    0.68,
                    "смысл неоднозначен, его разбирает модель",
                )
            return ExecutiveDecision(
                ACTION_ANSWER,
                0.9,
                "это личная беседа, где она отвечает",
            )

        if addressed:
            return ExecutiveDecision(
                ACTION_ANSWER,
                0.92,
                "её позвали прямо",
            )

        if _CHATTER.match(text):
            # В общем канале Зера не обязана отвечать на каждое «ага».
            # Тёплая и привязанная она вступает в беседу чаще, но и у неё есть
            # право не отвечать на пустой шум.
            confidence = 0.82 + 0.05 * autonomy - 0.12 * warmth - 0.1 * anxiety
            confidence += 0.08 * (0.55 - trust)
            if confidence >= self.config.executive_min_confidence:
                return ExecutiveDecision(
                    ACTION_SILENT,
                    min(0.97, confidence),
                    "в общем канале это пустой шум, а не обращение к ней",
                )

        if appraisal.source == "fast" and appraisal.significance >= 0.45:
            return ExecutiveDecision(
                ACTION_ANSWER,
                0.75,
                "значимое событие требует её внимания",
            )

        # Сложный, неоднозначный случай не решается шаблоном: его понимает и
        # формулирует большая модель.
        return ExecutiveDecision(
            ACTION_DEFER,
            0.6,
            "смысл неоднозначен, решение передаётся модели",
        )
