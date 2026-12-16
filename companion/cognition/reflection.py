"""Критика внутренней речи перед тем, как она станет новым опытом.

Модель умеет правдоподобно пересказать вопрос и назвать это размышлением.
Если такой текст сразу вернуть в ученик понятий, следующая мысль будет
учиться на собственном эхе. Здесь нужен независимый дешёвый фильтр:

- есть ли содержательные слова, которых не было в вопросе и опыте;
- не повторяет ли она недавнюю мысль;
- действительно ли названные опоры похожи на известный контекст.

Фильтр не решает, истинна ли мысль, и не оценивает её литературность. Он
только отделяет новый проверяемый вывод от эха. Слабая мысль остаётся в
журнале, но не поступает в обучение.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from .concepts import _normalize, _stem, _tokens

# Слова самого процесса размышления не являются новым знанием о предмете.
# «Я хочу понять Стокгольм» и «Что такое Стокгольм?» поэтому остаются эхом,
# а «Стокгольм — город» содержит новую проверяемую связь.
_INTENTION_ONLY = re.compile(
    r"^\s*(?:я\s+)?(?:хочу|мне\s+хочется|надо|нужно)\s+"
    r"(?:понять|узнать|разобраться|подумать)\b",
    re.IGNORECASE,
)

_PROCESS_WORDS = frozenset(
    _stem(word)
    for word in (
        "думать",
        "задуматься",
        "мысль",
        "хотеть",
        "интересно",
        "интерес",
        "любопытно",
        "любопытство",
        "понимать",
        "понять",
        "понятно",
        "непонятно",
        "разбираться",
        "разобраться",
        "узнавать",
        "узнать",
        "знать",
        "сомневаться",
        "казаться",
        "кажется",
        "похоже",
        "возможно",
        "наверное",
        "нужно",
        "важно",
        "проверить",
        "вывод",
        "вопрос",
        "ответить",
        "ответ",
        # Живые формы, которые грубый стем не сводит к инфинитиву.
        "такое",
        "хочу",
        "хочешь",
        "хочет",
        "задумалась",
        "задумался",
        "думаю",
        "думаешь",
        "разберусь",
        "разберёмся",
        "понимаю",
        "пойму",
        "узнаю",
        "интересуюсь",
        "сомневаюсь",
        "хочется",
        "подумать",
        "раздумывать",
        "почему",
        "зачем",
        "тянуть",
        "тянет",
    )
)


@dataclass(frozen=True)
class ThoughtCritique:
    """Диагностика мысли, а не оценка её интеллекта или истинности."""

    novelty: float
    grounding: float
    repetition: float
    learnable: bool
    problems: tuple[str, ...] = ()

    @property
    def score(self) -> float:
        """Сравнить исходник и исправление, не смешивая это с истинностью."""
        base = (
            0.5 * self.novelty
            + 0.3 * self.grounding
            + 0.2 * (1.0 - self.repetition)
        )
        # Незавершённая мысль не должна побеждать исправление только за счёт
        # длинного контекста и красивых, но неподтверждённых опор.
        return base * (0.5 if self.problems else 1.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "novelty": round(self.novelty, 3),
            "grounding": round(self.grounding, 3),
            "repetition": round(self.repetition, 3),
            "score": round(self.score, 3),
            "learnable": self.learnable,
            "problems": list(self.problems),
        }


def _overlap(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left)


def _basis_grounding(basis: Iterable[str], context: str) -> float:
    """Насколько названные опоры буквально поддержаны известным контекстом."""
    known = set(_tokens(context))
    normalized_context = _normalize(context)
    scores: list[float] = []
    for item in basis:
        text = " ".join(str(item or "").split()).strip()
        if not text:
            continue
        if _normalize(text) in normalized_context:
            scores.append(1.0)
            continue
        words = set(_tokens(text)) - _PROCESS_WORDS
        if not words:
            # Короткая опора вроде «это про него» проверяется только как
            # подстрока; содержательную уверенность из неё извлечь нечего.
            scores.append(0.0)
        else:
            scores.append(_overlap(words, known))
    return sum(scores) / len(scores) if scores else 1.0


def critique_thought(
    thought: str,
    *,
    topic: str = "",
    context: str = "",
    basis: Iterable[str] = (),
    previous: Iterable[str] = (),
) -> ThoughtCritique:
    """Найти эхо, повтор и неподтверждённые опоры до возврата в обучение."""
    words = set(_tokens(thought))
    substantive = words - _PROCESS_WORDS
    known = set(_tokens("\n".join((topic, context))))
    novel = substantive - known
    novelty = len(novel) / max(1, len(substantive))

    recent = [set(_tokens(item)) for item in previous if str(item or "").strip()]
    repetition = max(
        (
            len(words & old) / max(1, len(words | old))
            for old in recent
            if old
        ),
        default=0.0,
    )
    grounding = _basis_grounding(basis, context)

    problems: list[str] = []
    sentences = [item for item in re.split(r"[.!?]+", thought) if item.strip()]
    if len(sentences) == 1 and _INTENTION_ONLY.search(thought):
        problems.append("называет намерение подумать, но не делает вывод")
    if not novel:
        problems.append("пересказывает вопрос или опыт без нового вывода")
    if repetition >= 0.72:
        problems.append("повторяет недавнюю мысль")
    if grounding < 0.34:
        problems.append("названные опоры не подтверждены контекстом")
    return ThoughtCritique(
        novelty=novelty,
        grounding=grounding,
        repetition=repetition,
        learnable=not problems,
        problems=tuple(problems),
    )
