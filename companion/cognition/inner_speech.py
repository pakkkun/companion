"""Внутренняя речь: она думает над тем, что узнала, вне диалога.

У неё уже есть размышления о себе (`autonomy._maybe_think`). Этот модуль
делает их предметными: тема приходит из её собственного состояния — вопрос,
который её тянет, понятие, которое она часто встречала, но не поняла, или
недавнее действие с плохим исходом. Ничего внешнего тему не назначает.

Вторая половина — пища для обучения: мысль возвращается в ученик понятий
как её собственный источник (`source="self"`), а не как слово человека.
Поэтому её выводы весят меньше, чем его объяснения, и остаются помечены
как её догадки.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Any

from .concepts import ConceptLearner
from .core import CognitiveCore


@dataclass
class InnerTopic:
    """Тема, которую она выбрала сама, и что у неё есть о ней."""

    topic: str
    context: str
    source: str
    reference: str = ""


def choose_topic(
    conn: sqlite3.Connection,
    *,
    core: CognitiveCore,
    learner: ConceptLearner,
) -> InnerTopic | None:
    """Выбрать тему из её состояния. Ничего не навязывать: пусто — значит пусто."""
    from .verification import VerificationLoop

    rejected = VerificationLoop(conn).rejected_to_reflect(limit=1)
    if rejected:
        item = rejected[0]
        evidence = "; ".join(item.get("evidence") or []) or "опоры не были записаны"
        context = (
            f"Её догадка о «{item['subject']}» отклонена: "
            f"«{item['statement']}». Её опоры: {evidence}. "
            "Что она приняла за основание и как теперь пересмотреть вывод?"
        )
        if item.get("inquiry"):
            context += f" Раньше её собственный вопрос был: {item['inquiry']}."
        return InnerTopic(
            topic=f"Почему её догадка о «{item['subject']}» оказалась неверной?",
            context=context,
            source="verification",
            reference=str(item["subject"]),
        )

    questions = learner.open_questions()
    if questions:
        top = questions[0]
        concept = learner.concepts.get(top["subject"])
        context = (
            f"Её тянет узнать: {top['text']}. "
            f"Это {'про него самого' if top['kind'] == 'person' else 'про мир'}. "
            f"Тянет {top['pull']:.2f}."
        )
        if concept and concept.examples:
            context += " Где она это встречала: " + "; ".join(concept.examples[:2])
        return InnerTopic(topic=top["text"], context=context, source="question")

    unnamed = [
        concept
        for concept in learner.concepts.values()
        if concept.count >= 3 and not concept.definition
    ]
    if unnamed:
        unnamed.sort(key=lambda item: -item.count)
        concept = unnamed[0]
        context = (
            f"Она часто слышит «{concept.name or concept.key}», но не понимает, "
            "что это для него значит. Примеры: " + "; ".join(concept.examples[:3])
        )
        return InnerTopic(
            topic=f"Что для него значит «{concept.name or concept.key}»?",
            context=context,
            source="concept",
        )

    from .outcomes import pairs

    recent = pairs(conn, limit=6)
    bad = [item for item in recent if float(item["outcome"].get("score") or 0.0) < -0.2]
    if bad:
        item = bad[0]
        decision = item["decision"]
        context = (
            f"Недавно она сделала {decision.get('action')}: "
            f"«{str(decision.get('reply') or '')[:160]}», "
            f"а исход вышел {item['outcome'].get('score')}. "
            "Что она могла понять не так?"
        )
        return InnerTopic(
            topic="Почему это не сработало и что она могла понять не так?",
            context=context,
            source="outcome",
        )
    return None


def digest_thought(
    conn: sqlite3.Connection,
    learner: ConceptLearner,
    thought: str,
) -> dict[str, Any]:
    """Вернуть мысль в обучение — как её собственный вывод, а не как факт.

    Определения из её размышлений весят меньше человеческих: это её
    интерпретация, которую он может поправить.
    """
    text = str(thought or "").strip()
    if not text:
        return {"taught": [], "learned": False}
    taught: list[str] = []
    for subject, definition in extract_definitions(text):
        if learner.teach(subject, definition, source="self", confidence=0.5):
            taught.append(subject)
    # Свободный вывод не разбирается на новые «понятия»: это создавало бы
    # ассоциации из выдуманных слов. Обычная мысль уходит в VerificationLoop,
    # а сюда возвращаются только явные определения с пониженной уверенностью.
    # Даже при наличии определения весь остаток монолога не становится опытом.
    return {"taught": taught, "learned": bool(taught)}


def extract_definitions(text: str) -> list[tuple[str, str]]:
    """Определения из текста: «X — это Y» и «X значит Y»."""
    from .concepts import _DEFINITION, _MEANING, _valid_definition_subject

    found: list[tuple[str, str]] = []
    for pattern in (_DEFINITION, _MEANING):
        for match in pattern.finditer(text):
            subject = match.group("subject").strip()
            definition = match.group("definition").strip()
            if subject and definition and _valid_definition_subject(subject):
                found.append((subject, definition))
    return found
