"""Проверка собственных догадок: от «я так подумала» к «он подтвердил».

Внутренняя речь может предложить определение, но оно остаётся её догадкой.
Этот модуль держит такие догадки отдельно и умеет принять ответ человека:

- «да, верно» — догадка становится знанием с уверенностью человека;
- «нет» — догадка отклоняется, а не продолжает жить как факт;
- «нет, X — это Y» — человек заменяет её своим объяснением.

Список догадок только показывается в её состоянии. Никакого действия он не
назначает: спросить ли его и когда, она решает сама.
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
from dataclasses import asdict, dataclass
from typing import Any

from ..db.db import get_kv, set_kv
from .concepts import Concept, ConceptLearner, _normalize, _stem

STATE_KEY = "cognition.verifications"

_CONFIRM = frozenset(
    {
        "да",
        "ага",
        "угу",
        "верно",
        "точно",
        "правильно",
        "именно",
        "правда",
        "да верно",
        "да точно",
        "да правильно",
        "да это так",
        "да ты права",
        "ты права",
        "всё так",
        "все так",
    }
)
_REJECT = frozenset(
    {
        "нет",
        "неа",
        "не совсем",
        "неправда",
        "не верно",
        "неверно",
        "неправильно",
        "не так",
        "ошибка",
        "нет не так",
        "нет не верно",
        "не угадала",
    }
)


@dataclass
class Hypothesis:
    """Её собственное предположение, которое ещё не проверено."""

    subject: str
    statement: str
    status: str = "pending"
    confidence: float = 0.5
    source: str = "self"
    created_at: float = 0.0
    updated_at: float = 0.0
    attempts: int = 0

    @property
    def key(self) -> str:
        return _stem(_normalize(self.subject).split()[-1]) if self.subject else ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Hypothesis:
        allowed = set(cls.__dataclass_fields__)
        return cls(**{key: value for key, value in raw.items() if key in allowed})


class VerificationLoop:
    """Хранит её гипотезы и связывает их с ответами человека."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn
        self._items: dict[str, Hypothesis] = {}
        self._loaded = False

    def load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        raw = get_kv(self.conn, STATE_KEY)
        if not raw:
            return
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return
        for item in data.get("hypotheses") or []:
            hypothesis = Hypothesis.from_dict(item)
            if hypothesis.key:
                self._items[hypothesis.key] = hypothesis

    def save(self) -> None:
        self.load()
        set_kv(
            self.conn,
            STATE_KEY,
            json.dumps(
                {"hypotheses": [item.to_dict() for item in self._items.values()]},
                ensure_ascii=False,
            ),
        )

    def register(self, learner: ConceptLearner) -> list[dict[str, Any]]:
        """Забрать новые определения, которые она придумала сама.

        Чужие объяснения сюда не попадают: их уже подтвердил человек. Своя
        догадка, которую он подтвердил раньше, повторно не предлагается.
        """
        self.load()
        learner.load()
        now = time.time()
        added: list[dict[str, Any]] = []
        for concept in learner.concepts.values():
            if not concept.definition or concept.sources.get("self", 0) <= 0:
                continue
            if concept.sources.get("user", 0) > 0:
                continue
            key = _stem(concept.key)
            if not key:
                continue
            current = self._items.get(key)
            if current is not None and current.status == "confirmed":
                continue
            if current is not None and current.statement == concept.definition:
                continue
            hypothesis = Hypothesis(
                subject=concept.name or concept.key,
                statement=concept.definition,
                confidence=min(0.5, float(concept.confidence)),
                created_at=current.created_at if current else now,
                updated_at=now,
                attempts=current.attempts if current else 0,
            )
            self._items[key] = hypothesis
            added.append(hypothesis.to_dict())
        if added:
            self.save()
        return added

    def pending(self, *, limit: int = 5) -> list[dict[str, Any]]:
        self.load()
        items = [item for item in self._items.values() if item.status == "pending"]
        items.sort(key=lambda item: item.updated_at, reverse=True)
        return [item.to_dict() for item in items[: max(1, int(limit))]]

    def summary(self, *, limit: int = 2) -> str:
        """Показать её сомнения, не превращая их в инструкцию."""
        items = self.pending(limit=limit)
        if not items:
            return ""
        return "Есть догадки, которые я хочу проверить: " + "; ".join(
            f"{item['subject']} — {item['statement']}" for item in items
        )

    def stats(self) -> dict[str, int]:
        self.load()
        return {
            "pending": sum(item.status == "pending" for item in self._items.values()),
            "confirmed": sum(item.status == "confirmed" for item in self._items.values()),
            "rejected": sum(item.status == "rejected" for item in self._items.values()),
        }

    def _candidate(self, text: str) -> Hypothesis | None:
        pending = [item for item in self._items.values() if item.status == "pending"]
        if not pending:
            return None
        normalized = f" {_normalize(text)} "
        mentioned = [
            item
            for item in pending
            if item.key and f" {item.key} " in normalized
        ]
        if mentioned:
            return max(mentioned, key=lambda item: item.updated_at)
        return max(pending, key=lambda item: item.updated_at)

    @staticmethod
    def _answer_kind(text: str) -> str:
        normalized = _normalize(text).strip(" .!?,;:")
        normalized = re.sub(r"[^\w\s-]", " ", normalized)
        normalized = " ".join(normalized.split())
        if normalized in _CONFIRM:
            return "confirmed"
        if normalized in _REJECT:
            return "rejected"
        return ""

    def resolve(self, text: str, learner: ConceptLearner) -> dict[str, Any]:
        """Принять его ответ на догадку. Молчание/другая тема ничего не меняют."""
        self.load()
        learner.load()
        candidate = self._candidate(text)
        if candidate is None:
            return {"status": "none"}
        # Поправка важнее «нет»: человек не просто отверг, а объяснил сам.
        from .inner_speech import extract_definitions

        corrections = extract_definitions(str(text or ""))
        if corrections:
            corrected: list[str] = []
            matches_candidate = False
            for subject, definition in corrections:
                if learner.teach(subject, definition, source="user", confidence=0.9):
                    corrected.append(subject)
                key = _stem(_normalize(subject).split()[-1])
                if key == candidate.key:
                    matches_candidate = True
            if corrected and matches_candidate:
                candidate.status = "confirmed"
                candidate.updated_at = time.time()
                candidate.confidence = 0.9
                self.save()
                return {"status": "corrected", "subjects": corrected}
            if corrected:
                # Это объяснение другой темы, а не ответ на текущую догадку.
                return {"status": "corrected_other", "subjects": corrected}
        kind = self._answer_kind(text)
        if not kind:
            return {"status": "none"}
        candidate.status = kind
        candidate.updated_at = time.time()
        candidate.attempts += 1
        concept = learner.concepts.get(candidate.key)
        if concept is not None:
            if kind == "confirmed":
                _confirm_concept(concept)
            else:
                concept.confidence = min(float(concept.confidence), 0.2)
                concept.sources["rejected"] = concept.sources.get("rejected", 0) + 1
            learner.save()
        self.save()
        return {"status": kind, "subject": candidate.subject}


def _confirm_concept(concept: Concept) -> None:
    """Подтверждение человеком — не ещё одна её догадка, а его свидетельство."""
    concept.confidence = max(0.9, float(concept.confidence))
    concept.sources["user"] = concept.sources.get("user", 0) + 1
