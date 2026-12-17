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
from dataclasses import asdict, dataclass, field
from typing import Any

from ..db.db import get_kv, set_kv
from .concepts import ConceptLearner, _normalize, _stem, _tokens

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
    # Как именно завершилась проверка. При corrected исходная догадка
    # отклонена, а новое определение человека хранится отдельно.
    resolution: str = ""
    confidence: float = 0.5
    source: str = "self"
    origin: str = "free_thought"
    thought_id: int = 0
    created_at: float = 0.0
    updated_at: float = 0.0
    attempts: int = 0
    evidence: list[str] = field(default_factory=list)
    # Вопрос, который возник у неё при размышлении. Он ещё не задан человеку.
    inquiry: str = ""
    # Гипотеза не равна заданному вопросу. Эти поля связывают короткий ответ
    # с фактической репликой, в которой она его действительно спросила.
    asked_at: float = 0.0
    question: str = ""
    channel: str = ""
    chat_id: str = ""
    # Внутренний ключ фактически доставленного хода. Старые записи с 0 не
    # участвуют в связанных метриках, но остаются читаемыми.
    asked_decision_id: int = 0
    # Отклонённая догадка должна один раз стать материалом переосмысления,
    # а не бесконечно выбираться как самая свежая ошибка.
    reflected_at: float = 0.0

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
        self._history: list[Hypothesis] = []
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
        self._history = [
            Hypothesis.from_dict(item) for item in data.get("history") or []
        ]

    def save(self) -> None:
        self.load()
        set_kv(
            self.conn,
            STATE_KEY,
            json.dumps(
                {
                    "hypotheses": [item.to_dict() for item in self._items.values()],
                    "history": [item.to_dict() for item in self._history[-5000:]],
                },
                ensure_ascii=False,
            ),
        )

    def expected_confirmation(self, origin: str, *, min_resolved: int = 4) -> float:
        """Сглаженная самомодель: чего ждать от следующей такой догадки."""
        outcomes = self.outcome_stats()
        specific = (outcomes["by_origin"].get(origin) or {})
        source = (
            specific
            if specific.get("resolved", 0) >= min_resolved
            else outcomes
            if outcomes["resolved"] >= min_resolved
            else None
        )
        if source is None:
            return 0.5
        # Beta(2,2)-сглаживание: четыре ошибки дают 0.25, а не ложный ноль.
        return (float(source["confirmed"]) + 2.0) / (float(source["resolved"]) + 4.0)

    def register(
        self,
        learner: ConceptLearner,
        *,
        evidence: list[str] | None = None,
        thought_id: int = 0,
    ) -> list[dict[str, Any]]:
        """Забрать новые определения, которые она придумала сама.

        Чужие объяснения сюда не попадают: их уже подтвердил человек. Своя
        догадка, которую он подтвердил раньше, повторно не предлагается.
        """
        self.load()
        learner.load()
        now = time.time()
        prior = self.expected_confirmation("definition")
        added: list[dict[str, Any]] = []
        for concept in learner.concepts.values():
            if not concept.definition or concept.sources.get("self", 0) <= 0:
                continue
            # Упоминание человеком — ещё не подтверждение её определения.
            # Пропускаем только объяснение, которое действительно получено от
            # человека с высокой уверенностью; повтор уже проверен ниже.
            if concept.sources.get("user", 0) > 0 and concept.confidence >= 0.9:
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
                origin="definition",
                thought_id=int(thought_id),
                confidence=min(0.5, float(concept.confidence), prior),
                created_at=current.created_at if current else now,
                updated_at=now,
                attempts=current.attempts if current else 0,
                evidence=[
                    " ".join(str(item or "").split()).strip()[:240]
                    for item in (evidence or [])[:3]
                    if str(item or "").strip()
                ],
            )
            self._items[key] = hypothesis
            added.append(hypothesis.to_dict())
        if added:
            self.save()
        return added

    def register_statement(
        self,
        *,
        subject: str,
        statement: str,
        confidence: float = 0.5,
        evidence: list[str] | None = None,
        inquiry: str = "",
        thought_id: int = 0,
    ) -> dict[str, Any] | None:
        """Сохранить обычный вывод как гипотезу, не создавая понятия из его слов.

        Внутренняя речь вольна предполагать. Но пока человек не подтвердил вывод,
        «синдром», «тайна» и прочие новые слова не должны становиться её знанием
        и влиять на следующие ассоциации. Гипотеза видна и доступна проверке.
        """
        self.load()
        clean_subject = " ".join(str(subject or "").split()).strip()[:120]
        clean_statement = " ".join(str(statement or "").split()).strip()[:500]
        if not clean_subject or not clean_statement:
            return None
        subject_words = clean_subject.split()
        if subject_words[0].casefold() in {"что", "как", "почему", "зачем"}:
            # Тема может быть вопросом «Что такое Стокгольм в контексте…».
            # Если предмет выделен кавычками, он точнее любого эвристического
            # выбора из остальных слов вопроса.
            quoted = re.search(r"[«\"]([^»\"]{1,80})[»\"]", clean_subject)
            # Иначе предмет — первое содержательное слово после вопросительной
            # конструкции, а не вся тема и не случайный хвост про контекст.
            content = [
                token
                for token in _tokens(clean_subject)
                if token not in {"так", "значит"}
            ]
            if quoted:
                clean_subject = quoted.group(1).strip()
            elif content:
                clean_subject = content[0]
        key = _stem(_normalize(clean_subject).split()[-1])
        if not key:
            return None
        current = self._items.get(key)
        if current is not None and current.statement == clean_statement:
            return None
        if current is not None and current.status == "confirmed":
            return None
        now = time.time()
        hypothesis = Hypothesis(
            subject=clean_subject,
            statement=clean_statement,
            thought_id=int(thought_id),
            confidence=max(
                0.0,
                min(0.5, float(confidence), self.expected_confirmation("free_thought")),
            ),
            created_at=current.created_at if current else now,
            updated_at=now,
            attempts=current.attempts if current else 0,
            evidence=[
                " ".join(str(item or "").split()).strip()[:240]
                for item in (evidence or [])[:3]
                if str(item or "").strip()
            ],
            inquiry=" ".join(str(inquiry or "").split()).strip()[:300],
        )
        self._items[key] = hypothesis
        self.save()
        return hypothesis.to_dict()

    @staticmethod
    def _mentioned(item: Hypothesis, text: str) -> bool:
        plain = re.sub(r"[^\w\s-]", " ", _normalize(text))
        normalized = f" {' '.join(plain.split())} "
        if item.key and f" {item.key} " in normalized:
            return True
        statement_words = set(_tokens(item.statement))
        reply_words = set(_tokens(text))
        # Длинная свободная мысль может быть перефразирована в вопросе.
        # Одного общего слова мало, нужен заметный словарный след.
        return (
            len(statement_words) >= 2
            and len(statement_words & reply_words) >= 2
            and len(statement_words & reply_words) / len(statement_words) >= 0.3
        )

    @staticmethod
    def _is_binary_question(text: str) -> bool:
        """Можно ли на этот вопрос содержательно ответить просто «да/нет»."""
        normalized = _normalize(text).strip(" ?！？!.,;:")
        normalized = re.sub(r"[^\w\s-]", " ", normalized)
        normalized = " ".join(normalized.split())
        if re.search(r"\bверно\b|\bправда\b|\bправильно\b|\bтак\s+ли\b", normalized):
            return True
        if re.search(r"\bли\b", normalized):
            return True
        # «Что такое X?» запрашивает объяснение, а не подтверждение уже
        # сформулированной догадки; «да» здесь не имеет проверяющего смысла.
        return bool(
            re.match(
                r"^(?:я\s+права|ты\s+(?:считаешь|думаешь|согласен)|это\b)",
                normalized,
            )
        )

    def note_reply(
        self,
        text: str,
        *,
        channel: str = "",
        chat_id: str = "",
        decision_id: int = 0,
    ) -> list[dict[str, Any]]:
        """Запомнить, какую гипотезу она действительно спросила вслух.

        Метод не решает, что пора спрашивать: он вызывается уже после её
        собственной реплики. Без знака вопроса и связи с предметом никакого
        ожидания ответа не возникает.
        """
        self.load()
        clean = " ".join(str(text or "").split()).strip()
        if ("?" not in clean and "？" not in clean) or not self._is_binary_question(clean):
            return []
        now = time.time()
        asked: list[dict[str, Any]] = []
        for item in self._items.values():
            if item.status != "pending" or not self._mentioned(item, clean):
                continue
            item.asked_at = now
            item.updated_at = now
            item.question = clean[:500]
            item.channel = channel
            item.chat_id = chat_id
            item.asked_decision_id = max(0, int(decision_id))
            item.attempts += 1
            asked.append(item.to_dict())
        if asked:
            self.save()
        return asked

    def pending(self, *, limit: int = 5) -> list[dict[str, Any]]:
        self.load()
        items = [item for item in self._items.values() if item.status == "pending"]
        items.sort(key=lambda item: item.updated_at, reverse=True)
        return [item.to_dict() for item in items[: max(1, int(limit))]]

    def awaiting(self, *, limit: int = 5) -> list[dict[str, Any]]:
        """Только те догадки, на вопрос о которых ещё не получен ответ."""
        return [item for item in self.pending(limit=limit) if item["asked_at"] > 0]

    def rejected_to_reflect(self, *, limit: int = 1) -> list[dict[str, Any]]:
        """Новые отклонения, которые она ещё не переосмыслила."""
        self.load()
        items = [
            item
            for item in self._items.values()
            if item.status == "rejected" and item.reflected_at <= 0
        ]
        items.sort(key=lambda item: item.updated_at, reverse=True)
        return [item.to_dict() for item in items[: max(1, int(limit))]]

    def mark_reflected(self, subject: str) -> bool:
        """Отметить переосмысление, не стирая сам факт прошлой ошибки."""
        self.load()
        key = _stem(_normalize(subject).split()[-1]) if subject else ""
        item = self._items.get(key)
        if item is None or item.status != "rejected":
            return False
        item.reflected_at = time.time()
        self.save()
        return True

    def summary(self, *, limit: int = 2) -> str:
        """Показать её сомнения, не превращая их в инструкцию."""
        items = self.pending(limit=limit)
        if not items:
            return ""
        parts: list[str] = []
        for item in items:
            text = f"{item['subject']} — {item['statement']}"
            if item.get("inquiry"):
                text += f" (её собственный вопрос: {item['inquiry']})"
            parts.append(text)
        return "Есть догадки, которые я хочу проверить: " + "; ".join(parts)

    def stats(self) -> dict[str, int]:
        self.load()
        return {
            "pending": sum(item.status == "pending" for item in self._items.values()),
            "awaiting": sum(
                item.status == "pending" and item.asked_at > 0
                for item in self._items.values()
            ),
            "confirmed": sum(item.status == "confirmed" for item in self._items.values()),
            "rejected": sum(item.status == "rejected" for item in self._items.values()),
        }

    def _record_outcome(self, item: Hypothesis) -> None:
        """Добавить неизменяемый исход; новые версии не переписывают историю."""
        self._history.append(Hypothesis.from_dict(item.to_dict()))
        del self._history[:-5000]

    def resolved(self, *, limit: int = 1000) -> list[dict[str, Any]]:
        """Завершённые проверки по времени: обучающие метки для shadow-критика."""
        self.load()
        # До появления history в KV были только текущие элементы. Сохраняем
        # такие legacy-исходы и не дублируем уже журналированные.
        items = list(self._history)
        seen = {
            (item.subject, item.statement, item.status, item.updated_at)
            for item in items
        }
        for item in self._items.values():
            key = (item.subject, item.statement, item.status, item.updated_at)
            if item.status in {"confirmed", "rejected"} and key not in seen:
                items.append(item)
                seen.add(key)
        items.sort(key=lambda item: item.updated_at)
        return [item.to_dict() for item in items[-max(1, int(limit)) :]]

    def outcome_stats(self) -> dict[str, Any]:
        """Качество гипотез по реальным исходам, а не по её уверенности."""
        self.load()
        resolved = [Hypothesis.from_dict(item) for item in self.resolved(limit=5000)]

        def summarize(items: list[Hypothesis]) -> dict[str, Any]:
            confirmed = sum(item.status == "confirmed" for item in items)
            rejected = sum(item.status == "rejected" for item in items)
            total = len(items)
            return {
                "resolved": total,
                "confirmed": confirmed,
                "rejected": rejected,
                "confirmation_rate": round(confirmed / total, 3) if total else None,
            }

        origins = sorted({item.origin for item in resolved})
        return {
            **summarize(resolved),
            "mean_attempts": (
                round(sum(item.attempts for item in resolved) / len(resolved), 2)
                if resolved
                else 0.0
            ),
            "evidence_coverage": (
                round(sum(bool(item.evidence) for item in resolved) / len(resolved), 3)
                if resolved
                else 0.0
            ),
            "by_origin": {
                origin: summarize([item for item in resolved if item.origin == origin])
                for origin in origins
            },
        }

    def shadow_stats(self) -> dict[str, Any]:
        """Проверить shadow-прогнозы на исходах, которые появились позже."""
        self.load()
        predictions: dict[int, float] = {}
        rows = self.conn.execute(
            "SELECT payload FROM machine_observations "
            "WHERE kind='deliberation' ORDER BY id"
        ).fetchall()
        for row in rows:
            try:
                payload = json.loads(row["payload"])
                thought_id = int(payload.get("thought_id") or 0)
                score = float(
                    (payload.get("learned_critic") or {})["confirmation_probability"]
                )
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                continue
            if thought_id > 0 and 0.0 <= score <= 1.0:
                predictions[thought_id] = score
        resolved = {
            int(item["thought_id"]): item
            for item in self.resolved(limit=5000)
            if int(item.get("thought_id") or 0) in predictions
        }
        pairs = [
            (predictions[thought_id], 1.0 if item["status"] == "confirmed" else 0.0)
            for thought_id, item in resolved.items()
        ]
        if not pairs:
            return {"examples": 0, "brier": None, "accuracy": None}
        return {
            "examples": len(pairs),
            "brier": round(sum((score - actual) ** 2 for score, actual in pairs) / len(pairs), 4),
            "accuracy": round(
                sum((score >= 0.5) == bool(actual) for score, actual in pairs) / len(pairs),
                4,
            ),
        }

    def self_assessment(self, *, min_resolved: int = 4) -> str:
        """Самомодель из подтверждений, без самооценки и готовых решений."""
        outcomes = self.outcome_stats()
        if outcomes["resolved"] < max(1, int(min_resolved)):
            return ""
        parts = [
            "По прошлым проверкам моих догадок: "
            f"подтверждено {outcomes['confirmed']} из {outcomes['resolved']}"
        ]
        origin_parts: list[str] = []
        labels = {"definition": "определения", "free_thought": "свободные выводы"}
        for origin, item in outcomes["by_origin"].items():
            if item["resolved"] >= 2:
                origin_parts.append(
                    f"{labels.get(origin, origin)}: {item['confirmed']}/{item['resolved']}"
                )
        if origin_parts:
            parts.append("; ".join(origin_parts))
        parts.append(f"с опорами: {outcomes['evidence_coverage']:.0%}")
        return ". ".join(parts) + "."

    def _candidate(
        self, text: str, *, channel: str = "", chat_id: str = ""
    ) -> Hypothesis | None:
        pending = [item for item in self._items.values() if item.status == "pending"]
        if not pending:
            return None
        mentioned = [item for item in pending if self._mentioned(item, text)]
        if mentioned:
            return max(mentioned, key=lambda item: item.updated_at)
        # Без явного предмета подходит ровно одна ожидающая гипотеза в этом
        # разговоре. Несколько вопросов + «да» неоднозначны: угадывать нельзя.
        awaiting = [item for item in pending if item.asked_at > 0]
        if channel:
            awaiting = [
                item
                for item in awaiting
                if not item.channel
                or (item.channel == channel and item.chat_id == chat_id)
            ]
        if len(awaiting) != 1:
            return None
        return awaiting[0]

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

    def resolve(
        self,
        text: str,
        learner: ConceptLearner,
        *,
        channel: str = "",
        chat_id: str = "",
    ) -> dict[str, Any]:
        """Принять его ответ на догадку. Молчание/другая тема ничего не меняют."""
        self.load()
        learner.load()
        candidate = self._candidate(text, channel=channel, chat_id=chat_id)
        # Поправка важнее «нет»: человек не просто отверг, а объяснил сам.
        # Явное новое объяснение принимается и если подходящей гипотезы не было.
        from .inner_speech import extract_definitions

        corrections = extract_definitions(str(text or ""))
        if corrections:
            corrected: list[str] = []
            matches_candidate = False
            for subject, definition in corrections:
                if learner.teach(subject, definition, source="user", confidence=0.9):
                    corrected.append(subject)
                key = _stem(_normalize(subject).split()[-1])
                if candidate is not None and key == candidate.key:
                    matches_candidate = True
            if corrected and matches_candidate and candidate is not None:
                # Человек подтвердил новое объяснение, а не исходную догадку.
                # Для обучения критика это отклонение старого вывода с явной
                # поправкой, иначе ошибка превращалась бы в пример успеха.
                candidate.status = "rejected"
                candidate.resolution = "corrected"
                candidate.updated_at = time.time()
                self._record_outcome(candidate)
                self.save()
                return {"status": "corrected", "subjects": corrected}
            if corrected:
                # Это объяснение другой темы, а не ответ на текущую догадку.
                return {"status": "corrected_other", "subjects": corrected}
        if candidate is None:
            return {"status": "none"}
        kind = self._answer_kind(text)
        if not kind:
            return {"status": "none"}
        # «Да» имеет смысл только после её фактического вопроса и в том же
        # разговоре. Явная поправка выше не ограничивается этим правилом.
        if candidate.asked_at <= 0:
            return {"status": "none"}
        if (
            channel
            and candidate.channel
            and (channel != candidate.channel or chat_id != candidate.chat_id)
        ):
            return {"status": "none"}
        candidate.status = kind
        candidate.resolution = kind
        candidate.updated_at = time.time()
        concept = learner.concepts.get(candidate.key)
        if kind == "confirmed":
            # Подтверждена может быть и свободная гипотеза, для которой понятия
            # ещё не было. Только теперь её слова становятся знанием человека.
            learner.teach(
                candidate.subject,
                candidate.statement,
                source="user",
                confidence=0.9,
            )
        elif concept is not None:
            concept.confidence = min(float(concept.confidence), 0.2)
            concept.sources["rejected"] = concept.sources.get("rejected", 0) + 1
            learner.save()
        self._record_outcome(candidate)
        self.save()
        return {"status": kind, "subject": candidate.subject}
