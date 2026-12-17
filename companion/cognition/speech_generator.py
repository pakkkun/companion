"""Базовый носитель речи: retrieval, адаптация и честный fallback.

Это первый генератор без большой LLM. Он не претендует на свободную речь:
сначала ищет её собственную удачную формулировку, затем добавляет нужную
оговорку, а если подходящего опыта нет — говорит коротко и честно. Кандидаты
оцениваются моделью качества, если она прошла гейт, иначе эвристикой.

По умолчанию генератор работает в shadow mode: его варианты записываются в
журнал, но не заменяют ответ основного диалогового пути.
"""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .speech import SpeechPlan, evaluate
from .speech_memory import retrieve_examples
from .speech_model import SpeechQualityModel, load_metrics

CANDIDATE_KIND = "speech_candidate"
_HEDGES = (
    "может",
    "кажется",
    "похоже",
    "возможно",
    "не уверен",
    "не знаю",
)


@dataclass(frozen=True)
class SpeechCandidate:
    """Один вариант реплики и происхождение этого варианта."""

    text: str
    source: str
    quality: float
    similarity: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "source": self.source,
            "quality": round(self.quality, 3),
            "similarity": round(self.similarity, 3),
        }


def _fallback(plan: SpeechPlan) -> str:
    """Не выдумывать сложную мысль, если её носитель пока не выучен."""
    if plan.intent == "ask":
        return "Можно уточнить, что ты имеешь в виду?"
    if plan.uncertainty >= 0.4:
        return "Я пока не уверена, как это понять. Можно уточнишь?"
    if plan.focus:
        return "Мне важно понять, что ты имеешь в виду."
    return "Я слушаю."


def _hedged(text: str, plan: SpeechPlan) -> str:
    """Добавить оговорку, если опыт говорит увереннее, чем следует."""
    cleaned = " ".join(str(text or "").split()).strip()
    if plan.uncertainty < 0.4 or not cleaned:
        return cleaned
    if any(hedge in cleaned.casefold() for hedge in _HEDGES):
        return cleaned
    return f"Кажется, {cleaned[0].casefold()}{cleaned[1:]}"


class BasicSpeechGenerator:
    """Генератор кандидатов на её собственном опыте."""

    def __init__(
        self, conn: sqlite3.Connection, quality_model_path: Path | None = None
    ) -> None:
        self.conn = conn
        self.quality_model_path = quality_model_path
        self._quality: SpeechQualityModel | None = None
        self._quality_loaded = False

    def _load_quality(self) -> SpeechQualityModel | None:
        if self._quality_loaded:
            return self._quality
        self._quality_loaded = True
        if self.quality_model_path is None:
            return None
        if not load_metrics(self.quality_model_path).get("improved"):
            return None
        model = SpeechQualityModel.load(self.quality_model_path)
        self._quality = model if model.ready else None
        return self._quality

    def _score(self, plan: SpeechPlan, text: str) -> float:
        model = self._load_quality()
        if model is not None:
            prediction = model.predict(plan, text)[0]
            diagnostics = evaluate(plan, text)
            # Обученная оценка не отменяет проверяемый фактический запрет.
            if diagnostics.unsupported_activity:
                return min(prediction, diagnostics.score)
            return prediction
        return evaluate(plan, text).score

    def generate(self, plan: SpeechPlan, *, limit: int = 3) -> list[SpeechCandidate]:
        """Создать варианты, не выдавая их за окончательный ответ."""
        if plan.intent == "silent":
            return []
        candidates: list[SpeechCandidate] = []
        for example in retrieve_examples(
            self.conn,
            plan,
            limit=max(1, int(limit)),
            quality_model_path=self.quality_model_path,
        ):
            text = _hedged(str(example.get("reply") or ""), plan)
            if not text:
                continue
            candidates.append(
                SpeechCandidate(
                    text=text,
                    source="retrieval",
                    quality=self._score(plan, text),
                    similarity=float(example.get("similarity") or 0.0),
                )
            )
        fallback = _fallback(plan)
        candidates.append(
            SpeechCandidate(
                text=fallback,
                source="fallback",
                quality=self._score(plan, fallback),
            )
        )
        unique: dict[str, SpeechCandidate] = {}
        for candidate in candidates:
            key = candidate.text.casefold()
            if key not in unique or candidate.quality > unique[key].quality:
                unique[key] = candidate
        ordered = sorted(
            unique.values(), key=lambda item: (-item.quality, -item.similarity)
        )
        return ordered[: max(1, int(limit))]


def evaluate_shadow(
    plan: SpeechPlan,
    candidates: list[SpeechCandidate],
    actual_reply: str,
) -> dict[str, Any]:
    """Сравнить первого кандидата и реальный ответ одной диагностикой.

    Это не независимый человеческий исход и не разрешение заменить основной
    генератор. Ценность записи — в парности: оба текста оценены на одном плане.
    """
    if not candidates or not actual_reply.strip():
        return {}
    candidate = candidates[0]
    candidate_report = evaluate(plan, candidate.text)
    actual_report = evaluate(plan, actual_reply)
    return {
        "basis": "same_plan_fidelity",
        "candidate_source": candidate.source,
        "candidate_predicted_quality": round(candidate.quality, 3),
        "candidate_fidelity": candidate_report.score,
        "actual_fidelity": actual_report.score,
        "delta": round(candidate_report.score - actual_report.score, 3),
        "candidate_warnings": list(candidate_report.warnings),
        "actual_warnings": list(actual_report.warnings),
        "promotion_allowed": False,
    }


def shadow_metrics(conn: sqlite3.Connection, *, limit: int = 5000) -> dict[str, Any]:
    """Свести парные наблюдения, не превращая их в доказательство качества."""
    rows = conn.execute(
        "SELECT payload FROM machine_observations WHERE kind = ? "
        "ORDER BY id DESC LIMIT ?",
        (CANDIDATE_KIND, max(1, int(limit))),
    ).fetchall()
    deltas: list[float] = []
    for row in rows:
        try:
            payload = json.loads(row["payload"])
            evaluation = payload["shadow_evaluation"]
            if evaluation.get("basis") != "same_plan_fidelity":
                continue
            deltas.append(float(evaluation["delta"]))
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            continue
    return {
        "comparisons": len(deltas),
        "candidate_wins": sum(delta > 0.0 for delta in deltas),
        "candidate_losses": sum(delta < 0.0 for delta in deltas),
        "ties": sum(delta == 0.0 for delta in deltas),
        "mean_delta": round(sum(deltas) / len(deltas), 4) if deltas else 0.0,
        "diagnostic_only": True,
    }


def _same_text(left: str, right: str) -> bool:
    return " ".join(left.casefold().split()) == " ".join(right.casefold().split())


def _outcomes_by_decision(
    conn: sqlite3.Connection, limit: int
) -> dict[int, list[dict[str, Any]]]:
    from .verification import VerificationLoop

    outcomes: dict[int, list[dict[str, Any]]] = {}
    for item in VerificationLoop(conn).resolved(limit=max(1, int(limit))):
        decision_id = int(item.get("asked_decision_id") or 0)
        if decision_id > 0 and item.get("status") in {"confirmed", "rejected"}:
            outcomes.setdefault(decision_id, []).append(item)
    return outcomes


def _verified_outcome(
    outcomes: dict[int, list[dict[str, Any]]],
    decision_id: int,
    candidate_payload: dict[str, Any],
    decision: dict[str, Any],
    candidate_text: str,
) -> dict[str, Any] | None:
    matched = outcomes.get(decision_id) or []
    if len(matched) != 1:
        return None
    outcome = matched[0]
    if not _same_text(candidate_text, str(outcome.get("question") or "")):
        return None
    contexts = (candidate_payload, decision, outcome)
    if any(
        item.get("channel") != outcome.get("channel")
        or item.get("chat_id") != outcome.get("chat_id")
        for item in contexts
    ):
        return None
    return outcome


def verified_shadow_metrics(
    conn: sqlite3.Connection, *, limit: int = 5000
) -> dict[str, Any]:
    """Человеческие исходы только для действительно сказанного кандидата.

    Никакой контрфактической метки: кандидат обязан дословно совпасть и с
    финальным ответом, и с вопросом, на который человек потом ответил.
    """
    outcomes = _outcomes_by_decision(conn, limit)
    rows = conn.execute(
        "SELECT c.payload, d.payload FROM machine_observations c "
        "JOIN machine_observations d ON d.id = json_extract(c.payload, '$.decision_id') "
        "AND d.kind = 'decision' WHERE c.kind = ? ORDER BY c.id DESC LIMIT ?",
        (CANDIDATE_KIND, max(1, int(limit))),
    ).fetchall()
    result: dict[str, Any] = {
        "shadow_turns": 0,
        "exact_delivered": 0,
        "verified": 0,
        "confirmed": 0,
        "rejected": 0,
        "corrected": 0,
        "coverage": 0.0,
        "confirmed_fidelity": None,
        "rejected_fidelity": None,
        "selection": "exact_delivered_binary_questions",
        "promotion_allowed": False,
    }
    confirmed_scores: list[float] = []
    rejected_scores: list[float] = []
    for row in rows:
        try:
            candidate_payload = json.loads(row[0])
            decision = json.loads(row[1])
            evaluation = candidate_payload["shadow_evaluation"]
            if evaluation.get("basis") != "same_plan_fidelity":
                continue
            candidate = candidate_payload["candidates"][0]
            candidate_text = str(candidate["text"])
            decision_id = int(candidate_payload["decision_id"])
        except (IndexError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            continue
        result["shadow_turns"] += 1
        if not _same_text(candidate_text, str(decision.get("reply") or "")):
            continue
        result["exact_delivered"] += 1
        outcome = _verified_outcome(
            outcomes, decision_id, candidate_payload, decision, candidate_text
        )
        if outcome is None:
            continue
        result["verified"] += 1
        fidelity = float(evaluation.get("candidate_fidelity") or 0.0)
        if outcome.get("status") == "confirmed":
            result["confirmed"] += 1
            confirmed_scores.append(fidelity)
        else:
            result["rejected"] += 1
            rejected_scores.append(fidelity)
        if outcome.get("resolution") == "corrected":
            result["corrected"] += 1
    if result["exact_delivered"]:
        result["coverage"] = round(result["verified"] / result["exact_delivered"], 4)
    if confirmed_scores:
        result["confirmed_fidelity"] = round(
            sum(confirmed_scores) / len(confirmed_scores), 4
        )
    if rejected_scores:
        result["rejected_fidelity"] = round(
            sum(rejected_scores) / len(rejected_scores), 4
        )
    return result


def log_generation(
    conn: sqlite3.Connection,
    *,
    plan: SpeechPlan,
    candidates: list[SpeechCandidate],
    channel: str = "",
    chat_id: str = "",
    actual_reply: str = "",
    decision_id: int = 0,
) -> None:
    """Сохранить shadow-кандидатов и, если есть, парную диагностику."""
    payload = {
        "channel": channel,
        "chat_id": chat_id,
        "plan": plan.to_dict(),
        "candidates": [candidate.to_dict() for candidate in candidates],
        "mode": "shadow",
        "decision_id": max(0, int(decision_id)),
        "ts": time.time(),
    }
    evaluation = evaluate_shadow(plan, candidates, actual_reply)
    if evaluation:
        payload["shadow_evaluation"] = evaluation
    conn.execute(
        "INSERT INTO machine_observations(ts, kind, payload) "
        "VALUES (datetime('now'), ?, ?)",
        (CANDIDATE_KIND, json.dumps(payload, ensure_ascii=False)),
    )
