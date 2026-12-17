"""Память удачной речи: retrieval её собственных формулировок.

Маленькая речевая модель не обязана каждый раз изобретать выражение заново.
Если похожая мысль уже была выражена удачно, прошлая реплика может служить
примером. Отбираются только реплики с подтверждённой диагностикой
`speech_fidelity`, без предупреждений. Это не готовый текст и не новые факты:
пример показывает способ выражения, а не то, что следует повторить дословно.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .concepts import _tokens
from .speech import SpeechPlan, recent_reports, unsupported_activities


@dataclass(frozen=True)
class SpeechExample:
    """Удачная реплика и состояние, в котором она была произнесена."""

    intent: str
    focus: str
    tone: str
    reply: str
    score: float
    uncertainty: float = 0.0
    ts: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "intent": self.intent,
            "focus": self.focus,
            "tone": self.tone,
            "reply": self.reply,
            "score": self.score,
            "uncertainty": self.uncertainty,
            "ts": self.ts,
        }


def collect_examples(
    conn: Any, *, limit: int = 500, min_score: float = 0.75
) -> list[SpeechExample]:
    """Собрать только удачные реплики, а не весь сырой текст подряд."""
    examples: list[SpeechExample] = []
    for item in recent_reports(conn, limit=limit):
        report = item.get("report") or {}
        plan = item.get("plan") or {}
        reply = " ".join(str(item.get("reply") or "").split()).strip()
        if not reply or float(report.get("score") or 0.0) < min_score:
            continue
        if report.get("warnings"):
            continue
        # Старые записи появились до этого предупреждения. Перепроверяем их
        # исходным планом, а не наследуем прежний «успех» навсегда.
        if unsupported_activities(SpeechPlan.from_dict(plan), reply):
            continue
        examples.append(
            SpeechExample(
                intent=str(plan.get("intent") or "answer"),
                focus=str(plan.get("focus") or ""),
                tone=str(plan.get("tone") or ""),
                reply=reply,
                score=float(report.get("score") or 0.0),
                uncertainty=float(plan.get("uncertainty") or 0.0),
                ts=float(item.get("ts") or 0.0),
            )
        )
    return examples


def _overlap(left: str, right: str) -> float:
    left_words = set(_tokens(left))
    right_words = set(_tokens(right))
    if not left_words or not right_words:
        return 0.0
    return len(left_words & right_words) / max(1, len(left_words))


def _similarity(plan: SpeechPlan, example: SpeechExample) -> float:
    intent = 0.25 if plan.intent == example.intent else 0.0
    focus = 0.5 * _overlap(plan.focus, example.focus)
    tone = 0.1 if plan.tone == example.tone else 0.0
    uncertainty = 0.15 * (1.0 - abs(plan.uncertainty - example.uncertainty))
    return intent + focus + tone + max(0.0, uncertainty)


def retrieve_examples(
    conn: Any,
    plan: SpeechPlan,
    *,
    limit: int = 2,
    min_similarity: float = 0.4,
    quality_model_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Найти похожие удачные выражения из её собственной истории.

    Если обученная модель качества доказала пользу, она участвует в
    reranking. Без неё порядок остаётся прежним — похожесть и давность.
    """
    candidates: list[tuple[float, SpeechExample]] = []
    for example in collect_examples(conn):
        # Прошлое занятие было фактом в старом контексте, но не становится
        # фактом нового разговора только потому, что формулировка похожа.
        if unsupported_activities(plan, example.reply):
            continue
        similarity = _similarity(plan, example)
        if similarity >= min_similarity:
            candidates.append((similarity, example))
    quality = None
    if quality_model_path is not None:
        from .speech_model import SpeechQualityModel, load_metrics

        if load_metrics(quality_model_path).get("improved"):
            candidate_model = SpeechQualityModel.load(quality_model_path)
            if candidate_model.ready:
                quality = candidate_model
    ranked: list[tuple[float, float, SpeechExample, float | None]] = []
    for similarity, example in candidates:
        if quality is None:
            ranking = similarity
            score = None
        else:
            score, _ = quality.predict(plan, example.reply)
            # Похожесть отвечает за уместность, модель — за выразительность.
            ranking = 0.6 * similarity + 0.4 * score
        ranked.append((ranking, similarity, example, score))
    ranked.sort(key=lambda item: (-item[0], -item[2].ts))
    result: list[dict[str, Any]] = []
    for ranking, similarity, example, score in ranked[: max(1, int(limit))]:
        item = {
            **example.to_dict(),
            "similarity": round(similarity, 3),
            "ranking": round(ranking, 3),
        }
        if score is not None:
            item["quality"] = round(score, 3)
        result.append(item)
    return result


def render_examples(examples: list[dict[str, Any]]) -> list[str]:
    """Подготовить короткие примеры для контекста."""
    rendered: list[str] = []
    for item in examples:
        reply = " ".join(str(item.get("reply") or "").split())[:240]
        if reply:
            rendered.append(reply)
    return rendered
