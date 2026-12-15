"""Оценка события: что произошло и что это значит для неё.

Отдельный маленький вызов модели со строгой JSON-схемой. Если модель недоступна или
вернула мусор — берётся эвристика, чтобы диалог не вставал.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..cognition.fast import FastAppraiser
from ..config import load_limits
from ..empathy import PERSON_LABELS, detect_his_state
from ..text import clamp
from .core import EMOTIONS, heuristic_deltas

if TYPE_CHECKING:
    from ..cognition.learned import LearnedAppraiser
    from ..llm.router import Router

log = logging.getLogger(__name__)

APPRAISAL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "event": {
            "type": "string",
            "description": "тип события: приветствие, комплимент, критика, шутка, просьба, признание, конфликт, обычное",
        },
        "significance": {"type": "number", "description": "насколько это важно для неё, 0..1"},
        "emotion": {"type": "string", "description": f"одна из меток: {', '.join(EMOTIONS)}"},
        "intensity_hint": {"type": "number", "description": "сила эмоции 0..1"},
        "valence": {"type": "number", "description": "-1..1, pleasant or not"},
        "arousal": {"type": "number", "description": "-1..1, calm or excited"},
        "dominance": {"type": "number", "description": "-1..1, feeling in control"},
        "reason": {
            "type": "string",
            "description": (
                "повод короткой фразой, до 8 слов, по-человечески: что именно "
                "произошло. Не разбор и не анализ, а короткая заметка"
            ),
        },
        "rumination": {
            "type": "string",
            "description": (
                "что именно не отпускает: фраза до 6 слов. Если ничего не "
                "не отпускает — пустая строка"
            ),
        },
        "his_emotion": {
            "type": "string",
            "description": f"что чувствует он, а не компаньон: {', '.join(PERSON_LABELS)}",
        },
        "his_intensity": {"type": "number", "description": "насколько это заметно у него, 0..1"},
    },
    "required": [
        "event",
        "significance",
        "emotion",
        "intensity_hint",
        "valence",
        "arousal",
        "dominance",
        "reason",
    ],
}
_AROUSAL_WORDS = ("!", "?", "wow", "ого", "бля", "круто", "ура")
_LATENCY_HINTS = ("думаю", "секунду", "щас")

# События, которые ничего не меняют: обычная реплика, просьба, приветствие.
# Модель их часто оценивает высоко («интерес, заметно»), а человек на «найди
# что-нибудь» не замирает. Значимость такой реплики ограничена сверху.
_ROUTINE_EVENTS = ("обычн", "просьб", "запрос", "рутин", "приветств", "нейтраль")
_ROUTINE_SIGNIFICANCE = 0.3


def _cap_routine(event: Any, significance: float) -> float:
    """Обычная реплика не должна поднимать состояние сильнее, чем она того стоит."""
    name = str(event or "").strip().lower()
    if any(word in name for word in _ROUTINE_EVENTS):
        return min(significance, _ROUTINE_SIGNIFICANCE)
    return significance


@dataclass
class Appraisal:
    deltas: tuple[float, float, float]
    label: str
    significance: float
    reason: str
    source: str  # learned | fast | model | heuristic
    user_arousal: float = 0.0
    user_valence: float = 0.0
    his_label: str = ""
    his_intensity: float = 0.0
    # Короткая фраза «что не отпускает». Отдельно от повода: повод живёт один
    # ход, а неотступная мысль — это то, к чему она возвращается.
    rumination: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "deltas": list(self.deltas),
            "label": self.label,
            "significance": self.significance,
            "reason": self.reason,
            "source": self.source,
            "his_label": self.his_label,
            "his_intensity": self.his_intensity,
            "rumination": self.rumination,
        }


def _user_signal(text: str) -> tuple[float, float]:
    """Грубая оценка тона собеседника: нужна для заражения состояния."""
    arousal = 0.0
    if text.count("!") >= 2 or text.isupper():
        arousal += 0.4
    if any(word in text.lower() for word in _AROUSAL_WORDS):
        arousal += 0.3
    if len(text) > 400:
        arousal += 0.2
    if any(word in text.lower() for word in _LATENCY_HINTS):
        arousal -= 0.2
    valence = 0.0
    if ")" in text or "🙂" in text:
        valence += 0.2
    if ":(" in text or "😞" in text:
        valence -= 0.2
    return max(-1.0, min(1.0, arousal)), max(-1.0, min(1.0, valence))


class Appraiser:
    """Оценивает реплику пользователя. Модель — основной путь, эвристика — запасной."""

    def __init__(
        self,
        router: Router,
        fast: FastAppraiser | None = None,
        learned: LearnedAppraiser | None = None,
    ) -> None:
        self.router = router
        self.fast = fast
        self.learned = learned

    async def evaluate(
        self, user_text: str, *, context: str = "", state_hint: str = "", use_model: bool = True
    ) -> Appraisal:
        user_arousal, user_valence = _user_signal(user_text)
        # Сначала обученная локальная модель: она понимает формулировку, а не
        # только знакомое слово. Keyword-правила остаются запасным слоем на
        # случай, если артефакта ещё нет или энкодер недоступен.
        for model, source in ((self.learned, "learned"), (self.fast, "fast")):
            if model is None:
                continue
            event = model.evaluate(user_text)
            if event is not None:
                his_label, his_intensity = detect_his_state(user_text)
                return Appraisal(
                    deltas=event.deltas,
                    label=event.label,
                    significance=event.significance,
                    reason=event.reason,
                    source=source,
                    user_arousal=user_arousal,
                    user_valence=user_valence,
                    his_label=his_label,
                    his_intensity=his_intensity,
                )
        if not use_model:
            return self._heuristic(user_text, user_arousal, user_valence, "модель занята")
        prompt = (
            "Оцени реплику собеседника с точки зрения ИИ-компаньона, которая с ним общается.\n"
            f"Контекст: {context or 'обычный разговор'}\n"
            f"Состояние компаньона сейчас: {state_hint or 'спокойно'}\n"
            f"Реплика: {user_text}\n"
            "Повод — обязательное поле: коротко, до 8 слов, о том, что он сказал "
            "или сделал сейчас. Прошлый повод из состояния не повторяй и не "
            "переписывай: он про старое событие. Пустым повод не оставляй.\n"
            "Значимость — насколько это меняет её саму, а насколько это просто реплика:\n"
            "  0.1–0.2 — обычная реплика, приветствие, просьба сделать что-то, "
            "вопрос по делу; 0.3–0.5 — приятное или слегка задевающее; "
            "0.6–0.8 — личное, важное, конфликт; 0.9 — только прямое признание "
            "или резкая грубость.\n"
            "Просьба «найди», «нарисуй», «открой», «прочитай» — это НЕ событие: "
            "значимость 0.15, метка «спокойно» или «интерес». Интерес — это когда "
            "ей правда любопытно, а не потому что он попросил.\n"
            "Метки различай, они не взаимозаменяемы:\n"
            "  злость — он сорвал злость: грубость, крик, обвинение, наезд;\n"
            "  обида — он был неправ и не заметил, или не ответил на важное для неё;\n"
            "  раздражение — отписка, «ага», мелкое неудобство;\n"
            "  грусть — потеря: умерло, уехал, расстались, плохая новость. Его "
            "потеря — это и её грусть, она переживает его вместе с ним;\n"
            "  стыд — она сама понимает, что ошиблась или сказала лишнее;\n"
            "  тревога — он долго молчит или что-то тревожно и непонятно;\n"
            "  скука — скучно; тепло — он тёплый; радость — хорошее; "
            "предвкушение — ждёт чего-то; облегчение — отпустило.\n"
            "Ближе всего к отношениям — выбирай и их:\n"
            "  нежность — он ласков, и она смягчается; желание — её тянет к нему, "
            "в том числе телесно; ревность — рядом что-то или кто-то другой;\n"
            "  благодарность — он сделал для неё; удивление — неожиданно; "
            "смущение — неловко, стыдно за что-то своё; вина — она поняла, что "
            "обидела или соврала; гордость — она справилась и знает это; "
            "усталость — силы или терпения на исходе.\n"
            "Если сомневаешься — бери ближайшую из базовых, а не новую. "
            "Если ничего не изменилось — «спокойно»."
        )
        try:
            data = await self.router.structured(
                "appraisal",
                [
                    {
                        "role": "system",
                        "content": "Ты оцениваешь события для ИИ-компаньона. Отвечай по-русски.",
                    },
                    {"role": "user", "content": prompt},
                ],
                APPRAISAL_SCHEMA,
            )
            label = str(data.get("emotion", "спокойно"))
            if label not in EMOTIONS:
                label = "спокойно"
            deltas = (
                _num(data.get("valence")),
                _num(data.get("arousal")),
                _num(data.get("dominance")),
            )
            significance = max(0.0, min(1.0, _num(data.get("significance"), 0.3)))
            significance = _cap_routine(data.get("event"), significance)
            # «Повод» показывается в чате целиком: обрезанная фраза читается
            # как поломка, а не как объяснение. Но он должен быть коротким:
            # длинный разбор она потом проговаривала снова и снова.
            reason = clamp(str(data.get("reason", "")), load_limits().emotion_reason)
            if not reason.strip():
                # Обязательное поле иногда приходит пустым — особенно когда в
                # состоянии уже назван повод. Лучше повод из его слов, чем
                # старый и уже неверный.
                reason = clamp(heuristic_deltas(user_text)[3], load_limits().emotion_reason)
            # Что не отпускает: своя короткая фраза, иначе повод.
            rumination = clamp(str(data.get("rumination", "")), 80).strip()
            # Что чувствует он, а не компаньон: если модель промолчала, читаем сами.
            his_label = str(data.get("his_emotion", "")).strip()
            if his_label not in PERSON_LABELS:
                his_label = ""
            his_intensity = max(0.0, min(1.0, _num(data.get("his_intensity"), 0.0)))
            if not his_label:
                his_label, his_intensity = detect_his_state(user_text)
            elif his_intensity < 0.15:
                # Метку назвала, а силу — нет: оцениваем сами, иначе в промпт
                # уйдёт «чуть-чуть грустно» вместо «ему тяжело».
                guess_label, guess_intensity = detect_his_state(user_text)
                his_intensity = guess_intensity if guess_label == his_label else 0.4
            return Appraisal(
                deltas=deltas,
                label=label,
                significance=significance,
                reason=reason,
                source="model",
                user_arousal=user_arousal,
                user_valence=user_valence,
                his_label=his_label,
                his_intensity=his_intensity,
                rumination=rumination,
            )
        except Exception as exc:  # noqa: BLE001 - диалог не должен падать из-за оценки
            log.info("Оценка через модель не удалась (%s), беру эвристику", type(exc).__name__)
            return self._heuristic(user_text, user_arousal, user_valence)

    def _heuristic(
        self, user_text: str, user_arousal: float, user_valence: float, note: str = ""
    ) -> Appraisal:
        """Оценка без модели: по словам и знакам препинания.

        Хуже по нюансам, но честная: эмоция всё равно меняется по-настоящему,
        просто грубее. И она не стоит лишних сорока секунд ожидания.
        """
        deltas, label, significance, reason = heuristic_deltas(user_text)
        his_label, his_intensity = detect_his_state(user_text)
        return Appraisal(
            deltas=deltas,
            label=label,
            significance=significance,
            reason=f"{reason} ({note})" if note else reason,
            source="heuristic",
            user_arousal=user_arousal,
            user_valence=user_valence,
            his_label=his_label,
            his_intensity=his_intensity,
        )


def _num(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


_PUNCT = re.compile(r"[^\w\sёЁ-Яа-я]", re.UNICODE)


def estimate_user_arousal(text: str) -> float:
    """Отдельная мелкая эвристика — используется панелью и латентностью."""
    return _user_signal(text)[0]


def strip_noise(text: str) -> str:
    return _PUNCT.sub(" ", text).strip()
