"""Эмоциональное ядро.

Эмоция здесь — не строка в промпте, а состояние: непрерывное ядро PAD
(приятность / активация / доминантность) плюс дискретная метка, которая из него выводится.
У состояния есть инерция, затухание со своими постоянными времени и руминация.
Генеративная модель отвечает только за выражение — за состояние отвечает этот модуль.
"""

from __future__ import annotations

import logging
import math
import random
import sqlite3
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any

log = logging.getLogger(__name__)

STATE_KEY = "emotions:state"

# Метки, которые вообще возможны. Значения — параметры поведения, а не украшение.
EMOTIONS: dict[str, dict[str, Any]] = {
    "спокойно": {"pad": (0.1, 0.0, 0.1), "tau": 120},
    "радость": {"pad": (0.7, 0.5, 0.4), "tau": 90},
    "интерес": {"pad": (0.4, 0.6, 0.1), "tau": 25},
    "облегчение": {"pad": (0.5, -0.2, 0.3), "tau": 30},
    "тепло": {"pad": (0.8, -0.1, 0.0), "tau": 240},
    "тревога": {"pad": (-0.3, 0.6, -0.4), "tau": 720},
    "грусть": {"pad": (-0.7, -0.3, -0.4), "tau": 900},
    "обида": {"pad": (-0.4, 0.1, -0.7), "tau": 100000},
    "злость": {"pad": (-0.6, 0.9, 0.5), "tau": 360},
    "стыд": {"pad": (-0.6, 0.3, -0.7), "tau": 600},
    "раздражение": {"pad": (-0.3, 0.3, 0.2), "tau": 120},
    "скука": {"pad": (-0.1, -0.4, -0.1), "tau": 480},
    "предвкушение": {"pad": (0.3, 0.4, 0.0), "tau": 45},
}


@dataclass
class EmotionState:
    """Текущее состояние. Значения ядра лежат в диапазоне -1..1."""

    pleasure: float = 0.1
    arousal: float = 0.0
    dominance: float = 0.1
    label: str = "спокойно"
    intensity: float = 0.0
    reason: str = ""
    updated_at: float = 0.0
    rumination: str | None = None
    rumination_at: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EmotionState:
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})

    def pad(self) -> tuple[float, float, float]:
        return (self.pleasure, self.arousal, self.dominance)

    def intensity_label(self) -> str:
        if self.intensity < 0.15:
            return "едва заметно"
        if self.intensity < 0.45:
            return "заметно"
        if self.intensity < 0.75:
            return "сильно"
        return "очень сильно"

    def describe(self) -> str:
        """Описание состояния словами — именно оно попадает в промпт."""
        parts = [f"настроение: {self.label} ({self.intensity_label()})"]
        if self.reason:
            parts.append(f"повод: {self.reason}")
        if self.rumination:
            parts.append(f"не отпускает: {self.rumination}")
        return "; ".join(parts)


def _clamp(value: float, low: float = -1.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


class EmotionCore:
    """Все формулы эмоций собраны здесь: их можно крутить в конфиге, а не в коде."""

    def __init__(self, config) -> None:  # noqa: ANN001 - EmotionsConfig
        self.config = config
        self.sigmoid_k = float(config.sigmoid.get("k", 4.0))
        self.sigmoid_s0 = float(config.sigmoid.get("s0", 0.3))
        self.sigmoid_max = float(config.sigmoid.get("i_max", 1.0))
        self.mirroring = float(config.mirroring)
        self.rumination_chance = float(config.rumination_chance)
        self.baseline = config.baseline

    # --- базовая линия ------------------------------------------------------

    def baseline_for_hour(self, hour: int) -> tuple[float, float, float]:
        """Базовая линия не ноль, а «спокойное состояние» — и она зависит от времени суток."""
        p = float(self.baseline.get("pleasure", 0.1))
        a = float(self.baseline.get("arousal", 0.0))
        d = float(self.baseline.get("dominance", 0.1))
        if hour < 6:  # ночь
            a -= 0.25
            d -= 0.05
        elif hour < 11:  # утро
            a += 0.20
            p += 0.05
        elif hour < 17:  # день
            a += 0.10
        elif hour < 23:  # вечер
            a -= 0.05
            p += 0.05
        return _clamp(p), _clamp(a), _clamp(d)

    # --- кинетика -----------------------------------------------------------

    def intensity_for(self, significance: float) -> float:
        """Сиглоид отклика: мелочь почти не трогает, крупное событие — крутая реакция."""
        s = _clamp(significance, 0.0, 1.0)
        return self.sigmoid_max / (1.0 + math.exp(-self.sigmoid_k * (s - self.sigmoid_s0)))

    def tau_for(self, label: str) -> float:
        configured = self.config.decay_tau_minutes.get(label)
        if configured:
            return float(configured)
        return float(EMOTIONS.get(label, {}).get("tau", 120))

    def decay(self, state: EmotionState, now: float) -> EmotionState:
        """Возврат к базовой линии. Обида не затухает сама — для неё tau огромный."""
        elapsed_min = max(0.0, (now - state.updated_at) / 60.0)
        if elapsed_min <= 0:
            return state
        hour = datetime.now().hour
        bp, ba, bd = self.baseline_for_hour(hour)
        tau = self.tau_for(state.label)
        factor = math.exp(-elapsed_min / max(tau, 1.0))

        intensity = state.intensity * factor
        # ядро тянется к базовой линии, но не мгновенно
        state.pleasure = _clamp(bp + (state.pleasure - bp) * factor)
        state.arousal = _clamp(ba + (state.arousal - ba) * factor)
        state.dominance = _clamp(bd + (state.dominance - bd) * factor)
        state.intensity = _clamp(intensity, 0.0, 1.0)
        state.updated_at = now
        if state.intensity < 0.05:
            state.label = "спокойно"
            state.reason = ""
        return state

    def apply_event(
        self,
        state: EmotionState,
        deltas: tuple[float, float, float],
        label: str,
        significance: float,
        reason: str,
        now: float,
    ) -> EmotionState:
        """Событие сдвигает состояние. Малое событие почти не видно — это и делает её живой."""
        state = self.decay(state, now)
        intensity = self.intensity_for(significance)
        dp, da, dd = deltas
        state.pleasure = _clamp(state.pleasure + dp * intensity)
        state.arousal = _clamp(state.arousal + da * intensity)
        state.dominance = _clamp(state.dominance + dd * intensity)

        if intensity >= 0.12:
            state.label = label if label in EMOTIONS else state.label
            state.reason = reason or state.reason
            state.intensity = _clamp(max(state.intensity, intensity))
            state.updated_at = now

        # руминация: сильная эмоция может не отпустить и вернуться позже
        if significance >= 0.6 and random.random() < self.rumination_chance:
            state.rumination = reason or label
            state.rumination_at = now

        return state

    def mirror(
        self, state: EmotionState, user_arousal: float, user_valence: float, now: float
    ) -> EmotionState:
        """Лёгкое заражение: тон собеседника сдвигает её, но она не становится его копией."""
        state = self.decay(state, now)
        state.arousal = _clamp(
            state.arousal + self.mirroring * (user_arousal - state.arousal) * 0.5
        )
        state.pleasure = _clamp(
            state.pleasure + self.mirroring * (user_valence - state.pleasure) * 0.3
        )
        state.updated_at = now
        return state

    def maybe_ruminate(self, state: EmotionState, now: float) -> EmotionState:
        """Если «не отпускает» дозрело — слегка поджигает состояние снова."""
        if not state.rumination or now - state.rumination_at < 3600:
            return state
        state.pleasure = _clamp(state.pleasure - 0.05)
        state.arousal = _clamp(state.arousal + 0.05)
        state.intensity = _clamp(state.intensity + 0.08)
        state.updated_at = now
        return state

    # --- хранение -----------------------------------------------------------

    def load(self, conn: sqlite3.Connection) -> EmotionState:
        """Читает состояние из kv. Значение там — JSON-строка, а не готовый объект."""
        import json

        from ..db.db import get_kv

        raw = get_kv(conn, STATE_KEY)
        if not raw:
            return EmotionState()
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            log.warning("Повреждённое состояние эмоций в kv, начинаю с нуля")
            return EmotionState()
        return EmotionState.from_dict(data) if isinstance(data, dict) else EmotionState()

    def save(self, conn: sqlite3.Connection, state: EmotionState) -> None:
        import json

        from ..db.db import set_kv

        set_kv(conn, STATE_KEY, json.dumps(state.as_dict(), ensure_ascii=False))

    def log(self, conn: sqlite3.Connection, state: EmotionState, context: str = "") -> None:
        """История состояний — по ней рисуется график эмоций в панели."""
        conn.execute(
            "INSERT INTO machine_observations(ts, kind, payload) VALUES (datetime('now'), 'emotion', ?)",
            (
                __import__("json").dumps(
                    {
                        "label": state.label,
                        "intensity": round(state.intensity, 3),
                        "context": context,
                    },
                    ensure_ascii=False,
                ),
            ),
        )


def heuristic_deltas(text: str) -> tuple[tuple[float, float, float], str, float, str]:
    """Грубая эвристика на случай, если модель оценки недоступна.

    Возвращает (дельты, метка, значимость, повод). Это запасной путь, а не основной:
    настоящая оценка делается моделью (emotions/appraisal.py).
    """
    lowered = text.lower()
    greeting = ("привет", "здравствуй", "доброе утро", "добрый день", "добрый вечер", "хай", "прив")
    positive = ("спасибо", "люблю", "круто", "хорошо", "рад", "ура", "смешно")
    negative = ("ненавижу", "бесишь", "отстой", "устал", "плохо", "злюсь", "заткнись", "надоел")
    teasing = ("ха-ха", "лол", "ржу", "шучу")
    if any(word in lowered for word in greeting):
        # приветствие — тёплое, но мелкое событие: состояние не перекрашиваем
        return (0.15, 0.10, 0.05), "спокойно", 0.15, "он поздоровался"
    if any(word in lowered for word in positive):
        return (0.35, 0.25, 0.15), "радость", 0.45, "он сказал что-то приятное"
    if any(word in lowered for word in teasing):
        return (0.25, 0.35, 0.1), "интерес", 0.35, "он пошутил"
    if any(word in lowered for word in negative):
        return (-0.45, 0.4, -0.1), "раздражение", 0.55, "он грубит"
    if len(text.strip()) < 3:
        return (0.0, 0.05, 0.0), "спокойно", 0.1, "почти ничего не сказал"
    return (0.0, 0.1, 0.0), "спокойно", 0.2, "обычная реплика"
