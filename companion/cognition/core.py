"""Когнитивное ядро: состояние, аффект и влияние личности на событие.

Ядро не генерирует текст и не принимает решения за исполнительный контрол. Его
работа проще: принять проверенное событие, обновить внутренние переменные и
сказать, насколько сильнее характер Зеры должен отреагировать на него.
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..db.db import get_kv, set_kv
from ..memory.store import add_fact
from .models import (
    AffectiveState,
    CognitiveReaction,
    CognitiveState,
    PersonalityKernel,
    RelationshipState,
    SalientEvent,
    WorkingMemory,
)

if TYPE_CHECKING:
    from ..config import CognitionConfig

STATE_KEY = "cognition:state"

_HURT_LABELS = frozenset(
    {"обида", "грусть", "тревога", "вина", "стыд", "раздражение", "злость"}
)
_WARM_LABELS = frozenset({"тепло", "нежность", "радость", "благодарность"})


@dataclass(frozen=True)
class _AffectChange:
    dopamine: float = 0.0
    serotonin: float = 0.0
    norepinephrine: float = 0.0
    stress: float = 0.0
    oxytocin: float = 0.0
    energy: float = 0.0
    social_need: float = 0.0
    curiosity: float = 0.0


@dataclass(frozen=True)
class _RelationshipChange:
    trust: float = 0.0
    attachment: float = 0.0
    resentment: float = 0.0
    irritation: float = 0.0
    autonomy: float = 0.0


_AFFECT_CHANGES: dict[str, _AffectChange] = {
    "радость": _AffectChange(dopamine=0.12, norepinephrine=0.06, oxytocin=0.04),
    "благодарность": _AffectChange(
        dopamine=0.06, serotonin=0.04, oxytocin=0.05, social_need=-0.04
    ),
    "тепло": _AffectChange(
        dopamine=0.06, serotonin=0.04, oxytocin=0.08, social_need=-0.05
    ),
    "нежность": _AffectChange(
        dopamine=0.07, serotonin=0.05, oxytocin=0.1, social_need=-0.06
    ),
    "интерес": _AffectChange(dopamine=0.05, norepinephrine=0.03, curiosity=0.07),
    "предвкушение": _AffectChange(dopamine=0.1, norepinephrine=0.05, curiosity=0.05),
    "облегчение": _AffectChange(
        dopamine=0.04, serotonin=0.05, norepinephrine=-0.06, stress=-0.12
    ),
    "злость": _AffectChange(
        dopamine=-0.04, serotonin=-0.06, norepinephrine=0.18, stress=0.14
    ),
    "раздражение": _AffectChange(
        dopamine=-0.02, serotonin=-0.03, norepinephrine=0.07, stress=0.04
    ),
    "обида": _AffectChange(
        dopamine=-0.05, serotonin=-0.07, norepinephrine=0.07, stress=0.1, oxytocin=-0.03
    ),
    "грусть": _AffectChange(
        dopamine=-0.18, serotonin=-0.08, norepinephrine=0.02, stress=0.12, social_need=0.08
    ),
    "тревога": _AffectChange(
        dopamine=-0.06, serotonin=-0.05, norepinephrine=0.14, stress=0.13, social_need=0.05
    ),
    "стыд": _AffectChange(
        dopamine=-0.12, serotonin=-0.08, norepinephrine=0.08, stress=0.11
    ),
    "вина": _AffectChange(
        dopamine=-0.08, serotonin=-0.05, norepinephrine=0.05, stress=0.08
    ),
    "скука": _AffectChange(dopamine=-0.05, curiosity=-0.05, energy=-0.02),
    "усталость": _AffectChange(energy=-0.12, norepinephrine=-0.08),
    "желание": _AffectChange(dopamine=0.1, norepinephrine=0.08, stress=0.03),
    "ревность": _AffectChange(dopamine=0.04, norepinephrine=0.1, stress=0.06),
    "смущение": _AffectChange(dopamine=0.03, norepinephrine=0.07, stress=0.04),
    "удивление": _AffectChange(dopamine=0.04, norepinephrine=0.12, curiosity=0.03),
    "гордость": _AffectChange(dopamine=0.12, serotonin=0.04, norepinephrine=0.04),
    "спокойно": _AffectChange(),
}

_RELATIONSHIP_CHANGES: dict[str, _RelationshipChange] = {
    "радость": _RelationshipChange(trust=0.01, attachment=0.01),
    "благодарность": _RelationshipChange(trust=0.02, attachment=0.01),
    "тепло": _RelationshipChange(trust=0.02, attachment=0.03, resentment=-0.01),
    "нежность": _RelationshipChange(trust=0.02, attachment=0.03, resentment=-0.01),
    "злость": _RelationshipChange(
        trust=-0.05, resentment=0.04, irritation=0.05
    ),
    "раздражение": _RelationshipChange(irritation=0.025),
    "обида": _RelationshipChange(
        trust=-0.03, attachment=-0.01, resentment=0.03
    ),
    "грусть": _RelationshipChange(attachment=0.02, trust=0.01),
    "облегчение": _RelationshipChange(trust=0.02, resentment=-0.04, irritation=-0.02),
}


class CognitiveCore:
    """Постоянное состояние личности, отношений и аффекта."""

    def __init__(self, config: CognitionConfig) -> None:
        self.config = config

    def _default_state(self) -> CognitiveState:
        return CognitiveState(
            personality=PersonalityKernel(
                traits=dict(self.config.personality_traits),
                values=tuple(self.config.personality_values),
                boundaries=tuple(self.config.personality_boundaries),
                goals=tuple(self.config.personality_goals),
            ),
            relationship=RelationshipState(
                **{
                    **self.config.relationship_baseline,
                    "updated_at": 0.0,
                }
            ),
            affect=AffectiveState(
                **{
                    **self.config.affect_baseline,
                    "updated_at": 0.0,
                }
            ),
        )

    def load(self, conn: sqlite3.Connection) -> CognitiveState:
        """Прочитать состояние; повреждённые данные не должны ронять сервис."""
        state = self._default_state()
        raw = get_kv(conn, STATE_KEY)
        if not raw:
            return state
        try:
            saved = CognitiveState.from_dict(json.loads(raw))
        except (TypeError, ValueError, json.JSONDecodeError):
            return state
        # Personality Kernel дополняется конфигом: новый trait не должен исчезать
        # после обновления программы.
        for name, value in self.config.personality_traits.items():
            saved.personality.traits.setdefault(name, float(value))
        if not saved.personality.values:
            saved.personality.values = tuple(self.config.personality_values)
        if not saved.personality.boundaries:
            saved.personality.boundaries = tuple(self.config.personality_boundaries)
        if not saved.personality.goals:
            saved.personality.goals = tuple(self.config.personality_goals)
        return saved

    def save(self, conn: sqlite3.Connection, state: CognitiveState) -> None:
        set_kv(conn, STATE_KEY, json.dumps(state.to_dict(), ensure_ascii=False))

    def context_summary(self, conn: sqlite3.Connection) -> str:
        """Коротко показать модели текущее состояние, не превращая его в характер.

        Это render готового состояния, а не источник личности: модель видит
        последствия опыта, но не получает возможности переписать их фразой.
        """
        state = self.load(conn)
        relationship = state.relationship
        affect = state.affect
        summary = (
            "Отношение к нему сейчас: "
            f"доверие {_level(relationship.trust)}, "
            f"привязанность {_level(relationship.attachment)}, "
            f"раздражение {_level(relationship.irritation)}, "
            f"обида {_level(relationship.resentment)}; "
            "внутри: "
            f"напряжение {_level(affect.stress)}, "
            f"энергия {_level(affect.energy)}, "
            f"потребность в контакте {_level(affect.social_need)}, "
            f"любопытство {_level(affect.curiosity)}."
        )
        active = [
            event
            for event in state.working_memory.events
            if event.activation >= self.config.salience_activation_floor
        ]
        if active:
            top = max(active, key=lambda event: event.activation)
            summary += (
                " Сейчас удерживает внимание: "
                f"{top.summary or top.label} ({_level(top.activation)})."
            )
        if state.working_memory.current_goal:
            summary += f" Текущая цель: {state.working_memory.current_goal}."
        if state.working_memory.unresolved:
            summary += (
                " Не даёт покоя: "
                + "; ".join(state.working_memory.unresolved[:3])
                + "."
            )
        return summary

    def update_curiosity(
        self,
        conn: sqlite3.Connection,
        *,
        pull: float = 0.0,
        answered: int = 0,
        now: float = 0.0,
    ) -> float:
        """Любопытство — её состояние, а не расписание.

        Оно растёт, когда её занимает незакрытый вопрос, и остывает, когда
        вопрос закрыт или ей стало не до него. Никакого внешнего сигнала
        «пора спросить» здесь нет: это внутренний настрой, который модель
        затем либо учтёт, либо проигнорирует.
        """
        state = self.load(conn)
        moment = float(now) or time.time()
        trait = state.personality.trait("curiosity", 0.6)
        target = max(0.0, min(1.0, 0.35 + 0.55 * float(pull) * (0.6 + 0.8 * trait)))
        rate = 0.3
        state.affect.curiosity += (target - state.affect.curiosity) * rate
        if answered:
            state.affect.curiosity = max(
                0.0, state.affect.curiosity - 0.1 * min(3, int(answered))
            )
        state.affect.curiosity = max(0.0, min(1.0, state.affect.curiosity))
        state.updated_at = moment
        self.save(conn, state)
        return state.affect.curiosity

    def set_goal(self, conn: sqlite3.Connection, goal: str) -> None:
        """Поставить одну текущую цель исполнительного контроля."""
        state = self.load(conn)
        state.working_memory.current_goal = str(goal).strip()
        state.updated_at = time.time()
        self.save(conn, state)

    def add_unresolved(self, conn: sqlite3.Connection, item: str) -> None:
        """Оставить нерешённый вопрос в ограниченном рабочем пакете."""
        text = str(item).strip()
        if not text:
            return
        state = self.load(conn)
        unresolved = state.working_memory.unresolved
        if text not in unresolved:
            unresolved.append(text)
            del unresolved[:-self.config.working_memory_capacity]
        state.updated_at = time.time()
        self.save(conn, state)

    def resolve_unresolved(self, conn: sqlite3.Connection, item: str) -> None:
        """Убрать вопрос, который больше не требует внимания."""
        text = str(item).strip()
        state = self.load(conn)
        state.working_memory.unresolved = [
            value for value in state.working_memory.unresolved if value != text
        ]
        state.updated_at = time.time()
        self.save(conn, state)

    def remember_explicit(self, conn: sqlite3.Connection, text: str) -> int:
        """Запомнить то, о чём он прямо попросил, без вызова модели."""
        cleaned = re.sub(
            r"^\s*(?:пожалуйста\s+)?(?:запомни|запомнить|не забудь|не забывай)"
            r"\s*(?:,?\s*(?:что|чтобы)?\s*)?",
            "",
            str(text or ""),
            flags=re.IGNORECASE,
        ).strip(" ,.!;:")
        if len(cleaned) < 3:
            return 0
        return add_fact(
            conn,
            cleaned,
            subject="user",
            confidence=0.95,
            importance=0.85,
            pinned=True,
            source="explicit_request",
        )

    def _decay_affect(
        self, state: AffectiveState, baseline: dict[str, float], now: float
    ) -> None:
        elapsed_min = max(0.0, (now - state.updated_at) / 60.0)
        if elapsed_min <= 0:
            return
        resilience = float(self.config.personality_traits.get("resilience", 0.5))
        for name, tau in self.config.affect_decay_minutes.items():
            if not hasattr(state, name):
                continue
            current = float(getattr(state, name))
            target = float(baseline.get(name, current))
            # Устойчивая личность восстанавливается быстрее; ранимую состояние
            # держит дольше.
            effective_tau = max(1.0, float(tau) * (1.4 - max(0.0, resilience)))
            factor = math.exp(-elapsed_min / effective_tau)
            setattr(state, name, target + (current - target) * factor)
        state.updated_at = now

    def _update_relationship(
        self, state: RelationshipState, label: str, significance: float
    ) -> None:
        change = _RELATIONSHIP_CHANGES.get(label)
        if change is None:
            return
        scale = self.config.relationship_gain * max(0.0, min(1.0, significance))
        state.trust = _clamp(state.trust + change.trust * scale)
        state.attachment = _clamp(state.attachment + change.attachment * scale)
        state.resentment = _clamp(state.resentment + change.resentment * scale)
        state.irritation = _clamp(state.irritation + change.irritation * scale)

    def _personality_factor(
        self, state: CognitiveState, label: str, significance: float
    ) -> float:
        traits = state.personality.traits
        sensitivity = float(traits.get("emotion_sensitivity", 1.0))
        factor = 1.0 + self.config.personality_gain * (sensitivity - 1.0)
        if label in _HURT_LABELS:
            anxiety = float(traits.get("attachment_anxiety", 0.0))
            trust = state.relationship.trust
            resentment = state.relationship.resentment
            factor += 0.25 * anxiety + 0.2 * resentment - 0.1 * (trust - 0.5)
        if label in _WARM_LABELS:
            warmth = float(traits.get("warmth", 0.5))
            factor += 0.08 * (warmth - 0.5)
        # Мелкая реплика не должна превращаться в сильное чувство из-за одного
        # неудачного совпадения: Personality Kernel меняет тон, а не значимость.
        if significance < 0.2:
            factor = 1.0 + (factor - 1.0) * 0.25
        return max(0.55, min(1.6, factor))

    def _decay_working_memory(self, memory: WorkingMemory, now: float) -> None:
        """Ослабить текущую активацию, не меняя долгосрочную значимость."""
        tau = max(1.0, float(self.config.salience_decay_minutes))
        floor = float(self.config.salience_activation_floor)
        for event in memory.events:
            elapsed_min = max(0.0, (now - event.updated_at) / 60.0)
            event.activation *= math.exp(-elapsed_min / tau)
        memory.events = [
            event for event in memory.events if event.activation >= floor
        ]

    def _update_salience(
        self,
        state: CognitiveState,
        *,
        label: str,
        summary: str,
        significance: float,
        now: float,
    ) -> None:
        """Положить событие в рабочую память, если оно этого заслуживает."""
        if significance < self.config.salience_threshold:
            return
        text = " ".join(str(summary).split())[:180]
        event_key = (label, text.casefold())
        target = next(
            (
                event
                for event in state.working_memory.events
                if (event.label, event.summary.casefold()) == event_key
            ),
            None,
        )
        # Долгосрочная значимость и текущая активация не совпадают: сильное
        # событие задевает сильнее, когда Зера уже напряжена или ей любопытно.
        curiosity = state.personality.trait("curiosity", 0.5)
        arousal = state.affect.norepinephrine
        activation = max(
            0.0,
            min(
                1.0,
                significance * (0.8 + 0.2 * arousal) * (0.8 + 0.4 * curiosity),
            ),
        )
        if target is None:
            target = SalientEvent(
                label=label,
                summary=text,
                significance=significance,
                activation=activation,
                created_at=now,
                updated_at=now,
            )
            state.working_memory.events.append(target)
        else:
            target.significance = max(target.significance, significance)
            target.activation = max(target.activation, activation)
            target.updated_at = now
        state.working_memory.events.sort(
            key=lambda event: (
                event.activation,
                event.significance,
                event.updated_at,
            ),
            reverse=True,
        )
        del state.working_memory.events[self.config.working_memory_capacity :]

    def apply_event(
        self,
        conn: sqlite3.Connection,
        *,
        label: str,
        significance: float,
        deltas: tuple[float, float, float],
        summary: str = "",
        now: float | None = None,
    ) -> CognitiveReaction:
        """Обновить состояние и вернуть скорректированную эмоциональную реакцию."""
        moment = time.time() if now is None else float(now)
        state = self.load(conn)
        self._decay_affect(state.affect, self.config.affect_baseline, moment)
        self._decay_working_memory(state.working_memory, moment)
        change = _AFFECT_CHANGES.get(label, _AffectChange())
        gain = self.config.affect_gain
        state.affect.dopamine = _clamp(
            state.affect.dopamine + change.dopamine * gain
        )
        state.affect.serotonin = _clamp(
            state.affect.serotonin + change.serotonin * gain
        )
        state.affect.norepinephrine = _clamp(
            state.affect.norepinephrine + change.norepinephrine * gain
        )
        state.affect.stress = _clamp(state.affect.stress + change.stress * gain)
        state.affect.oxytocin = _clamp(state.affect.oxytocin + change.oxytocin * gain)
        state.affect.energy = _clamp(state.affect.energy + change.energy * gain)
        state.affect.social_need = _clamp(
            state.affect.social_need + change.social_need * gain
        )
        state.affect.curiosity = _clamp(
            state.affect.curiosity + change.curiosity * gain
        )
        state.affect.updated_at = moment

        self._update_relationship(state.relationship, label, significance)
        state.relationship.updated_at = moment

        factor = self._personality_factor(state, label, significance)
        adjusted_significance = max(
            0.0, min(1.0, float(significance) * factor)
        )
        adjusted_deltas = tuple(float(value) * factor for value in deltas)
        traits = state.personality.traits
        if label == "злость":
            assertiveness = float(traits.get("assertiveness", 0.5))
            adjusted_deltas = (
                adjusted_deltas[0],
                adjusted_deltas[1],
                adjusted_deltas[2] + 0.08 * assertiveness,
            )
        if label in _WARM_LABELS:
            warmth = float(traits.get("warmth", 0.5))
            adjusted_deltas = (
                adjusted_deltas[0] + 0.05 * warmth,
                adjusted_deltas[1],
                adjusted_deltas[2],
            )

        self._update_salience(
            state,
            label=label,
            summary=summary,
            significance=adjusted_significance,
            now=moment,
        )
        state.updated_at = moment
        self.save(conn, state)
        return CognitiveReaction(
            significance=adjusted_significance,
            deltas=adjusted_deltas,
        )


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


def _level(value: float) -> str:
    """Перевести внутреннюю шкалу в понятные слова без навязчивых подробностей."""
    if value < 0.2:
        return "низкая"
    if value < 0.45:
        return "слабая"
    if value < 0.7:
        return "умеренная"
    return "высокая"
