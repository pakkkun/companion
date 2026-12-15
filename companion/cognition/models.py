"""Постоянные состояния когнитивного ядра.

Личность, отношения и аффект — разные вещи. Личность меняется медленно и задаёт
веса решений, отношения меняются от совместного опыта, аффект — быстрая
физиология события. Смешивать их в одном PAD-числе нельзя: иначе обида, доверие
и настроение начинают заменять друг друга.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


@dataclass
class PersonalityKernel:
    """Устойчивая основа выбора решений.

    Это не текст личности: значения и правила используются кодом. Промпт может
    кратко показать их модели, но не является их источником.
    """

    traits: dict[str, float] = field(default_factory=dict)
    values: tuple[str, ...] = ()
    boundaries: tuple[str, ...] = ()
    goals: tuple[str, ...] = ()

    def trait(self, name: str, default: float = 0.5) -> float:
        return float(self.traits.get(name, default))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PersonalityKernel:
        return cls(
            traits={
                str(name): max(0.0, min(4.0, float(value)))
                for name, value in (data.get("traits") or {}).items()
            },
            values=tuple(str(value) for value in (data.get("values") or ())),
            boundaries=tuple(str(value) for value in (data.get("boundaries") or ())),
            goals=tuple(str(value) for value in (data.get("goals") or ())),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "traits": dict(self.traits),
            "values": list(self.values),
            "boundaries": list(self.boundaries),
            "goals": list(self.goals),
        }


@dataclass
class RelationshipState:
    """Отношение — результат опыта, а не заранее выданная преданность."""

    trust: float = 0.55
    attachment: float = 0.35
    resentment: float = 0.0
    irritation: float = 0.0
    autonomy: float = 0.7
    updated_at: float = 0.0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RelationshipState:
        return cls(
            trust=_clamp(data.get("trust", 0.55)),
            attachment=_clamp(data.get("attachment", 0.35)),
            resentment=_clamp(data.get("resentment", 0.0)),
            irritation=_clamp(data.get("irritation", 0.0)),
            autonomy=_clamp(data.get("autonomy", 0.7)),
            updated_at=float(data.get("updated_at", 0.0) or 0.0),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AffectiveState:
    """Функциональные аналоги нейромедиаторов и внутренних потребностей.

    Это не попытка воспроизвести биохимию мозга. Каждая переменная нужна как
    отдельный канал управления: быстрый стресс, медленное настроение,
    привязанность, энергия и интерес ведут себя по-разному.
    """

    dopamine: float = 0.5
    serotonin: float = 0.5
    norepinephrine: float = 0.5
    stress: float = 0.0
    oxytocin: float = 0.5
    energy: float = 0.7
    social_need: float = 0.35
    curiosity: float = 0.6
    updated_at: float = 0.0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AffectiveState:
        defaults = cls()
        return cls(
            dopamine=_clamp(data.get("dopamine", defaults.dopamine)),
            serotonin=_clamp(data.get("serotonin", defaults.serotonin)),
            norepinephrine=_clamp(
                data.get("norepinephrine", defaults.norepinephrine)
            ),
            stress=_clamp(data.get("stress", defaults.stress)),
            oxytocin=_clamp(data.get("oxytocin", defaults.oxytocin)),
            energy=_clamp(data.get("energy", defaults.energy)),
            social_need=_clamp(data.get("social_need", defaults.social_need)),
            curiosity=_clamp(data.get("curiosity", defaults.curiosity)),
            updated_at=float(data.get("updated_at", 0.0) or 0.0),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SalientEvent:
    """Событие, которое сейчас удерживает часть внимания."""

    label: str
    summary: str
    significance: float
    activation: float
    created_at: float = 0.0
    updated_at: float = 0.0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SalientEvent:
        return cls(
            label=str(data.get("label") or ""),
            summary=str(data.get("summary") or ""),
            significance=max(0.0, min(1.0, float(data.get("significance", 0.0) or 0.0))),
            activation=max(0.0, min(1.0, float(data.get("activation", 0.0) or 0.0))),
            created_at=float(data.get("created_at", 0.0) or 0.0),
            updated_at=float(data.get("updated_at", 0.0) or 0.0),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class WorkingMemory:
    """Ограниченный пакет того, что доступно сознанию прямо сейчас."""

    events: list[SalientEvent] = field(default_factory=list)
    current_goal: str = ""
    unresolved: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WorkingMemory:
        return cls(
            events=[
                SalientEvent.from_dict(item)
                for item in (data.get("events") or ())
                if isinstance(item, dict)
            ],
            current_goal=str(data.get("current_goal") or ""),
            unresolved=[str(item) for item in (data.get("unresolved") or ())],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "events": [event.to_dict() for event in self.events],
            "current_goal": self.current_goal,
            "unresolved": list(self.unresolved),
        }


@dataclass
class CognitiveState:
    """Полное постоянное состояние когнитивного ядра."""

    personality: PersonalityKernel = field(default_factory=PersonalityKernel)
    relationship: RelationshipState = field(default_factory=RelationshipState)
    affect: AffectiveState = field(default_factory=AffectiveState)
    working_memory: WorkingMemory = field(default_factory=WorkingMemory)
    updated_at: float = 0.0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CognitiveState:
        return cls(
            personality=PersonalityKernel.from_dict(data.get("personality") or {}),
            relationship=RelationshipState.from_dict(data.get("relationship") or {}),
            affect=AffectiveState.from_dict(data.get("affect") or {}),
            working_memory=WorkingMemory.from_dict(data.get("working_memory") or {}),
            updated_at=float(data.get("updated_at", 0.0) or 0.0),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "personality": self.personality.to_dict(),
            "relationship": self.relationship.to_dict(),
            "affect": self.affect.to_dict(),
            "working_memory": self.working_memory.to_dict(),
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True)
class CognitiveReaction:
    """Результат обработки события когнитивным ядром."""

    significance: float
    deltas: tuple[float, float, float]
    source: str = "cognitive"
