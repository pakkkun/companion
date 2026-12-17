"""Независимые от движка контракты тела, наблюдений и действий.

Среда сообщает только то, что доступно телу. Скрытые свойства объектов можно
узнать через наблюдение и взаимодействие, а не прочитать из её внутреннего state.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class Vec3:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0

    def __add__(self, other: Vec3) -> Vec3:
        return Vec3(self.x + other.x, self.y + other.y, self.z + other.z)

    def __sub__(self, other: Vec3) -> Vec3:
        return Vec3(self.x - other.x, self.y - other.y, self.z - other.z)

    def scaled(self, factor: float) -> Vec3:
        return Vec3(self.x * factor, self.y * factor, self.z * factor)

    @property
    def length(self) -> float:
        return math.sqrt(self.x * self.x + self.y * self.y + self.z * self.z)

    def distance(self, other: Vec3) -> float:
        return (self - other).length

    def limited(self, maximum: float = 1.0) -> Vec3:
        length = self.length
        if length <= maximum or length <= 1e-12:
            return self
        return self.scaled(maximum / length)


@dataclass(frozen=True)
class VisibleEntity:
    entity_id: str
    kind: str
    relative: Vec3
    distance: float


@dataclass(frozen=True)
class AuditoryCue:
    entity_id: str
    kind: str
    relative: Vec3
    loudness: float


@dataclass(frozen=True)
class Observation:
    world_id: str
    episode_id: str
    tick: int
    sim_time: float
    position: Vec3
    velocity: Vec3
    heading: float
    energy: float
    health: float
    held_entity_id: str = ""
    visible: tuple[VisibleEntity, ...] = ()
    sounds: tuple[AuditoryCue, ...] = ()
    contacts: tuple[str, ...] = ()
    # Отсутствующий канал не заполняется выдуманными ощущениями.
    unavailable: tuple[str, ...] = ("smell", "taste")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BodyAction:
    verb: str
    direction: Vec3 = field(default_factory=Vec3)
    entity_id: str = ""
    amount: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class WorldEvent:
    kind: str
    detail: str = ""
    entity_id: str = ""
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class StepResult:
    observation: Observation
    accepted: bool
    reason: str = ""
    events: tuple[WorldEvent, ...] = ()


class EmbodiedWorld(Protocol):
    """Минимальный интерфейс, который сможет реализовать и MuJoCo-адаптер."""

    def reset(self, *, seed: int = 0, episode_id: str = "episode-0") -> Observation: ...

    def observe(self) -> Observation: ...

    def step(self, action: BodyAction) -> StepResult: ...

    def snapshot(self) -> dict[str, object]: ...

    def restore(self, snapshot: dict[str, object]) -> None: ...
