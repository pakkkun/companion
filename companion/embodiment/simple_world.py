"""Маленький детерминированный 3D-мир без LLM и графических зависимостей.

Это не физический движок, а проверяемая среда причинности: координаты трёхмерны,
тело движется по плоскости, объекты имеют скрытые до взаимодействия свойства.
Позже тот же контракт сможет реализовать MuJoCo без смены когнитивного ядра.
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, replace

from .contracts import (
    AuditoryCue,
    BodyAction,
    Observation,
    StepResult,
    Vec3,
    VisibleEntity,
    WorldEvent,
)

_WORLD_ID = "simple-3d-v1"
_INTERACTION_RANGE = 1.6
_CONTACT_RANGE = 0.65
_VISION_RANGE = 7.0
_HEARING_RANGE = 10.0
_FOV_RADIANS = math.radians(110.0)
_MOVE_DISTANCE = 0.75
_BODY_STRENGTH = 2.0
_BASAL_ENERGY_COST = 0.004


@dataclass(frozen=True)
class ObjectSpec:
    """Полное описание для конструктора мира, не для сенсоров агента."""

    entity_id: str
    signature: str
    position: Vec3
    mass: float = 1.0
    edible: bool = False
    fragile: bool = False
    hazard: float = 0.0
    audible: bool = False
    active: bool = True


@dataclass(frozen=True)
class _Body:
    position: Vec3
    velocity: Vec3
    heading: float
    energy: float = 1.0
    health: float = 1.0
    held_entity_id: str = ""


def _default_objects() -> tuple[ObjectSpec, ...]:
    return (
        ObjectSpec("entity-a", "cyan_prism", Vec3(2.0, 0.0), mass=0.2, edible=True),
        ObjectSpec("entity-b", "gray_prism", Vec3(-2.0, 1.0), mass=1.0),
        ObjectSpec("entity-c", "violet_prism", Vec3(0.0, -3.0), mass=8.0),
        ObjectSpec("entity-d", "amber_plane", Vec3(3.0, 3.0), hazard=0.2),
        ObjectSpec("entity-e", "glass_prism", Vec3(2.0, 1.0), mass=0.5, fragile=True),
        ObjectSpec("entity-f", "pulse_signature", Vec3(0.0, 4.0), audible=True),
    )


class SimpleWorld:
    """Фиксированный шаг времени и локальный seed: опыт воспроизводим."""

    def __init__(self, objects: tuple[ObjectSpec, ...] | None = None) -> None:
        self._specs = objects or _default_objects()
        self._objects: dict[str, ObjectSpec] = {}
        self._body = _Body(Vec3(), Vec3(), 0.0)
        self._episode_id = ""
        self._seed = 0
        self._tick = 0
        self._dt = 0.1
        self.reset()

    def reset(self, *, seed: int = 0, episode_id: str = "episode-0") -> Observation:
        self._seed = int(seed)
        self._episode_id = str(episode_id)
        self._tick = 0
        self._body = _Body(Vec3(), Vec3(), 0.0)
        rng = random.Random(self._seed)
        objects: dict[str, ObjectSpec] = {}
        for spec in self._specs:
            if self._seed:
                jitter = Vec3(rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2))
                spec = replace(spec, position=self._clamp(spec.position + jitter))
            objects[spec.entity_id] = spec
        self._objects = objects
        return self.observe()

    def snapshot(self) -> dict[str, object]:
        """Полное изменяемое состояние для replay и отката неудачной записи."""
        return {
            "world_id": _WORLD_ID,
            "episode_id": self._episode_id,
            "seed": self._seed,
            "tick": self._tick,
            "dt": self._dt,
            "body": asdict(self._body),
            "objects": [asdict(self._objects[key]) for key in sorted(self._objects)],
        }

    def restore(self, snapshot: dict[str, object]) -> None:
        """Восстановить мир без перезапуска эпизода и потери его идентичности."""
        if snapshot.get("world_id") != _WORLD_ID:
            raise ValueError("снимок принадлежит другому миру")
        body = snapshot["body"]
        objects = snapshot["objects"]
        if not isinstance(body, dict) or not isinstance(objects, list):
            raise ValueError("повреждённый снимок мира")
        self._episode_id = str(snapshot["episode_id"])
        self._seed = int(snapshot["seed"])
        self._tick = int(snapshot["tick"])
        self._dt = float(snapshot["dt"])
        self._body = _Body(
            position=Vec3(**body["position"]),
            velocity=Vec3(**body["velocity"]),
            heading=float(body["heading"]),
            energy=float(body["energy"]),
            health=float(body["health"]),
            held_entity_id=str(body["held_entity_id"]),
        )
        self._objects = {}
        for raw in objects:
            raw["position"] = Vec3(**raw["position"])
            spec = ObjectSpec(**raw)
            self._objects[spec.entity_id] = spec

    def _clamp(self, position: Vec3) -> Vec3:
        return Vec3(
            max(-6.0, min(6.0, position.x)),
            max(-6.0, min(6.0, position.y)),
            max(0.0, min(2.0, position.z)),
        )

    @staticmethod
    def _angle_delta(left: float, right: float) -> float:
        return abs((left - right + math.pi) % (2.0 * math.pi) - math.pi)

    def observe(self) -> Observation:
        body = self._body
        visible: list[VisibleEntity] = []
        sounds: list[AuditoryCue] = []
        contacts: list[str] = []
        for item in self._objects.values():
            if not item.active or item.entity_id == body.held_entity_id:
                continue
            relative = item.position - body.position
            distance = relative.length
            angle = math.atan2(relative.y, relative.x)
            if (
                distance <= _VISION_RANGE
                and self._angle_delta(angle, body.heading) <= _FOV_RADIANS / 2.0
            ):
                visible.append(
                    VisibleEntity(item.entity_id, item.signature, relative, distance)
                )
            if item.audible and distance <= _HEARING_RANGE:
                sounds.append(
                    AuditoryCue(
                        item.entity_id,
                        item.signature,
                        relative,
                        round(1.0 - distance / _HEARING_RANGE, 4),
                    )
                )
            if distance <= _CONTACT_RANGE:
                contacts.append(item.entity_id)
        visible.sort(key=lambda item: item.entity_id)
        sounds.sort(key=lambda item: item.entity_id)
        return Observation(
            world_id=_WORLD_ID,
            episode_id=self._episode_id,
            tick=self._tick,
            sim_time=round(self._tick * self._dt, 6),
            position=body.position,
            velocity=body.velocity,
            heading=body.heading,
            energy=body.energy,
            health=body.health,
            held_entity_id=body.held_entity_id,
            visible=tuple(visible),
            sounds=tuple(sounds),
            contacts=tuple(sorted(contacts)),
        )

    def step(self, action: BodyAction) -> StepResult:
        handlers = {
            "move": self._move,
            "turn": self._turn,
            "inspect": self._inspect,
            "lift": self._lift,
            "drop": self._drop,
            "throw": self._throw,
            "consume": self._consume,
            "rest": self._rest,
            "wait": self._wait,
        }
        handler = handlers.get(action.verb)
        if handler is None:
            return self._finish(False, "unknown_action", ())
        return handler(action)

    def _finish(
        self, accepted: bool, reason: str, events: tuple[WorldEvent, ...]
    ) -> StepResult:
        energy = max(0.0, self._body.energy - _BASAL_ENERGY_COST)
        health = self._body.health if energy > 0.0 else max(0.0, self._body.health - 0.02)
        self._body = replace(self._body, energy=energy, health=health)
        if self._body.held_entity_id:
            held = self._objects[self._body.held_entity_id]
            self._objects[held.entity_id] = replace(held, position=self._body.position)
        self._tick += 1
        return StepResult(self.observe(), accepted, reason, events)

    def _move(self, action: BodyAction) -> StepResult:
        direction = action.direction.limited()
        displacement = direction.scaled(_MOVE_DISTANCE)
        displacement = Vec3(displacement.x, displacement.y, 0.0)
        candidate = self._clamp(self._body.position + displacement)
        for item in self._objects.values():
            if not item.active or item.entity_id == self._body.held_entity_id:
                continue
            if candidate.distance(item.position) <= _CONTACT_RANGE:
                events = [WorldEvent("contact", "movement_blocked", item.entity_id)]
                if item.hazard:
                    self._body = replace(
                        self._body,
                        health=max(0.0, self._body.health - item.hazard),
                        velocity=Vec3(),
                    )
                    events.append(
                        WorldEvent(
                            "integrity_changed",
                            "contact_hazard",
                            item.entity_id,
                            {"delta": -item.hazard},
                        )
                    )
                return self._finish(False, "contact", tuple(events))
        actual = candidate - self._body.position
        self._body = replace(
            self._body,
            position=candidate,
            velocity=actual.scaled(1.0 / self._dt),
            energy=max(0.0, self._body.energy - 0.01 * actual.length),
        )
        return self._finish(True, "moved", ())

    def _turn(self, action: BodyAction) -> StepResult:
        amount = max(-math.pi, min(math.pi, action.amount))
        heading = (self._body.heading + amount + math.pi) % (2.0 * math.pi) - math.pi
        self._body = replace(self._body, heading=heading, velocity=Vec3())
        return self._finish(True, "turned", ())

    def _inspect(self, action: BodyAction) -> StepResult:
        item = self._objects.get(action.entity_id)
        if item is None or not item.active:
            return self._finish(False, "entity_unavailable", ())
        if self._body.position.distance(item.position) > _INTERACTION_RANGE:
            return self._finish(False, "out_of_reach", ())
        data = {
            "mass": item.mass,
            "edible": item.edible,
            "fragile": item.fragile,
            "hazard": item.hazard,
        }
        event = WorldEvent("inspected", "properties_observed", item.entity_id, data)
        return self._finish(True, "inspected", (event,))

    def _lift(self, action: BodyAction) -> StepResult:
        item = self._objects.get(action.entity_id)
        if item is None or not item.active:
            return self._finish(False, "entity_unavailable", ())
        if self._body.held_entity_id:
            return self._finish(False, "hands_occupied", ())
        if self._body.position.distance(item.position) > _INTERACTION_RANGE:
            return self._finish(False, "out_of_reach", ())
        if item.mass > _BODY_STRENGTH:
            event = WorldEvent(
                "lift_failed",
                "mass_above_body_strength",
                item.entity_id,
                {"mass": item.mass, "body_strength": _BODY_STRENGTH},
            )
            return self._finish(False, "too_heavy", (event,))
        self._body = replace(self._body, held_entity_id=item.entity_id, velocity=Vec3())
        event = WorldEvent("lifted", "entity_attached_to_body", item.entity_id)
        return self._finish(True, "lifted", (event,))

    def _drop(self, action: BodyAction) -> StepResult:
        if not self._body.held_entity_id:
            return self._finish(False, "nothing_held", ())
        entity_id = self._body.held_entity_id
        self._body = replace(self._body, held_entity_id="", velocity=Vec3())
        event = WorldEvent("dropped", "entity_released", entity_id)
        return self._finish(True, "dropped", (event,))

    def _throw(self, action: BodyAction) -> StepResult:
        if not self._body.held_entity_id:
            return self._finish(False, "nothing_held", ())
        entity_id = self._body.held_entity_id
        item = self._objects[entity_id]
        destination = self._clamp(item.position + action.direction.limited().scaled(2.5))
        active = not item.fragile
        self._objects[entity_id] = replace(item, position=destination, active=active)
        self._body = replace(self._body, held_entity_id="", velocity=Vec3())
        events = [WorldEvent("thrown", "entity_released", entity_id)]
        if not active:
            events.append(WorldEvent("object_broken", "fragile_impact", entity_id))
        return self._finish(True, "thrown", tuple(events))

    def _consume(self, action: BodyAction) -> StepResult:
        entity_id = action.entity_id or self._body.held_entity_id
        item = self._objects.get(entity_id)
        if item is None or not item.active:
            return self._finish(False, "entity_unavailable", ())
        if self._body.position.distance(item.position) > _INTERACTION_RANGE:
            return self._finish(False, "out_of_reach", ())
        if not item.edible:
            return self._finish(False, "not_consumable", ())
        self._objects[entity_id] = replace(item, active=False)
        self._body = replace(
            self._body,
            energy=min(1.0, self._body.energy + 0.35),
            held_entity_id="" if self._body.held_entity_id == entity_id else self._body.held_entity_id,
            velocity=Vec3(),
        )
        event = WorldEvent(
            "energy_transferred", "entity_consumed", entity_id, {"delta": 0.35}
        )
        return self._finish(True, "consumed", (event,))

    def _rest(self, action: BodyAction) -> StepResult:
        self._body = replace(
            self._body, energy=min(1.0, self._body.energy + 0.12), velocity=Vec3()
        )
        return self._finish(True, "rested", ())

    def _wait(self, action: BodyAction) -> StepResult:
        self._body = replace(self._body, velocity=Vec3())
        return self._finish(True, "waited", ())


__all__ = ["ObjectSpec", "SimpleWorld"]
