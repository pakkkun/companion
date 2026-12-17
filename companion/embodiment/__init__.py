"""Воплощённый опыт: контракты и лёгкий reference-мир."""

from .contracts import BodyAction, EmbodiedWorld, Observation, StepResult, Vec3, WorldEvent
from .journal import ExperienceJournal
from .learning import propose_schemas
from .live import LiveSimulation, LiveStep, ReactiveSupervisor
from .policy import HomeostaticPolicy, PolicyDecision
from .runtime import RuntimeStep, SimulationRuntime
from .simple_world import ObjectSpec, SimpleWorld
from .vault import VaultRenderer

__all__ = [
    "BodyAction",
    "EmbodiedWorld",
    "ExperienceJournal",
    "HomeostaticPolicy",
    "LiveSimulation",
    "LiveStep",
    "ObjectSpec",
    "Observation",
    "PolicyDecision",
    "ReactiveSupervisor",
    "RuntimeStep",
    "SimpleWorld",
    "SimulationRuntime",
    "StepResult",
    "Vec3",
    "VaultRenderer",
    "WorldEvent",
    "propose_schemas",
]
