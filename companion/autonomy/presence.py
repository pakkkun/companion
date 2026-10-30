"""Рядом ли он сейчас: от этого зависит, спит ли она.

Ночь в часах — не причина: человек бывает за компьютером и в два часа, и
спать ему в это время незачем. Причина одна — он отошёл: тогда она отдыхает,
думает о своём и не пишет первой.

Срез берётся из сенсоров: компьютер простаивает — значит, его рядом нет.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from ..machine import sensors

if TYPE_CHECKING:
    from ..config import AppConfig

log = logging.getLogger(__name__)

# Простой, после которого считается, что он отошёл от компьютера.
AWAY_SECONDS = 900.0


def presence(config: AppConfig, *, away_seconds: float = AWAY_SECONDS) -> dict[str, Any]:
    """Срез: сидит ли он сейчас за компьютером.

    Если сенсоры молчат, считаем, что он рядом: лишняя реплика лучше тишины.
    """
    policy = config.tool_policy.get("machine_observation") or {}
    try:
        data = sensors.snapshot(policy)
    except Exception as exc:  # noqa: BLE001 - сенсоры не должны ронять тик
        log.debug("Не удалось посмотреть, он ли рядом: %s", exc)
        return {"around": True, "idle_seconds": 0.0}
    idle = float(data.get("idle_seconds") or 0.0)
    return {"around": idle < float(away_seconds), "idle_seconds": idle}


__all__ = ["presence", "AWAY_SECONDS"]
