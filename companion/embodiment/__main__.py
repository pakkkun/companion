"""Запуск изолированного live-мира: python -m companion.embodiment --steps 20."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from ..cognition.core import CognitiveCore
from ..config import load_config
from ..db.db import connect, init_db
from .live import LiveSimulation
from .policy import HomeostaticPolicy
from .runtime import SimulationRuntime
from .simple_world import SimpleWorld


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Изолированная embodied-симуляция")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--hz", type=float, default=20.0)
    parser.add_argument("--deliberative-every", type=int, default=10)
    parser.add_argument("--episode", default="manual-0")
    parser.add_argument("--db", type=Path, default=Path("data/simulation/experience.db"))
    return parser


async def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.steps < 0:
        raise ValueError("steps не может быть отрицательным")
    args.db.parent.mkdir(parents=True, exist_ok=True)
    conn = connect(args.db)
    init_db(conn)
    try:
        world = SimpleWorld()
        world.reset(seed=args.seed, episode_id=args.episode)
        runtime = SimulationRuntime(
            conn, world, HomeostaticPolicy(), CognitiveCore(load_config().cognition)
        )
        live = LiveSimulation(runtime, deliberative_every=args.deliberative_every)
        async for item in live.run(steps=args.steps, hz=args.hz):
            step = item.runtime_step
            print(
                json.dumps(
                    {
                        "tick": step.result.observation.tick,
                        "mode": step.decision.control_mode,
                        "action": step.decision.command.verb,
                        "accepted": step.result.accepted,
                        "energy": round(step.result.observation.energy, 3),
                        "health": round(step.result.observation.health, 3),
                        "interrupted": item.interrupted,
                        "latency_ms": item.latency_ms,
                    },
                    ensure_ascii=False,
                )
            )
        print(json.dumps({"metrics": live.metrics()}, ensure_ascii=False))
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
