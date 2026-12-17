"""Запуск изолированного live-мира: python -m companion.embodiment --steps 20."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from ..cognition.core import CognitiveCore
from ..config import load_config
from ..db.db import connect, init_db
from .learning import propose_schemas
from .live import LiveSimulation
from .policy import HomeostaticPolicy
from .presentation import write_replay
from .runtime import SimulationRuntime
from .simple_world import SimpleWorld
from .vault import VaultRenderer
from .world_model import SchemaWorldModel, prediction_metrics


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Изолированная embodied-симуляция")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--hz", type=float, default=20.0)
    parser.add_argument("--deliberative-every", type=int, default=10)
    parser.add_argument("--episode", default="manual-0")
    parser.add_argument("--db", type=Path, default=Path("data/simulation/experience.db"))
    parser.add_argument("--vault", type=Path, default=Path("data/simulation/vault"))
    parser.add_argument("--consolidate", action="store_true", help="только shadow-схемы")
    parser.add_argument("--rebuild-vault", action="store_true")
    parser.add_argument(
        "--replay",
        type=Path,
        help="экспортировать текущий episode в автономный HTML",
    )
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
        vault = VaultRenderer(args.vault)
        world_model = SchemaWorldModel(conn)
        runtime = SimulationRuntime(
            conn,
            world,
            HomeostaticPolicy(),
            CognitiveCore(load_config().cognition),
            shadow_advisor=world_model.advise,
            vault=vault,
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
        predictions = prediction_metrics(conn)
        if predictions["examples"]:
            print(json.dumps({"predictions": predictions}, ensure_ascii=False))
        if args.rebuild_vault:
            rebuilt = vault.rebuild(runtime.journal)
            print(json.dumps({"rebuilt": rebuilt}, ensure_ascii=False))
        if args.consolidate:
            report = propose_schemas(conn)
            if report.get("shadow_id"):
                vault.project_shadow(report)
            print(json.dumps({"shadow": report}, ensure_ascii=False))
        if args.replay:
            count = write_replay(conn, args.replay, episode_id=args.episode)
            print(
                json.dumps(
                    {"replay": str(args.replay), "steps": count},
                    ensure_ascii=False,
                )
            )
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
