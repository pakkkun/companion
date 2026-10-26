"""HTTP-сервис компаньона.

Ф0 отдаёт минимум: health, сводку конфигурации и состояние проб моделей.
Дальше (Ф1+) сюда добавляются эндпоинты чата, SSE-стрима и панели.
"""

from __future__ import annotations

import sqlite3
from contextlib import asynccontextmanager
from datetime import datetime

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from .config import AppConfig, load_config, load_env
from .db.db import connect, fetch_all, init_db
from .llm.router import Router
from .version import __version__

DESCRIPTION = (
    "ИИ-компаньон: одна личность, память, эмоции, три канала. "
    "Личные данные хранятся локально в data/ и не покидают машину без явного разрешения."
)


def create_app(config: AppConfig | None = None) -> FastAPI:
    cfg = config or load_config()
    state: dict[str, object] = {"conn": None, "config": cfg}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        import logging

        log = logging.getLogger("companion")
        conn = connect(cfg.paths.db_file)
        init_db(conn)
        state["conn"] = conn
        log.info(
            "Компаньон поднят: БД=%s, каналы=%s",
            cfg.paths.db_file,
            [name for name, ch in cfg.channels.items() if ch.enabled],
        )
        try:
            yield
        finally:
            conn.close()
            log.info("Соединение с БД закрыто")

    app = FastAPI(
        title="Companion", version=__version__, description=DESCRIPTION, lifespan=lifespan
    )

    @app.get("/api/health")
    async def health() -> JSONResponse:
        """Проверка живости: БД доступна, сервис отвечает."""
        conn: sqlite3.Connection | None = state["conn"]  # type: ignore[assignment]
        db_ok = False
        messages = 0
        if conn is not None:
            try:
                row = conn.execute("SELECT COUNT(*) AS c FROM messages").fetchone()
                db_ok = row is not None
                messages = int(row["c"]) if row else 0
            except sqlite3.Error:
                db_ok = False
        return JSONResponse(
            {
                "status": "ok" if db_ok else "degraded",
                "version": __version__,
                "time": datetime.now().isoformat(timespec="seconds"),
                "db": {"ok": db_ok, "path": str(cfg.paths.db_file), "messages": messages},
                "persona": cfg.persona.name,
            }
        )

    @app.get("/api/config")
    async def config_summary() -> dict:
        """Сводка конфигурации без секретов."""
        return {
            "service": {"host": cfg.service.host, "port": cfg.service.port},
            "persona": {
                "name": cfg.persona.name,
                "instructions_file": cfg.persona.instructions_file,
                "character_file": cfg.persona.character_file,
                "scene_file": cfg.persona.scene_file,
                "history_window": cfg.persona.history_window,
            },
            "channels": {name: ch.enabled for name, ch in cfg.channels.items()},
            "memory": {
                "retrieval_items": cfg.memory.retrieval_items,
                "fact_extract_every": cfg.memory.fact_extract_every,
                "daily_summary_at": cfg.memory.daily_summary_at,
            },
            "emotions": {
                "baseline": cfg.emotions.baseline,
                "mirroring": cfg.emotions.mirroring,
            },
            "latency": {
                "base_delay_ms": cfg.latency.base_delay_ms,
                "max_delay_ms": cfg.latency.max_delay_ms,
            },
            "autonomy": {"enabled": cfg.autonomy.enabled},
        }

    @app.get("/api/models")
    async def models_summary() -> dict:
        """Роли -> модели + результат последней пробы."""
        conn: sqlite3.Connection | None = state["conn"]  # type: ignore[assignment]
        probes: dict[str, dict] = {}
        if conn is not None:
            for row in fetch_all(conn, "SELECT * FROM model_probe"):
                probes[row["model_alias"]] = {
                    "ok": bool(row["ok"]),
                    "probed_at": row["probed_at"],
                }

        roles: dict[str, dict] = {}
        router = Router(cfg)
        for role, spec in cfg.role_models().items():
            aliases = [spec.get("primary")] + list(spec.get("fallbacks") or [])
            resolved = []
            for alias in aliases:
                if not alias:
                    continue
                try:
                    model = cfg.model_alias(alias)
                    model_spec = router.spec_for(alias)
                except KeyError:
                    resolved.append({"alias": alias, "error": "нет в models.yaml"})
                    continue
                resolved.append(
                    {
                        "alias": alias,
                        "id": model.get("id"),
                        "privacy": model_spec.privacy,
                        "probe": probes.get(alias, "не пробирована"),
                    }
                )
            roles[role] = {"chain": resolved, "requires": spec.get("requires", [])}
        return {"base_url": cfg.base_url(), "roles": roles}

    return app


app = None


def get_app() -> FastAPI:
    """Ленивая точка входа для uvicorn: `uvicorn companion.main:get_app --factory`."""
    load_env()
    return create_app()
