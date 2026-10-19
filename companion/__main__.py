"""Точка входа CLI: `python -m companion <команда>`."""

from __future__ import annotations

import argparse
import sys

from .config import load_config, load_env
from .logging_setup import setup_logging
from .version import __version__


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    load_env()
    cfg = load_config()
    setup_logging(cfg.service.log_level, cfg.paths.logs_dir)

    host = args.host or cfg.service.host
    port = args.port or cfg.service.port
    print(f"Компаньон v{__version__}: http://{host}:{port}  (health: /api/health)")
    uvicorn.run("companion.main:get_app", factory=True, host=host, port=port, reload=args.reload)
    return 0


def _info(args: argparse.Namespace) -> int:
    load_env()
    cfg = load_config()
    setup_logging(cfg.service.log_level, cfg.paths.logs_dir)
    print("Конфигурация загружена:")
    print(f"  корень      : {cfg.root}")
    print(f"  база        : {cfg.paths.db_file}")
    print(f"  личность    : {cfg.persona.name}")
    print(
        "  каналы      : "
        + ", ".join(f"{n}={'вкл' if c.enabled else 'выкл'}" for n, c in cfg.channels.items())
    )
    print("  роли моделей:")
    for role, spec in cfg.role_models().items():
        chain = " -> ".join(
            str(a) for a in [spec.get("primary"), *(spec.get("fallbacks") or [])] if a
        )
        print(f"    {role:<10}: {chain}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="companion", description="ИИ-компаньон")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command")

    p_serve = sub.add_parser("serve", help="запустить HTTP-сервис")
    p_serve.add_argument("--host")
    p_serve.add_argument("--port", type=int)
    p_serve.add_argument("--reload", action="store_true", help="автоперезагрузка для разработки")
    p_serve.set_defaults(func=_serve)

    p_info = sub.add_parser("info", help="показать загруженную конфигурацию")
    p_info.set_defaults(func=_info)

    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 1
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
