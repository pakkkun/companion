"""HTTP-сервис компаньона.

Приложение создаёт веб-приложение с чатом и панелью показателей;
этот модуль — тонкая точка входа для uvicorn и CLI.
"""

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
    print(f"Companion v{__version__}: http://{host}:{port}")
    print(f"Панель: http://{host}:{port}/   Health: http://{host}:{port}/api/health")
    uvicorn.run(
        "companion.web.server:get_app", factory=True, host=host, port=port, reload=args.reload
    )
    return 0


def _info(args: argparse.Namespace) -> int:
    load_env()
    cfg = load_config()
    setup_logging(cfg.service.log_level, cfg.paths.logs_dir)
    print("Конфигурация загружена:")
    print(f"  корень   : {cfg.root}")
    print(f"  база     : {cfg.paths.db_file}")
    print(f"  личность : {cfg.persona.name}")
    print(
        "  каналы   : "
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

    p_serve = sub.add_parser("serve", help="запустить веб-приложение")
    p_serve.add_argument("--host")
    p_serve.add_argument("--port", type=int)
    p_serve.add_argument("--reload", action="store_true", help="автоперезагрузка для разработки")
    p_serve.set_defaults(func=_serve)

    p_info = sub.add_parser("info", help="показать загруженную конфигурацию")
    p_info.set_defaults(func=_info)

    p_probe = sub.add_parser("probe", help="проверить, что модели реально умеют")
    p_probe.add_argument("--role", help="ограничить пробу одной ролью")
    p_probe.add_argument("--alias", help="проверить конкретную модель из models.yaml")
    p_probe.set_defaults(func=_probe)

    p_reset = sub.add_parser("reset", help="очистить память, факты и биографию")
    p_reset.add_argument("--yes", action="store_true", help="без этого вопроса не будет")
    p_reset.set_defaults(func=_reset)

    p_audit = sub.add_parser(
        "memory-audit", help="разобрать накопленную память: дубли, важность, «кто»"
    )
    p_audit.add_argument("--dry-run", action="store_true", help="только показать план")
    p_audit.add_argument("--yes", action="store_true", help="без этого вопроса не будет")
    p_audit.set_defaults(func=_memory_audit)

    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 1
    return int(args.func(args) or 0)


def _reset(args: argparse.Namespace) -> int:
    from .db.db import connect, init_db
    from .reset import reset_state

    load_env()
    cfg = load_config()
    setup_logging(cfg.service.log_level, cfg.paths.logs_dir)

    if not args.yes:
        print("Это удалит переписку, факты, дневник и её собственные записи.")
        print("Личность (файлы промптов) и настройки останутся на месте.")
        answer = input("Точно? (yes/no) ").strip().lower()
        if answer not in {"yes", "y", "да"}:
            print("Не трогаю.")
            return 1

    conn = connect(cfg.paths.db_file)
    init_db(conn)
    try:
        report = reset_state(conn, notes_dir=cfg.root / "data" / "notes")
    finally:
        conn.close()

    print("Готово.")
    for table, count in report["tables"].items():
        if count:
            print(f"  {table}: убрано {count}")
    print(f"  служебных ключей: убрано {report['kv']}")
    if report["notes"]:
        print(f"  дневник: убрано файлов {len(report['notes'])}")
    return 0


def _memory_audit(args: argparse.Namespace) -> int:
    """Разбор накопленной памяти: дубли, важность, «кто», выдумки."""
    import asyncio

    from .db.db import connect, init_db
    from .llm.router import Router
    from .memory.audit import MemoryAuditor, apply_decisions, plan
    from .memory.store import list_facts

    load_env()
    cfg = load_config()
    setup_logging(cfg.service.log_level, cfg.paths.logs_dir)

    conn = connect(cfg.paths.db_file)
    init_db(conn)
    try:
        # Сначала убираем старые пометки «перекрыт»: это не факты, а записи
        # о работе с памятью. Раньше они копились и она сама их пересказывала.
        from .memory.dream import Dreamer

        dreamer = Dreamer(cfg, conn, router=None)
        corrections = dreamer._purge_corrections()
        if corrections:
            print(f"Убрано старых пометок о перекрытии: {corrections}")

        facts = list_facts(conn, limit=2000)
        tiers = cfg.memory.tiers()
        print(f"Фактов в памяти: {len(facts)}")
        if not facts:
            print("Нечего разбирать.")
            return 0

        dupe_plan = plan(facts)
        duplicates = dupe_plan["duplicate_ids"]
        print(f"Дублей найдено: {len(duplicates)}")
        for fact_id in sorted(duplicates):
            print(f"  дубль #{fact_id}: {dupe_plan['texts'].get(str(fact_id), '')}")

        survivors = [f for f in facts if int(f["id"]) not in duplicates]
        router = Router(cfg)
        router.load_probes(conn)
        auditor = MemoryAuditor(router, tiers)
        decisions = asyncio.run(auditor.audit(survivors))
        print(f"Решений получено: {len(decisions)} из {len(survivors)}")

        # Смысловые дубли: слова разные, смысл один — их видно только глазами.
        semantic = asyncio.run(auditor.find_duplicates(survivors))
        for group in semantic:
            keeper = int(group["keeper"])
            if keeper in duplicates:
                # Хранитель уже убран как лексический дубль — группу пропускаем.
                continue
            for fact_id in group["duplicates"]:
                if fact_id not in duplicates:
                    print(f"  дубль #{fact_id}: оставляем #{keeper}")
                    duplicates.add(fact_id)

        if args.dry_run:
            print("\nПлан (ничего не применено):")
            for fact in survivors:
                decision = decisions.get(int(fact["id"]))
                if not decision:
                    continue
                mark = "удалить" if decision["action"] == "drop" else "оставить"
                print(
                    f"  #{fact['id']} {mark} важность {decision['importance']:.2f} "
                    f"кто={decision['subject']} — {decision['reason']}"
                )
            return 0

        if not args.yes:
            print("\nЭто удалит лишние, выдуманные и ошибочные факты, остальные переоценит.")
            answer = input("Точно? (yes/no) ").strip().lower()
            if answer not in {"yes", "y", "да"}:
                print("Не трогаю.")
                return 1

        report = apply_decisions(
            conn,
            facts,
            decisions,
            duplicate_ids=duplicates,
            tiers=tiers,
        )
        print("\nГотово.")
        print(f"  оставлено : {report['kept']}")
        print(f"  удалено   : {report['dropped']}")
        print(f"  переоценено: {report['rescaled']}")
        for fact_id, reason in sorted(report["reasons"].items()):
            print(f"  #{fact_id}: {reason}")
        return 0
    finally:
        conn.close()


def _probe(args: argparse.Namespace) -> int:
    import asyncio
    import json

    from .db.db import connect, init_db
    from .llm.probe import aliases_to_probe, run_probes

    load_env()
    cfg = load_config()
    setup_logging(cfg.service.log_level, cfg.paths.logs_dir)

    if args.alias:
        aliases = [args.alias]
    else:
        aliases = aliases_to_probe(cfg, [args.role] if args.role else None)
    if not aliases:
        print("Нет моделей для пробы.")
        return 1

    print(f"Пробую {len(aliases)} моделей: {', '.join(aliases)}")
    conn = connect(cfg.paths.db_file)
    init_db(conn)
    try:
        results = asyncio.run(run_probes(cfg, conn, aliases))
    finally:
        conn.close()

    print("\nИтог:")
    for alias, details in results:
        status = "OK  " if details.get("ok") else "FAIL"
        extra = f" ~{details['latency_ms']:.0f}ms" if "latency_ms" in details else ""
        print(f"  [{status}] {alias:<20}{extra} {json.dumps(details, ensure_ascii=False)[:140]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
