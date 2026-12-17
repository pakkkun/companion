"""HTTP-сервис компаньона.

Приложение создаёт веб-приложение с чатом и панелью показателей;
этот модуль — тонкая точка входа для uvicorn и CLI.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sqlite3
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from .config import AppConfig, load_config, load_env
from .core.clock import db_ts
from .logging_setup import setup_logging
from .version import __version__

# Какие расширения считаем картинками при сборе опор из папки.
_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}


def _ensure_streams() -> None:
    """Под `pythonw.exe` стандартных потоков нет — открываем пустые.

    Uvicorn при настройке логов зовёт `sys.stdout.isatty()`: потока нет — и
    сервис падает с «Unable to configure formatter» ещё до поднятия порта.
    Поэтому отсутствующие потоки заменяем пустыми файлами.
    """
    for name in ("stdout", "stderr"):
        if getattr(sys, name, None) is None:
            handle = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115 - живёт до конца процесса
            setattr(sys, name, handle)


def _say(text: str) -> None:
    """Написать в консоль, если она есть.

    Сервис часто поднимают через `pythonw.exe` без перенаправления вывода:
    тогда `sys.stdout` — это `None`, и обычный `print` роняет процесс на
    первом же сообщении. Поэтому печать безопасная, а в журнал пишем всегда.
    """
    stream = sys.stdout
    if stream is None:
        logging.getLogger(__name__).info(text)
        return
    try:
        print(text, file=stream, flush=True)
    except Exception:  # noqa: BLE001 - вывод не должен ронять сервис
        logging.getLogger(__name__).info(text)


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    _ensure_streams()
    load_env()
    cfg = load_config()
    setup_logging(
        cfg.service.log_level,
        cfg.paths.logs_dir,
        cfg.service.log_max_chars,
        cfg.service.log_repeat_after,
    )
    # DPI-осознанность — до всяких окон: иначе снимок и клик считаются в разных
    # системах координат, и на втором мониторе клик уходит правее картинки.
    try:
        from .machine.screen import enable_dpi_awareness

        enable_dpi_awareness()
    except Exception as exc:  # noqa: BLE001 - не критично для старта
        _say(f"DPI-осознанность не включилась: {exc}")

    host = args.host or cfg.service.host
    port = args.port or cfg.service.port
    # Старые снимки — в мусор: папка иначе растёт месяцами.
    try:
        from .machine.screen import prune_screenshots

        prune_screenshots(cfg.paths.screenshots_dir, keep=cfg.paths.screenshots_keep)
    except Exception as exc:  # noqa: BLE001 - уборка не должна мешать старту
        _say(f"Старые снимки не убраны: {exc}")
    # Сверить роли с каталогом шлюза до первого запроса: неизвестный id
    # шлюз отвергает с 400, и зрение «на minimax» может на деле не работать
    # вовсе, пока ошибку не видно в логе.
    try:
        from .llm.probe import check_catalog

        asyncio.run(check_catalog(cfg))
    except Exception as exc:  # noqa: BLE001 - сверка не должна мешать старту
        _say(f"Каталог моделей не проверен: {exc}")
    _say(f"Companion v{__version__}: http://{host}:{port}")
    _say(f"Панель: http://{host}:{port}/   Health: http://{host}:{port}/api/health")
    if args.reload:
        # Режим разработки: uvicorn сам поднимает supervisora с перезагрузкой
        # кода. Аккуратный выход из панели в нём не работает — supervisora
        # нельзя попросить остановиться из процесса-ребёнка.
        uvicorn.run(
            "companion.web.server:get_app",
            factory=True,
            host=host,
            port=port,
            reload=True,
        )
        return 0

    from .service import (
        EXIT_RESTART,
        cancel_watchdog,
        exit_mode,
        set_server,
        spawn_service,
        wait_for_free_port,
    )

    config = uvicorn.Config(
        "companion.web.server:get_app",
        factory=True,
        host=host,
        port=port,
        # Сколько uvicorn ждёт завершения запросов и гашения приложения,
        # прежде чем выйти самому.
        timeout_graceful_shutdown=int(cfg.service.shutdown_timeout_seconds),
    )
    server = uvicorn.Server(config)
    # Сервер нужен, чтобы попросить его остановиться из обработчика запроса.
    set_server(server)
    try:
        server.run()
    finally:
        set_server(None)
        cancel_watchdog()
    mode = exit_mode()
    if mode == EXIT_RESTART:
        # Порт к этому моменту уже отпущен: сервер закончил работу. Ждём
        # окончательно, чтобы новый процесс не столкнулся со старым.
        if wait_for_free_port(host, port, cfg.service.startup_port_wait_seconds):
            spawn_service(cfg.root)
        else:
            _say(f"Порт {host}:{port} не освободился — новый процесс не поднят")
    # Выходим принудительно: жить больше нечего, а оставшиеся потоки могут
    # держать процесс.
    os._exit(0)


def _info(args: argparse.Namespace) -> int:
    load_env()
    cfg = load_config()
    setup_logging(
        cfg.service.log_level,
        cfg.paths.logs_dir,
        cfg.service.log_max_chars,
        cfg.service.log_repeat_after,
    )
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


def _add_serve_command(sub: Any) -> None:
    """Команда serve: поднять веб-приложение."""
    p_serve = sub.add_parser("serve", help="запустить веб-приложение")
    p_serve.add_argument("--host")
    p_serve.add_argument("--port", type=int)
    p_serve.add_argument("--reload", action="store_true", help="автоперезагрузка для разработки")
    p_serve.set_defaults(func=_serve)


def _add_info_command(sub: Any) -> None:
    """Команда info: показать загруженную конфигурацию."""
    p_info = sub.add_parser("info", help="показать загруженную конфигурацию")
    p_info.set_defaults(func=_info)


def _add_backup_command(sub: Any) -> None:
    """Команда backup: копия базы вместе с журналом."""
    p_backup = sub.add_parser("backup", help="копия базы (с журналом, целиком)")
    p_backup.add_argument("--list", action="store_true", help="показать, что есть")
    p_backup.add_argument("--keep", type=int, default=7, help="сколько копий хранить")
    p_backup.set_defaults(func=_backup)


def _add_memory_check_command(sub: Any) -> None:
    """Команда memory-check: перечитать её словами и сравнить с памятью."""
    p_check = sub.add_parser(
        "memory-check", help="учебник по его словам: перечитать и сравнить с памятью"
    )
    p_check.add_argument("--build", action="store_true", help="собрать набор из живой базы")
    p_check.add_argument("--dataset", help="путь к набору (по умолчанию — в data/)")
    p_check.add_argument("--messages", type=int, default=60, help="сколько его реплик взять")
    p_check.set_defaults(func=_memory_check)


def _add_probe_command(sub: Any) -> None:
    """Команда probe: проверить, что модели реально умеют."""
    p_probe = sub.add_parser("probe", help="проверить, что модели реально умеют")
    p_probe.add_argument("--role", help="ограничить пробу одной ролью")
    p_probe.add_argument("--alias", help="проверить конкретную модель из models.yaml")
    p_probe.set_defaults(func=_probe)


def _add_reset_command(sub: Any) -> None:
    """Команда reset: очистить память, факты и биографию."""
    p_reset = sub.add_parser("reset", help="очистить память, факты и биографию")
    p_reset.add_argument("--yes", action="store_true", help="без этого вопроса не будет")
    p_reset.set_defaults(func=_reset)


def _add_cleanup_command(sub: Any) -> None:
    """Команда cleanup: убрать по возрасту журнал, мусор и загрузки."""
    p_cleanup = sub.add_parser(
        "cleanup", help="убрать по возрасту: журнал вызовов, мусор и загрузки"
    )
    p_cleanup.add_argument(
        "--dry-run",
        action="store_true",
        help="только показать, что уйдёт (ничего не удалять)",
    )
    p_cleanup.set_defaults(func=_cleanup)


def _add_profile_command(sub: Any) -> None:
    """Команда profile: образы — завести, наполнить опорами, проверить."""
    p_profile = sub.add_parser(
        "profile", help="образы: завести, наполнить опорами, проверить"
    )
    profile_sub = p_profile.add_subparsers(dest="profile_command")
    p_profile_add = profile_sub.add_parser("add", help="создать образ и положить в него картинки")
    p_profile_add.add_argument("--name", default="", help="имя образа (пусто — безымянный)")
    p_profile_add.add_argument("--kind", default="person", help="person / place / style / thing")
    p_profile_add.add_argument("--note", default="", help="заметка: кто это и откуда")
    p_profile_add.add_argument(
        "--dir",
        action="append",
        default=[],
        help="папка с картинками-опорами (можно указать несколько)",
    )
    p_profile_add.add_argument(
        "--file",
        action="append",
        default=[],
        help="отдельный файл-опора (можно указать несколько)",
    )
    p_profile_add.add_argument(
        "--limit",
        type=int,
        default=0,
        help="не больше столько опор из каждой папки (0 — без ограничения)",
    )
    p_profile_add.add_argument(
        "--describe",
        action="store_true",
        help="описать картинки моделью зрения, чтобы в памяти были слова",
    )
    p_profile_add.set_defaults(func=_profile_add)

    p_profile_list = profile_sub.add_parser("list", help="показать образы с опорами")
    p_profile_list.set_defaults(func=_profile_list)

    p_profile_check = profile_sub.add_parser("check", help="проверить картинку: чей это образ?")
    p_profile_check.add_argument("--file", required=True, help="путь к картинке")
    p_profile_check.set_defaults(func=_profile_check)


def _add_audit_command(sub: Any) -> None:
    """Команда memory-audit: разбор накопленной памяти."""
    p_audit = sub.add_parser(
        "memory-audit", help="разобрать накопленную память: дубли, важность, «кто», выдумки"
    )
    p_audit.add_argument("--dry-run", action="store_true", help="только показать план")
    p_audit.add_argument("--yes", action="store_true", help="без этого вопроса не будет")
    p_audit.add_argument(
        "--no-evidence",
        action="store_true",
        help="без свидетельств (его слов и наблюдений): быстрее, но слепее",
    )
    p_audit.add_argument(
        "--override",
        help="json с ручными правками решений: {\"152\": {\"action\": \"keep\"}}",
    )
    p_audit.set_defaults(func=_memory_audit)


def _add_quality_command(sub: Any) -> None:
    """Команда quality: прогон «день» и регресс личности."""
    p_quality = sub.add_parser(
        "quality", help="проверки качества: прогон «день» и регресс личности"
    )
    quality_sub = p_quality.add_subparsers(dest="quality_command")

    p_quality_scenario = quality_sub.add_parser(
        "scenario", help="прогнать день через ядро и сравнить два прогона"
    )
    p_quality_scenario.set_defaults(func=_quality_scenario)

    p_quality_regression = quality_sub.add_parser(
        "regression", help="проверить банк эталонов и (с --live) прогнать живую модель"
    )
    p_quality_regression.add_argument(
        "--live",
        action="store_true",
        help="дополнительно спросить живую модель (нужны ключи и сеть)",
    )
    p_quality_regression.add_argument(
        "--replicas", type=int, default=2, help="сколько раз повторить ситуации"
    )
    p_quality_regression.set_defaults(func=_quality_regression)


def _add_cognition_train_command(sub: Any) -> None:
    """Команда cognition-train: обучить локальную голову appraisal."""
    p_outcomes = sub.add_parser(
        "cognition-outcomes",
        help="показать журнал решений и последствий: что она делала и что вышло",
    )
    p_outcomes.add_argument(
        "--limit", type=int, default=5, help="сколько последних пар показать"
    )
    p_outcomes.set_defaults(func=_cognition_outcomes)

    p_consequences = sub.add_parser(
        "cognition-train-consequences",
        help="обучить модель последствий на журнале решений и исходов",
    )
    p_consequences.add_argument(
        "--out", help="куда сохранить модель (по умолчанию из config.yaml)"
    )
    p_consequences.add_argument(
        "--min-examples", type=int, default=12, help="минимум пар для обучения"
    )
    p_consequences.set_defaults(func=_cognition_train_consequences)

    p_consolidate = sub.add_parser(
        "cognition-consolidate",
        help="консолидация: извлечь схемы последствий из журнала опыта",
    )
    p_consolidate.add_argument(
        "--min-support", type=int, default=4, help="минимум примеров для схемы"
    )
    p_consolidate.set_defaults(func=_cognition_consolidate)

    p_drift = sub.add_parser(
        "cognition-drift",
        help="предложить shadow-дрейф личности по устойчивым исходам",
    )
    p_drift.add_argument(
        "--apply", action="store_true", help="разрешить canary, если включён конфиг"
    )
    p_drift.add_argument(
        "--review", action="store_true", help="проверить исходы активного canary"
    )
    p_drift.set_defaults(func=_cognition_drift)

    p_status = sub.add_parser(
        "cognition-status",
        help="что она знает, что её занимает и что она вывела из опыта",
    )
    p_status.set_defaults(func=_cognition_status)

    p_speech = sub.add_parser(
        "cognition-train-speech",
        help="обучить модель качества её собственной речи",
    )
    p_speech.add_argument(
        "--out", help="куда сохранить модель (по умолчанию из config.yaml)"
    )
    p_speech.add_argument("--min-examples", type=int, default=12)
    p_speech.set_defaults(func=_cognition_train_speech)

    p_critic = sub.add_parser(
        "cognition-train-critic",
        help="обучить shadow-критика на исходах её гипотез",
    )
    p_critic.add_argument(
        "--out", help="куда сохранить модель (по умолчанию из config.yaml)"
    )
    p_critic.add_argument("--min-examples", type=int, default=16)
    p_critic.set_defaults(func=_cognition_train_critic)

    p_train = sub.add_parser(
        "cognition-train",
        help="обучить локальный appraisal (энкодер + голова) на своих данных",
    )
    p_train.add_argument(
        "--data",
        action="append",
        default=[],
        help="JSONL с примерами (можно несколько раз); по умолчанию — корпус из data/cognition",
    )
    p_train.add_argument("--out", help="куда сохранить артефакт (по умолчанию из config.yaml)")
    p_train.add_argument("--encoder", help="имя энкодера (по умолчанию из config.yaml)")
    p_train.add_argument("--epochs", type=int, default=90)
    p_train.add_argument("--lr", type=float, default=1e-3)
    p_train.add_argument("--val-share", type=float, default=0.2)
    p_train.add_argument("--seed", type=int, default=13)
    p_train.add_argument(
        "--resume",
        help="стартовать с прошлого артефакта (если архитектура и метки совпали)",
    )
    p_train.add_argument(
        "--include-legacy-emotions",
        action="store_true",
        help="добавить старые kind='emotion' (шумно: там эмоция после контекста)",
    )
    p_train.add_argument(
        "--no-gate",
        dest="gate",
        action="store_false",
        help="выпустить кандидата без проверки на золотом наборе",
    )
    p_train.add_argument(
        "--min-answered",
        type=int,
        default=8,
        help="сколько примеров золотого набора кандидат обязан решить",
    )
    p_train.add_argument(
        "--min-accuracy",
        type=float,
        default=0.5,
        help="точность на золотом наборе, ниже которой кандидат не выходит",
    )
    p_train.add_argument(
        "--min-per-label",
        type=int,
        default=3,
        help="метки реже этого не участвуют: на трёх примерах не учатся",
    )
    p_train.add_argument("--threads", type=int, default=2)
    p_train.add_argument(
        "--trusted-precision",
        type=float,
        default=0.7,
        help="какие метки доверять на живых репликах (точность на проверке)",
    )
    p_train.add_argument(
        "--trusted-support",
        type=int,
        default=8,
        help="минимум примеров метки, чтобы ей можно было доверять",
    )
    p_train.set_defaults(func=_cognition_train)


def _cognition_outcomes(args: argparse.Namespace) -> int:
    """Показать, что она решала и как это обернулось."""
    from .cognition.outcomes import pairs, stats
    from .db.db import connect, init_db

    load_env()
    cfg = load_config()
    conn = connect(cfg.paths.db_file)
    init_db(conn)
    try:
        summary = stats(conn)
        print(
            f"Решений: {summary['decisions']}, "
            f"с исходом: {summary['outcomes']}, "
            f"средний исход: {summary['mean_score']}"
        )
        items = pairs(conn, limit=max(1, int(args.limit)))
        if not items:
            print("Исходов пока нет: они появляются после следующего его ответа.")
            return 0
        for item in items:
            decision = item["decision"]
            outcome = item["outcome"]
            print(
                f"- {decision.get('action')}: «{str(decision.get('reply') or '')[:70]}» "
                f"→ исход {outcome.get('score')}"
                + ("" if outcome.get("replied") else " (без ответа)")
            )
    finally:
        conn.close()
    return 0


def _cognition_drift(args: argparse.Namespace) -> int:
    """Shadow-предложение и защищённый canary дрейфа личности."""
    from .cognition.core import CognitiveCore
    from .cognition.personality_drift import (
        apply_canary,
        from_journal,
        log_proposal,
        review_canary,
    )
    from .db.db import connect, init_db

    load_env()
    cfg = load_config()
    conn = connect(cfg.paths.db_file)
    init_db(conn)
    try:
        core = CognitiveCore(cfg.cognition)
        if args.review:
            print(review_canary(conn, core))
            return 0
        current = core.load(conn).personality.trait("curiosity", 0.6)
        baseline = float(cfg.cognition.personality_traits.get("curiosity", 0.6))
        proposal = from_journal(conn, current=current, baseline=baseline)
        if proposal is None:
            print("Новых устойчивых оснований для дрейфа нет.")
        else:
            log_proposal(conn, proposal)
            print(f"Shadow: {proposal.trait} {proposal.current:.3f} → {proposal.suggested:.3f}")
            print(f"Уверенность: {proposal.confidence:.2f}. {proposal.reason}.")
            print("Предложение записано; Personality Kernel пока не изменён.")
        if args.apply:
            result = apply_canary(
                conn,
                core,
                baseline=baseline,
                enabled=cfg.cognition.personality_drift_apply_enabled,
            )
            print(result)
    finally:
        conn.close()
    return 0


def _print_verification_status(conn: Any) -> None:
    """Состояние и реальные исходы гипотез, отдельно от остальной сводки."""
    from .cognition.verification import VerificationLoop

    verification = VerificationLoop(conn)
    checks = verification.stats()
    print(
        f"Догадок на проверке: {checks['pending']} "
        f"(спрошено вслух: {checks['awaiting']}), "
        f"подтверждено: {checks['confirmed']}, "
        f"отклонено: {checks['rejected']}"
    )
    outcomes = verification.outcome_stats()
    if outcomes["resolved"]:
        print(
            f"Подтверждаемость гипотез: {outcomes['confirmation_rate']:.0%} "
            f"({outcomes['confirmed']}/{outcomes['resolved']}), "
            f"попыток в среднем: {outcomes['mean_attempts']}, "
            f"с опорами: {outcomes['evidence_coverage']:.0%}"
        )
    shadow = verification.shadow_stats()
    if shadow["examples"]:
        print(
            f"Shadow на новых исходах: accuracy {shadow['accuracy']:.0%}, "
            f"Brier {shadow['brier']:.3f} ({shadow['examples']} проверок)"
        )


def _print_drift_status(conn: Any) -> None:
    from .cognition.personality_drift import canary_latest, latest

    drift = latest(conn)
    if drift:
        print(
            f"Shadow-дрейф {drift.get('trait')}: "
            f"{drift.get('current')} → {drift.get('suggested')} (не применён)"
        )
    canary = canary_latest(conn)
    if canary:
        print(
            f"Canary {canary.get('trait')}: {canary.get('status')}, "
            f"{canary.get('previous')} → {canary.get('value')}"
        )


def _print_speech_shadow_status(conn: Any) -> None:
    from .cognition.speech_generator import shadow_metrics, verified_shadow_metrics

    shadow = shadow_metrics(conn)
    if shadow["comparisons"]:
        print(
            f"Shadow-речь: {shadow['comparisons']} пар, "
            f"средняя разница fidelity {shadow['mean_delta']:+.3f}; "
            "только диагностика, не гейт продвижения"
        )
    verified = verified_shadow_metrics(conn)
    if verified["shadow_turns"]:
        print(
            "Shadow с человеческим исходом: "
            f"{verified['verified']}/{verified['exact_delivered']} точно сказанных "
            f"(подтверждено {verified['confirmed']}, "
            f"отклонено {verified['rejected']}, исправлено {verified['corrected']}); "
            "без promotion"
        )


def _cognition_status(args: argparse.Namespace) -> int:
    """Сводка её состояния: понятия, вопросы, решения, схемы, appraisal."""
    from .cognition.concepts import ConceptLearner
    from .cognition.consolidation import load_schemas
    from .cognition.core import CognitiveCore
    from .cognition.outcomes import stats
    from .db.db import connect, init_db

    load_env()
    cfg = load_config()
    conn = connect(cfg.paths.db_file)
    init_db(conn)
    try:
        learner = ConceptLearner(conn)
        learned = learner.stats()
        print(
            f"Понятий: {learned['concepts']} "
            f"(с объяснением: {learned['named']}), "
            f"связей: {learned['associations']}"
        )
        questions = learner.open_questions()
        print(f"Что её занимает: {len(questions)} вопросов")
        for item in questions[:5]:
            print(f"  — {item['text']} (тянет {item['pull']})")
        journal = stats(conn)
        print(
            f"Решений: {journal['decisions']}, с исходом: {journal['outcomes']}, "
            f"средний исход: {journal['mean_score']}"
        )
        schemas = load_schemas(conn)
        print(f"Схем последствий: {len(schemas)}")
        _print_verification_status(conn)
        reflection = conn.execute(
            "SELECT payload FROM machine_observations WHERE kind='deliberation' "
            "ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if reflection is not None:
            try:
                data = json.loads(reflection["payload"])
            except json.JSONDecodeError:
                data = {}
            if data:
                print(
                    f"Последнее размышление: {data.get('topic') or 'без темы'}; "
                    f"уверенность {float(data.get('confidence') or 0.0):.2f}"
                )
                if data.get("question"):
                    print(f"  — осталось непонятно: {data['question']}")
        core = CognitiveCore(cfg.cognition)
        print(core.context_summary(conn))
        _print_drift_status(conn)
        from .cognition.consequences import load_metrics

        consequence_metrics = load_metrics(cfg.root / cfg.cognition.consequences_model)
        from .cognition.speech import recent_reports

        speech = recent_reports(conn, limit=20)
        if speech:
            scores = [float(item.get("report", {}).get("score") or 0.0) for item in speech]
            warnings = sum(
                len(item.get("report", {}).get("warnings") or []) for item in speech
            )
            print(
                f"Соответствие речи состоянию: {sum(scores) / len(scores):.2f} "
                f"({len(speech)} реплик, предупреждений: {warnings})"
            )
        _print_speech_shadow_status(conn)
        print(
            "Модель последствий: "
            + (
                "готова (можно оценивать варианты)"
                if consequence_metrics.get("improved")
                else "нет подтверждённого улучшения"
            )
        )
        from .cognition.speech_model import load_metrics as load_speech_metrics

        speech_metrics = load_speech_metrics(
            cfg.root / cfg.cognition.speech_quality_model
        )
        print(
            "Модель качества речи: "
            + (
                "готова для rerank"
                if speech_metrics.get("improved")
                else "не включена (нет подтверждённого улучшения)"
            )
        )
        from .cognition.thought_critic import load_metrics as load_critic_metrics

        critic_metrics = load_critic_metrics(
            cfg.root / cfg.cognition.thought_critic_model
        )
        print(
            "Shadow-критик мыслей: "
            + (
                "готов (только наблюдение)"
                if critic_metrics.get("improved")
                else "не включён (нет подтверждённого улучшения)"
            )
        )
        print(
            "Обученный appraisal: "
            + ("включён" if cfg.cognition.learned_appraisal_enabled else "выключен (гейт)")
        )
    finally:
        conn.close()
    return 0


def _cognition_train_critic(args: argparse.Namespace) -> int:
    """Обучить shadow-критика только на завершённых проверках гипотез."""
    from .cognition.thought_critic import train
    from .db.db import connect, init_db

    load_env()
    cfg = load_config()
    out_path = (
        Path(args.out) if args.out else cfg.root / cfg.cognition.thought_critic_model
    )
    conn = connect(cfg.paths.db_file)
    init_db(conn)
    try:
        report = train(conn, out_path, min_examples=args.min_examples)
    finally:
        conn.close()
    if report is None:
        print("Пока мало завершённых проверок гипотез.")
        return 1
    print(f"Исходов: {report.examples} (проверка: {report.val_examples})")
    print(f"Accuracy: {report.accuracy:.3f}; наивно: {report.baseline_accuracy:.3f}")
    print(f"Brier: {report.brier:.3f}; наивно: {report.baseline_brier:.3f}")
    print(f"Артефакт: {report.path}")
    print(
        "Shadow-оценка включена."
        if report.improved
        else "Улучшение не доказано: оценка не используется."
    )
    return 0


def _cognition_train_speech(args: argparse.Namespace) -> int:
    """Обучить оценку качества её реплик по журналу speech_fidelity."""
    from .cognition.speech_model import train
    from .db.db import connect, init_db

    load_env()
    cfg = load_config()
    out_path = (
        Path(args.out)
        if args.out
        else cfg.root / cfg.cognition.speech_quality_model
    )
    conn = connect(cfg.paths.db_file)
    init_db(conn)
    try:
        report = train(conn, out_path, min_examples=args.min_examples)
    finally:
        conn.close()
    if report is None:
        print("Пока мало реплик с диагностикой: сначала нужен живой журнал.")
        return 1
    print(f"Реплик: {report.examples} (проверка: {report.val_examples})")
    print(f"MAE модели: {report.mae:.3f}")
    print(f"MAE наивного прогноза: {report.baseline_mae:.3f}")
    print(f"Артефакт: {report.path}")
    if report.improved:
        print("Модель лучше наивного прогноза: её можно использовать для rerank.")
    else:
        print("Модель не лучше наивного прогноза: rerank не включается.")
    return 0


def _cognition_consolidate(args: argparse.Namespace) -> int:
    """Перечитать опыт и показать, какие схемы она из него извлекла."""
    from .cognition.consolidation import consolidate, load_schemas
    from .db.db import connect, init_db

    load_env()
    cfg = load_config()
    conn = connect(cfg.paths.db_file)
    init_db(conn)
    try:
        result = consolidate(conn, min_support=args.min_support)
        print(
            f"Эпизодов: {result['examples']}, кандидатов: {result['candidates']}, "
            f"принято: {len(result['accepted'])}"
        )
        for schema in result["accepted"]:
            print(
                f"- {schema['action']} при {schema['label']}, "
                f"{schema['bucket_name']}={schema['bucket_value']}: "
                f"исход {schema['expected']:+.2f} "
                f"({schema['support']} примеров, доказательств: {len(schema['evidence'])})"
            )
        if not result["accepted"]:
            print("Пока нет схем: мало повторяющегося опыта или схемы не предсказывают.")
        else:
            print(f"Всего схем в памяти: {len(load_schemas(conn))}")
    finally:
        conn.close()
    return 0


def _cognition_train_consequences(args: argparse.Namespace) -> int:
    """Обучить предиктор «действие → исход» и показать, лучше ли он наивного."""
    from .cognition.consequences import train
    from .db.db import connect, init_db

    load_env()
    cfg = load_config()
    out_path = (
        Path(args.out)
        if args.out
        else cfg.root / cfg.cognition.consequences_model
    )
    conn = connect(cfg.paths.db_file)
    init_db(conn)
    try:
        report = train(conn, out_path, min_examples=args.min_examples)
    finally:
        conn.close()
    if report is None:
        print("Пока мало данных: журнал решений и исходов почти пуст.")
        return 1
    print(f"Пар: {report.examples} (проверка: {report.val_examples})")
    print(f"MAE модели: {report.mae:.3f}")
    print(f"MAE наивного прогноза: {report.baseline_mae:.3f}")
    print(f"Артефакт: {report.path}")
    if report.improved:
        print("Модель лучше наивного прогноза: её можно использовать в решениях.")
    else:
        print("Модель не лучше наивного прогноза: использовать её в решениях рано.")
    return 0


def _cognition_train(args: argparse.Namespace) -> int:
    """Обучить голову поверх замороженного энкодера и показать метрики."""
    from .cognition.train import train
    from .db.db import connect, init_db

    load_env()
    cfg = load_config()
    setup_logging(
        cfg.service.log_level,
        cfg.paths.logs_dir,
        cfg.service.log_max_chars,
        cfg.service.log_repeat_after,
    )

    out_path = (
        Path(args.out)
        if args.out
        else cfg.root / cfg.cognition.learned_appraisal_model
    )
    encoder = args.encoder or cfg.cognition.learned_appraisal_encoder
    data_dir = cfg.root / "data" / "cognition"
    paths = [Path(item) for item in args.data]
    if not paths:
        paths = sorted(data_dir.glob("*.jsonl"))
        # golden-set — проверочный, а не учебный: он не должен попасть в обучение.
        paths = [path for path in paths if "golden" not in path.name]
    if not paths:
        print(f"Нет данных: положите JSONL в {data_dir} или укажите --data")
        return 1

    conn = connect(cfg.paths.db_file)
    init_db(conn)
    candidate_path = out_path.with_suffix(".candidate.pt")
    try:
        report = train(
            conn=conn,
            paths=paths,
            out_path=candidate_path,
            encoder=encoder,
            epochs=args.epochs,
            lr=args.lr,
            val_share=args.val_share,
            seed=args.seed,
            min_per_label=args.min_per_label,
            threads=args.threads,
            trusted_min_precision=args.trusted_precision,
            trusted_min_support=args.trusted_support,
            resume_path=Path(args.resume) if args.resume else None,
            include_legacy_emotions=bool(args.include_legacy_emotions),
        )
    finally:
        conn.close()
    if report is None:
        print("Данных слишком мало: нужно хотя бы 8 примеров и 2 метки")
        return 1

    print(f"Примеров: {report.examples} (проверка: {report.val_examples})")
    print(f"Меток: {report.labels}")
    print(f"Accuracy: {report.accuracy:.3f}")
    print(f"Macro-F1: {report.macro_f1:.3f}")
    print(f"MAE значимости: {report.significance_mae:.3f}")
    print(
        "Доверенные метки: "
        + (", ".join(report.trusted_labels) if report.trusted_labels else "пока нет")
    )
    weakest = sorted(
        report.per_label.items(), key=lambda item: item[1]["f1"]
    )[:5]
    for label, stats in weakest:
        print(
            f"  слабее всех: {label} — f1 {stats['f1']:.2f}, "
            f"поддержка {int(stats['support'])}"
        )

    if not args.gate:
        _promote(candidate_path, out_path)
        print(f"Артефакт: {out_path}")
        return 0

    from .cognition.gate import decide, evaluate_golden
    from .cognition.learned import metrics_path

    golden = cfg.root / "tests" / "fixtures" / "appraisal_golden.jsonl"
    candidate_report = evaluate_golden(
        candidate_path,
        golden,
        min_confidence=cfg.cognition.learned_appraisal_min_confidence,
        min_margin=cfg.cognition.learned_appraisal_min_margin,
        threads=cfg.cognition.learned_appraisal_threads,
    )
    active_report = (
        evaluate_golden(
            out_path,
            golden,
            min_confidence=cfg.cognition.learned_appraisal_min_confidence,
            min_margin=cfg.cognition.learned_appraisal_min_margin,
            threads=cfg.cognition.learned_appraisal_threads,
        )
        if out_path.exists()
        else None
    )
    decision = decide(
        candidate_report,
        active_report,
        min_answered=args.min_answered,
        min_accuracy=args.min_accuracy,
    )
    print(
        "Гейт: кандидат решил "
        f"{candidate_report.answered} из {candidate_report.total}, "
        f"точен {candidate_report.correct} ({candidate_report.accuracy:.2f})"
    )
    if active_report is not None and active_report.loaded:
        print(
            "Гейт: активная модель — "
            f"{active_report.answered} решений, точность {active_report.accuracy:.2f}"
        )
    if decision.passed:
        _promote(candidate_path, out_path)
        print(f"Артефакт: {out_path} (кандидат прошёл гейт)")
        return 0
    print("Кандидат отклонён гейтом, активная модель сохранена:")
    for reason in decision.reasons:
        print(f"  — {reason}")
    candidate_path.unlink(missing_ok=True)
    metrics_path(candidate_path).unlink(missing_ok=True)
    return 3


def _promote(candidate: Path, active: Path) -> None:
    """Заменить действующий артефакт кандидатом — атомарно."""
    import os

    from .cognition.learned import metrics_path

    active.parent.mkdir(parents=True, exist_ok=True)
    os.replace(candidate, active)
    source_metrics = metrics_path(candidate)
    if source_metrics.exists():
        os.replace(source_metrics, metrics_path(active))


def _build_parser() -> argparse.ArgumentParser:
    """Разбор командной строки: все подкоманды и их ключи."""
    parser = argparse.ArgumentParser(prog="companion", description="ИИ-компаньон")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command")

    _add_serve_command(sub)
    _add_info_command(sub)
    _add_backup_command(sub)
    _add_memory_check_command(sub)
    _add_probe_command(sub)
    _add_reset_command(sub)
    _add_cleanup_command(sub)
    _add_profile_command(sub)
    _add_audit_command(sub)
    _add_quality_command(sub)
    _add_cognition_train_command(sub)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 1
    return int(args.func(args) or 0)


def _collect_profile_files(args: argparse.Namespace) -> list[Path] | None:
    """Собрать картинки-опоры из папок и отдельных файлов.

    None — опоры не собраны (причина уже напечатана).
    """
    files: list[Path] = []
    for folder in args.dir or []:
        root = Path(folder)
        if not root.is_dir():
            print(f"Папки нет: {root}")
            return None
        found = sorted(
            path
            for path in root.iterdir()
            if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES
        )
        if args.limit > 0:
            found = found[: int(args.limit)]
        files.extend(found)
    for item in args.file or []:
        path = Path(item)
        if not path.is_file():
            print(f"Файла нет: {path}")
            return None
        files.append(path)
    if not files:
        print("Нечего добавлять: ни одной картинки.")
        return None
    return files


def _resolve_profile_id(conn: sqlite3.Connection, args: argparse.Namespace) -> int | None:
    """Найти образ или создать его.

    Образ с таким именем уже есть — дополняем его, а не плодим копии.
    None — образ не создался (причина уже напечатана).
    """
    from .memory.profiles import create_profile

    name = str(args.name or "").strip()
    if name:
        existing = conn.execute(
            "SELECT id FROM character_profiles WHERE name = ?", (name,)
        ).fetchone()
        if existing is not None:
            profile_id = int(existing["id"])
            print(f"Образ «{name}» уже есть (#{profile_id}) — добавляю опоры в него.")
            return profile_id
    created = create_profile(conn, name, str(args.note or ""), str(args.kind or "person"))
    if not created.get("ok"):
        print(f"Образ не создался: {created.get('reason', 'неизвестно')}")
        return None
    return int(created["id"])


def _describe_profile_images(cfg: AppConfig, files: list[Path]) -> dict[str, str]:
    """Описать картинки моделью зрения, чтобы в памяти были слова."""
    import asyncio

    from .channels.attachments import DESCRIBE_ASK
    from .llm.router import Router

    descriptions: dict[str, str] = {}
    router = Router(cfg)
    for path in files:
        text = asyncio.run(router.describe_image("vision_describe", path.read_bytes(), DESCRIBE_ASK))
        if text:
            descriptions[str(path)] = text.strip()
    print(f"Описано картинок: {len(descriptions)} из {len(files)}")
    return descriptions


def _profile_add(args: argparse.Namespace) -> int:
    """Завёлся новый образ: положить в него картинки-опоры."""
    from .db.db import connect, init_db
    from .memory.profiles import get_profile, import_references

    load_env()
    cfg = load_config()
    setup_logging(
        cfg.service.log_level,
        cfg.paths.logs_dir,
        cfg.service.log_max_chars,
        cfg.service.log_repeat_after,
    )

    files = _collect_profile_files(args)
    if files is None:
        return 1

    conn = connect(cfg.paths.db_file)
    init_db(conn)
    try:
        profile_id = _resolve_profile_id(conn, args)
        if profile_id is None:
            return 1

        descriptions: dict[str, str] = {}
        if args.describe:
            descriptions = _describe_profile_images(cfg, files)

        result = import_references(
            conn, profile_id, files, descriptions=descriptions
        )
        profile = get_profile(conn, profile_id) or {}
        print(f"Образ: {profile.get('display_name', profile_id)} (вид: {profile.get('kind', '?')})")
        print(f"Опор добавлено: {len(result.get('added') or [])}")
        print(f"Опор всего: {result.get('references', 0)}")
        for line in result.get("failed") or []:
            print(f"  не вышло: {line}")
        return 0 if result.get("ok") else 1
    finally:
        conn.close()


def _profile_list(args: argparse.Namespace) -> int:
    """Какие образы заведены и на каких картинках они держатся."""
    from .db.db import connect, init_db
    from .memory.profiles import list_profiles

    load_env()
    cfg = load_config()
    conn = connect(cfg.paths.db_file)
    init_db(conn)
    try:
        items = list_profiles(conn)
        if not items:
            print("Образов нет.")
            return 0
        for item in items:
            print(f"#{item['id']} {item['display_name']} [{item['kind_name']}]")
            if item.get("note"):
                print(f"    заметка: {item['note']}")
            if item.get("palette"):
                print(f"    гамма: {item['palette']}")
            for ref in item["references"]:
                flags = []
                if not ref.get("has_vector"):
                    flags.append("без отпечатка")
                if not ref.get("has_palette"):
                    flags.append("без палитры")
                suffix = f" ({', '.join(flags)})" if flags else ""
                print(f"    - #{ref['image_id']} {ref['description'][:70]}{suffix}")
        return 0
    finally:
        conn.close()


def _profile_check(args: argparse.Namespace) -> int:
    """Кому похож файл: тот образ и есть ответ."""
    from .db.db import connect, init_db
    from .memory.profiles import check_file

    load_env()
    cfg = load_config()
    conn = connect(cfg.paths.db_file)
    init_db(conn)
    try:
        result = check_file(conn, Path(args.file))
        if not result.get("ok"):
            print(f"Проверить не вышло: {result.get('reason', 'неизвестно')}")
            return 1
        checks = result.get("checks") or []
        if not checks:
            print("Образов нет: сравнивать не с чем.")
            return 0
        for item in checks:
            mark = "СОВПАЛО" if item.get("matched") else "нет"
            print(
                f"{mark:<8} {item['profile_name']} [{item['profile_kind']}] "
                f"близость={item.get('score')} запас={item.get('gap')} "
                f"палитра={item.get('palette_score')}"
            )
        return 0
    finally:
        conn.close()


def _backup(args: argparse.Namespace) -> int:
    """Копия базы: вместе с журналом, иначе часть данных теряется."""
    from .backup import backup_now, list_backups

    load_env()
    cfg = load_config()
    if args.list:
        items = list_backups(cfg.root)
        if not items:
            print("Копий нет.")
            return 0
        for item in items:
            print(f"  {item['when']}  {item['size_mb']} МБ  {item['file']}")
        return 0
    target = backup_now(cfg.root, keep=int(args.keep))
    print(f"Готово: {target}")
    return 0


def _reset(args: argparse.Namespace) -> int:
    from .db.db import connect, init_db
    from .reset import reset_state

    load_env()
    cfg = load_config()
    setup_logging(
        cfg.service.log_level,
        cfg.paths.logs_dir,
        cfg.service.log_max_chars,
        cfg.service.log_repeat_after,
    )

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


def _cleanup(args: argparse.Namespace) -> int:
    """Уборка по возрасту: журнал вызовов, мусор, загрузки, таблицы.

    Обычно это делает ночной сон, но иногда нужно руками: например, перед
    копией проекта. `--dry-run` показывает, что уйдёт, и ничего не трогает.
    """
    from .db.db import connect, init_db
    from .memory.cleanup import (
        prune_activities,
        prune_files,
        prune_machine_observations,
        prune_tool_audit,
    )

    load_env()
    cfg = load_config()
    setup_logging(
        cfg.service.log_level,
        cfg.paths.logs_dir,
        cfg.service.log_max_chars,
        cfg.service.log_repeat_after,
    )

    audit = cfg.tool_policy.get("audit") or {}
    audit_days = int(audit.get("keep_days", 0) or 0)
    activities_days = int(cfg.memory.keep_activities_days)
    observations_days = int(cfg.memory.keep_machine_observations_days)
    print(
        f"Журнал вызовов: старше {audit_days} дн.  "
        f"Мусор: старше {cfg.paths.trash_keep_days} дн.  "
        f"Загрузки: старше {cfg.paths.downloads_keep_days} дн.  "
        f"Активность: старше {activities_days} дн.  "
        f"Наблюдения: старше {observations_days} дн."
    )

    conn = connect(cfg.paths.db_file)
    init_db(conn)
    try:
        if args.dry_run:
            old = conn.execute(
                "SELECT COUNT(*) AS c FROM tool_audit WHERE ts < ?",
                (db_ts(datetime.now(UTC) - timedelta(days=audit_days)),),
            ).fetchone()
            print(f"  записей журнала уйдёт: {int(old['c'] if old else 0)}")
            for label, table, days in (
                ("активности", "activities", activities_days),
                ("наблюдений", "machine_observations", observations_days),
            ):
                count = _count_rows_older_than(conn, table, days)
                print(f"  записей {label} уйдёт: {count}")
        else:
            print(f"  записей журнала убрано: {prune_tool_audit(conn, audit_days)}")
            print(
                "  записей активности убрано: "
                f"{prune_activities(conn, activities_days)}"
            )
            print(
                "  записей наблюдений убрано: "
                f"{prune_machine_observations(conn, observations_days)}"
            )
    finally:
        conn.close()

    for label, folder, days in (
        ("мусора", cfg.paths.trash_dir, cfg.paths.trash_keep_days),
        ("загрузок", cfg.paths.downloads_dir, cfg.paths.downloads_keep_days),
    ):
        if args.dry_run:
            count = _count_older_than(folder, days)
            print(f"  файлов {label} уйдёт: {count}")
        else:
            print(f"  файлов {label} убрано: {prune_files(folder, days)}")
    return 0


def _count_rows_older_than(conn: sqlite3.Connection, table: str, days: int) -> int:
    """Сколько записей в таблице старше срока: для `--dry-run` ничего не трогаем."""
    if days <= 0 or table not in ("activities", "machine_observations"):
        return 0
    cutoff = db_ts(datetime.now(UTC) - timedelta(days=days))
    row = conn.execute(
        f"SELECT COUNT(*) AS c FROM {table} WHERE ts < ?",
        (cutoff,),
    ).fetchone()
    return int(row["c"] if row else 0)


def _count_older_than(folder: Path, days: int) -> int:
    """Сколько файлов в папке старше срока: для `--dry-run` ничего не трогаем."""
    if days <= 0 or not Path(folder).exists():
        return 0
    cutoff = (datetime.now(UTC) - timedelta(days=days)).timestamp()
    total = 0
    for entry in Path(folder).rglob("*"):
        try:
            if entry.is_symlink() or not entry.is_file():
                continue
            if entry.stat().st_mtime < cutoff:
                total += 1
        except OSError:
            continue
    return total


def _memory_check(args: argparse.Namespace) -> int:
    """Учебник по его словам: перечитать и сравнить с тем, что она вывела."""
    import asyncio
    import tempfile

    from .db.db import connect, init_db
    from .llm.router import Router
    from .memory.check import build_from_db, dataset_path, load_cases, run_case, save_cases

    load_env()
    cfg = load_config()
    setup_logging(
        cfg.service.log_level,
        cfg.paths.logs_dir,
        cfg.service.log_max_chars,
        cfg.service.log_repeat_after,
    )

    conn = connect(cfg.paths.db_file)
    init_db(conn)
    path = Path(args.dataset) if args.dataset else dataset_path(cfg.root)
    try:
        router = Router(cfg)
        router.load_probes(conn)
        router.bind_usage(conn)
        if args.build:
            case = asyncio.run(build_from_db(conn, router, messages=int(args.messages)))
            save_cases(path, [case])
            print(f"Набор собран: {path}")
            print(f"  его реплик: {len(case.messages)}")
            print(f"  фактов, которые из них выходят: {len(case.expected)}")
            for item in case.expected[:12]:
                print(f"    - {item['text'][:100]}")
            return 0

        cases = load_cases(path)
        if not cases:
            print(f"Набора нет: {path}")
            print("Собери его: python -m companion memory-check --build")
            return 1

        failed = 0
        with tempfile.TemporaryDirectory() as tmp:
            for case in cases:
                report = asyncio.run(run_case(router, case, Path(tmp)))
                share = report.get("share")
                status = "ок" if report["ok"] else "НЕ СОВПАЛО"
                print(f"\n[{status}] {report['name']}" + (f" (совпало {share})" if share is not None else ""))
                print(f"  пропало: {len(report['missing'])}, лишнего: {len(report['extra'])}")
                for text in report["missing"]:
                    print(f"  не вывела: {text[:120]}")
                for text in report["extra"][:5]:
                    print(f"  вывела лишнее: {text[:120]}")
                if not report["ok"]:
                    failed += 1
        print(f"\nСлучаев: {len(cases)}, с расхождениями: {failed}")
        return 1 if failed else 0
    finally:
        conn.close()


def _purge_old_corrections(cfg: AppConfig, conn: sqlite3.Connection) -> None:
    """Убрать старые пометки «перекрыт»: это не факты, а записи о работе с памятью.

    Раньше они копились и она сама их пересказывала.
    """
    from .memory.dream import Dreamer

    dreamer = Dreamer(cfg, conn, router=None)
    corrections = dreamer._purge_corrections()
    if corrections:
        print(f"Убрано старых пометок о перекрытии: {corrections}")


def _lexical_duplicate_groups(facts: list[dict]) -> list[tuple[int, list[int]]]:
    """Дубли по словам: одинаковые слова — одинаковый факт."""
    from .memory.audit import pick_keeper, plan

    dupe_plan = plan(facts)
    groups: list[tuple[int, list[int]]] = []
    for group in dupe_plan["groups"]:
        keeper = pick_keeper(facts, group)
        groups.append((keeper, [int(item) for item in group if int(item) != keeper]))
    print(f"Дублей по словам: {sum(len(dups) for _, dups in groups)}")
    return groups


def _make_auditor(cfg: AppConfig, conn: sqlite3.Connection, tiers: Any) -> Any:
    """Модель-аудитор: с теми же пробами и счётчиками, что у живого сервиса."""
    from .llm.router import Router
    from .memory.audit import MemoryAuditor

    router = Router(cfg)
    router.load_probes(conn)
    router.bind_usage(conn)
    return MemoryAuditor(router, tiers)


def _collect_audit_evidence(
    conn: sqlite3.Connection, survivors: list[dict], no_evidence: bool
) -> dict | None:
    """Свидетельства: его собственные слова и то, что открывалось у него на экране.

    Без них модель судит о фактах по одному тексту — и выдумки проходят
    как правда.
    """
    if no_evidence:
        return None
    from .memory.evidence import collect as collect_evidence

    evidence = collect_evidence(conn, survivors)
    unproven = [fid for fid, ev in evidence.items() if not ev.grounded]
    print(f"Свидетельств собрано для {len(evidence)} фактов, без опоры: {len(unproven)}")
    for fact_id in sorted(unproven):
        text = next((str(f["text"]) for f in survivors if int(f["id"]) == fact_id), "")
        print(f"  без опоры #{fact_id}: {text[:120]}")
    return evidence


def _merge_duplicate_groups(
    auditor: Any,
    survivors: list[dict],
    groups: list[tuple[int, list[int]]],
    human_groups: list[tuple[int, list[int]]] | None,
) -> list[tuple[int, list[int]]]:
    """Смысловые дубли: слова разные, смысл один — их видно только глазами.

    Если человек задал слияния сам, модель тут не нужна.
    """
    import asyncio

    if human_groups is None:
        semantic = asyncio.run(auditor.find_duplicates(survivors))
        for group in semantic:
            keeper = int(group["keeper"])
            duplicates = [int(item) for item in group["duplicates"]]
            if not duplicates:
                continue
            groups.append((keeper, duplicates))
            print(f"  смысловой дубль: оставляем #{keeper}, убираем {duplicates}")
    else:
        for keeper, duplicates in human_groups:
            groups.append((keeper, duplicates))
            print(f"  слияние вручную: оставляем #{keeper}, убираем {duplicates}")
    return groups


def _print_audit_plan(
    survivors: list[dict],
    decisions: dict[int, dict],
    final_groups: list[tuple[int, list[int]]],
) -> None:
    """Показать план разбора: что убрать и что оставить."""
    from .memory.audit import final_text

    print("\nПлан (ничего не применено):")
    for fact in survivors:
        decision = decisions.get(int(fact["id"]))
        if not decision:
            continue
        mark = "удалить" if decision["action"] == "drop" else "оставить"
        line = (
            f"  #{fact['id']} {mark} важность {decision['importance']:.2f} "
            f"кто={decision['subject']} — {decision['reason']}"
        )
        print(line)
        new_text = final_text(str(fact["text"]), decision)
        if new_text != str(fact["text"]):
            print(f"      было: {fact['text']}")
            print(f"      стало: {new_text}")
    for keeper, dups in final_groups:
        for fact_id in dups:
            print(f"  #{fact_id} удалить — дубль (остаётся #{keeper})")


def _confirm_audit(yes: bool) -> bool:
    """Спросить разрешение: разбор удаляет факты, и отменить его потом нельзя."""
    if yes:
        return True
    print("\nЭто удалит лишние, выдуманные и ошибочные факты, остальные переоценит.")
    answer = input("Точно? (yes/no) ").strip().lower()
    if answer not in {"yes", "y", "да"}:
        print("Не трогаю.")
        return False
    return True


def _print_audit_report(report: dict) -> None:
    """Итог разбора: что осталось, что убрано и почему."""
    print("\nГотово.")
    print(f"  оставлено : {report['kept']}")
    print(f"  удалено   : {report['dropped']}")
    print(f"  переоценено: {report['rescaled']}")
    print(f"  исправлено: {report['rewritten']}")
    for fact_id, reason in sorted(report["reasons"].items()):
        print(f"  #{fact_id}: {reason}")


def _memory_audit(args: argparse.Namespace) -> int:
    """Разбор накопленной памяти: дубли, важность, «кто», выдумки."""
    import asyncio

    from .db.db import connect, init_db
    from .memory.audit import (
        AUDIT_BATCH,
        EVIDENCE_BATCH,
        apply_decisions,
        reconcile_duplicates,
    )
    from .memory.store import list_facts

    load_env()
    cfg = load_config()
    setup_logging(
        cfg.service.log_level,
        cfg.paths.logs_dir,
        cfg.service.log_max_chars,
        cfg.service.log_repeat_after,
    )

    conn = connect(cfg.paths.db_file)
    init_db(conn)
    try:
        # Сначала убираем старые пометки «перекрыт»: это не факты, а записи
        # о работе с памятью. Раньше они копились и она сама их пересказывала.
        _purge_old_corrections(cfg, conn)

        facts = list_facts(conn, limit=2000)
        tiers = cfg.memory.tiers()
        print(f"Фактов в памяти: {len(facts)}")
        if not facts:
            print("Нечего разбирать.")
            return 0

        # Дубли: сначала очевидные (слова совпадают), потом смысловые (слова
        # разные, смысл один — их видно только глазами).
        groups = _lexical_duplicate_groups(facts)
        survivors = [
            f
            for f in facts
            if not any(int(f["id"]) in dups for _, dups in groups)
        ]
        auditor = _make_auditor(cfg, conn, tiers)

        evidence = _collect_audit_evidence(conn, survivors, args.no_evidence)

        decisions = asyncio.run(
            auditor.audit(
                survivors,
                batch=EVIDENCE_BATCH if evidence else AUDIT_BATCH,
                evidence=evidence,
            )
        )
        print(f"Решений получено: {len(decisions)} из {len(survivors)}")

        decisions, human_groups = _apply_overrides(decisions, args.override)
        groups = _merge_duplicate_groups(auditor, survivors, groups, human_groups)

        # Кто останется в группе дублей: модель могла собираться удалить
        # хранителя — тогда остаётся следующий, и знание не пропадает.
        final_groups = reconcile_duplicates(
            facts, decisions, groups, strict=human_groups is not None
        )

        if args.dry_run:
            _print_audit_plan(survivors, decisions, final_groups)
            return 0

        if not _confirm_audit(args.yes):
            return 1

        report = apply_decisions(
            conn,
            facts,
            decisions,
            duplicates=final_groups,
            tiers=tiers,
        )
        _print_audit_report(report)
        _save_audit_report(conn, report)
        return 0
    finally:
        conn.close()


def _apply_overrides(
    decisions: dict[int, dict], path: str | None
) -> tuple[dict[int, dict], list[tuple[int, list[int]]] | None]:
    """Ручные правки к решениям модели: у человека последнее слово.

    Файл — json вида:
      {"facts": {"137": {"action": "keep", "importance": 0.6}},
       "groups": [{"keeper": 209, "duplicates": [182]}]}

    «facts» заменяет решение модели по указанным фактам; текст из правки
    применяется как есть — это решение человека, а не модели. «groups» задаёт
    точный список слияний и заменяет размышления модели о дублях.
    """
    if not path:
        return decisions, None
    import json
    from pathlib import Path

    source = Path(path)
    if not source.exists():
        print(f"Файл правок не найден: {source}")
        return decisions, None
    payload = json.loads(source.read_text(encoding="utf-8")) or {}
    for key, value in (payload.get("facts") or {}).items():
        fact_id = int(key)
        current = dict(decisions.get(fact_id) or {})
        if "action" in value:
            current["action"] = "drop" if str(value["action"]) == "drop" else "keep"
        if "importance" in value:
            current["importance"] = max(0.0, min(1.0, float(value["importance"])))
        if "subject" in value:
            from .memory.audit import subject_of

            current["subject"] = subject_of(value["subject"])
        if "text" in value:
            current["text"] = str(value["text"])
            current["manual"] = True
        if "reason" in value:
            current["reason"] = str(value["reason"])
        current.setdefault("reason", "правка вручную")
        decisions[fact_id] = current
        print(f"  правка вручную: #{fact_id} — {current.get('reason')}")

    groups: list[tuple[int, list[int]]] | None = None
    if payload.get("groups") is not None:
        groups = [
            (int(item["keeper"]), [int(fid) for fid in item.get("duplicates") or []])
            for item in payload["groups"]
        ]
        print(f"  слияний задано вручную: {len(groups)}")
    return decisions, groups


def _save_audit_report(conn: sqlite3.Connection, report: dict) -> None:
    """Оставить разбор в базе: что и почему убрали."""
    import json
    from datetime import UTC, datetime

    from .db.db import set_kv

    payload = {
        "kept": report.get("kept", 0),
        "dropped": report.get("dropped", 0),
        "rescaled": report.get("rescaled", 0),
        "rewritten": report.get("rewritten", 0),
        "reasons": report.get("reasons", {}),
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    set_kv(conn, "memory.audit.report", json.dumps(payload, ensure_ascii=False))


def _probe(args: argparse.Namespace) -> int:
    import asyncio
    import json

    from .db.db import connect, init_db
    from .llm.probe import aliases_to_probe, run_probes

    load_env()
    cfg = load_config()
    setup_logging(
        cfg.service.log_level,
        cfg.paths.logs_dir,
        cfg.service.log_max_chars,
        cfg.service.log_repeat_after,
    )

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


def _quality_scenario(args: argparse.Namespace) -> int:
    """Прогнать день через ядро дважды и сравнить состояние.

    Критерий фазы «Качество и регрессии» — повторные прогоны не ломают
    личность. Поэтому день прогоняется на двух чистых базах: если отпечатки
    состояния разошлись, что-то в ядре зависит от случайности.
    """
    import asyncio

    from .db.db import connect, init_db
    from .quality.scenario import run_day, scenario_config

    load_env()
    cfg = load_config()
    setup_logging(
        cfg.service.log_level,
        cfg.paths.logs_dir,
        cfg.service.log_max_chars,
        cfg.service.log_repeat_after,
    )

    work_dir = cfg.paths.data_dir / "quality"
    work_dir.mkdir(parents=True, exist_ok=True)
    run_cfg = scenario_config(cfg)

    snapshots = []
    for index in (1, 2):
        conn = connect(work_dir / f"scenario-{index}.db")
        init_db(conn)
        try:
            snapshots.append(asyncio.run(run_day(run_cfg, conn)))
        finally:
            conn.close()

    first, second = snapshots
    print(f"Ходов в дне: {len(first.turns)}")
    print(f"Сообщений в базе: {first.messages}")
    print(f"Эмоция после дня: {first.emotion.get('label')} ({first.emotion.get('intensity')})")
    print(f"Фактов: {len(first.facts)}, мыслей: {len(first.thoughts)}, журнал: {len(first.activities)}")
    print(f"Отпечаток прогона 1: {first.fingerprint()}")
    print(f"Отпечаток прогона 2: {second.fingerprint()}")
    same = first.fingerprint() == second.fingerprint()
    print("Прогоны совпали" if same else "Прогоны разошлись — личность неустойчива")

    report = work_dir / "scenario.json"
    report.write_text(
        json.dumps(
            {
                "first": first.as_dict(),
                "second": second.as_dict(),
                "same": same,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Снимок состояния: {report}")
    return 0 if same else 1


def _quality_regression(args: argparse.Namespace) -> int:
    """Проверить банк эталонов и, по желанию, живую модель."""
    import asyncio

    from .quality.regression import check_examples, load_examples, run_replicas

    load_env()
    cfg = load_config()
    setup_logging(
        cfg.service.log_level,
        cfg.paths.logs_dir,
        cfg.service.log_max_chars,
        cfg.service.log_repeat_after,
    )

    examples = load_examples(cfg)
    problems = check_examples(cfg)
    print(f"Эталонов проверено: {len(examples)}, замечаний: {len(problems)}")
    for problem in problems:
        print(f"  строка {problem.line}: {problem.reason} — «{problem.situation}»")
    if not problems:
        print("Банк эталонов в порядке.")

    if not getattr(args, "live", False):
        return 0 if not problems else 1

    work_dir = cfg.paths.data_dir / "quality"
    work_dir.mkdir(parents=True, exist_ok=True)
    out = work_dir / "regression.json"
    report = asyncio.run(
        run_replicas(cfg, replicas=max(1, int(args.replicas)), out_path=out)
    )
    print(f"Живой прогон: {len(report['runs'])} копий по {len(report['probes'])} ситуациям")
    print(f"Отчёт: {out}")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())