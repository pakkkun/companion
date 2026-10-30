"""Пробы возможностей моделей.

Каталог обещает одно, реальность — другое: бесплатные модели меняются, часть из них
уже помечена deprecated, качество tool-calling и русского языка никто не публикует.
Поэтому перед использованием модель коротко «прощупывается», результат пишется в БД,
а роутер выкидывает из ротации то, что не прошло.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from typing import Any

import httpx

from ..config import AppConfig
from .client import (
    BaseClient,
    LLMAuthError,
    LLMBadOutput,
    LLMError,
    ModelSpec,
    build_client,
)
from .router import PROBE_ROLE, BudgetExceeded, Router, Usage

log = logging.getLogger(__name__)

_SAMPLE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "mood": {"type": "string"},
        "intensity": {"type": "number"},
    },
    "required": ["mood", "intensity"],
}

_PROBE_PROMPT = "Пользователь написал: «ты сегодня пропала». Кратко опиши её состояние."


async def _check_reachable(client: BaseClient) -> tuple[bool, float]:
    start = time.perf_counter()
    try:
        # 64 токена, а не 16: у reasoning-моделей весь маленький лимит уходит
        # в размышления, и «ответь одним словом» возвращается пустым — модель
        # выглядит недоступной, хотя отвечает.
        await client.complete(
            [{"role": "user", "content": "Ответь одним словом: ок"}], {"max_tokens": 64}
        )
        return True, (time.perf_counter() - start) * 1000
    except Exception as exc:  # noqa: BLE001 — проба не должна падать на одной модели
        log.debug("reachable: %s", exc)
        return False, (time.perf_counter() - start) * 1000


async def _check_stream(client: BaseClient, max_tokens: int = 600) -> dict[str, Any]:
    """Идёт ли поток. Две попытки: шлюз иногда отвечает пустым — это не приговор.

    Один сбой сети или пустой ответ не должен отстранять модель на половину
    суток: в цепочке может не остаться никого, и роль будет каждый ход
    начинать с «все модели отстранены».
    """
    last: dict[str, Any] = {}
    for attempt in range(1, 3):
        try:
            chunks: list[str] = []
            start = time.perf_counter()
            async for piece in client.stream_chat(
                [{"role": "user", "content": "Напиши три короткие фразы про погоду."}],
                # У reasoning-моделей при малом лимите весь ответ уходит в
                # размышления, и проба решает, что модель молчит. Лимит — из
                # models.yaml, потому что у разных моделей он разный.
                {"max_tokens": int(max_tokens)},
            ):
                chunks.append(piece)
            last = {
                "ok": len(chunks) >= 2,
                "chunks": len(chunks),
                "attempts": attempt,
                "first_token_ms": (time.perf_counter() - start) * 1000,
            }
            if last["ok"]:
                return last
        except Exception as exc:  # noqa: BLE001 - стрим мог упасть как угодно
            log.debug("stream (%s/%s): %s", attempt, 2, exc)
            last = {"ok": False, "error": type(exc).__name__, "attempts": attempt}
    return last


async def _check_json_schema(
    client: BaseClient, attempts: int = 3, min_ratio: float = 0.8
) -> dict[str, Any]:
    valid = 0
    for _ in range(attempts):
        try:
            await client.structured(
                [{"role": "user", "content": _PROBE_PROMPT}], _SAMPLE_SCHEMA, retries=0
            )
            valid += 1
        except LLMBadOutput:
            pass
        except LLMError:
            pass
    # Порог — из models.yaml: сколько ответов должно быть разобрано, чтобы
    # модель считалась годной для JSON.
    ratio = valid / max(1, attempts)
    return {"ok": ratio >= float(min_ratio), "valid": valid, "attempts": attempts, "ratio": ratio}


async def _check_tool_plan(
    client: BaseClient, attempts: int = 3, min_ratio: float = 0.66
) -> dict[str, Any]:
    """Модель должна уметь вернуть план действий строго по схеме."""
    schema = {
        "type": "object",
        "properties": {
            "action": {"type": "string"},
            "args": {"type": "object"},
        },
        "required": ["action", "args"],
    }
    valid = 0
    for _ in range(attempts):
        try:
            await client.structured(
                [
                    {
                        "role": "user",
                        "content": "Пользователь попросил открыть папку с загрузками. Составь план.",
                    }
                ],
                schema,
                retries=1,
            )
            valid += 1
        except Exception as exc:  # noqa: BLE001 - один неудачный план не отменяет пробу
            log.debug("tool_plan: %s", exc)
    ratio = valid / max(1, attempts)
    return {
        "ok": ratio >= float(min_ratio),
        "valid": valid,
        "attempts": attempts,
        "ratio": ratio,
    }


async def _check_systemone(client: BaseClient) -> dict[str, Any]:
    try:
        data = await client.evaluate(
            state="Пользователь не отвечал три дня.",
            questions={
                "trouble": {
                    "type": "noul",
                    "instructions": "Испытывает ли она дискомфорт?",
                }
            },
        )
        return {"ok": bool(data), "sample": data}
    except Exception as exc:  # noqa: BLE001 - пример ответа не критичен
        return {"ok": False, "error": type(exc).__name__}


async def check_catalog(config: AppConfig, timeout_s: float = 5.0) -> dict[str, Any]:
    """Сверить модели из ролей с тем, что реально отдаёт провайдер.

    Каталог — единственный честный список: если модели нет в /v1/models,
    шлюз ответит 400 на каждый запрос, и роль будет падать в каскад на каждой
    реплике. Проверка best-effort: шлюз может быть ещё недоступен, и это не
    повод не стартовать.

    Чьи провайдеры сверять — задаёт probe.catalog_providers. Пусто — все
    http-провайдеры, чьи модели стоят в ролях.
    """
    router = Router(config)
    probe_cfg = config.models.get("probe") or {}
    only = {str(name) for name in (probe_cfg.get("catalog_providers") or [])}

    expected: dict[str, str] = {}
    by_base: dict[str, list[tuple[str, str]]] = {}
    targets: dict[str, ModelSpec] = {}
    for role_spec in config.role_models().values():
        for alias in [role_spec.get("primary"), *(role_spec.get("fallbacks") or [])]:
            if not alias:
                continue
            try:
                spec = router.spec_for(alias)
            except KeyError:
                continue
            if spec.transport != "http":
                continue
            if only:
                model = config.model_alias(alias)
                if str(model.get("provider") or "") not in only:
                    continue
            expected[alias] = spec.id
            # Каждый провайдер сверяется по своему адресу и своему ключу.
            by_base.setdefault(spec.base_url, []).append((alias, spec.id))
            targets[spec.base_url] = spec

    if not expected:
        return {"ok": True, "checked": 0, "missing": []}

    missing: set[str] = set()
    available: set[str] = set()
    errors: dict[str, str] = {}
    for base_url, wanted in by_base.items():
        spec = targets[base_url]
        url = base_url.rstrip("/") + "/models"
        headers = {"Authorization": f"Bearer {_key(spec)}"}
        try:
            async with httpx.AsyncClient(timeout=timeout_s) as client:
                resp = await client.get(url, headers=headers)
                resp.raise_for_status()
                payload = resp.json()
        except Exception as exc:  # noqa: BLE001 - проверка не должна мешать старту
            log.info("Каталог %s не проверен: %s", base_url, exc)
            errors[base_url] = str(exc)
            continue

        data = payload.get("data") if isinstance(payload, dict) else payload
        served = {
            str(item.get("id") or "")
            for item in (data or [])
            if isinstance(item, dict) and item.get("id")
        }
        available |= served
        missing |= {f"{alias}={model_id}" for alias, model_id in wanted if model_id not in served}

    if missing:
        log.warning(
            "В каталоге провайдера нет моделей из ролей: %s. Шлюз ответит 400, "
            "и роль будет каждый раз падать в каскад.",
            ", ".join(sorted(missing)),
        )
    elif not errors:
        log.info("Каталог моделей сверен: все %s моделей на месте", len(expected))
    return {
        "ok": not missing and not errors,
        "checked": len(expected),
        "missing": sorted(missing),
        "available": sorted(available),
        "errors": errors,
    }


async def probe_model(
    config: AppConfig,
    alias: str,
    *,
    skip_vision: bool = True,
    usage: Usage | None = None,
) -> dict[str, Any]:
    """Прогнать набор проверок и вернуть детали (без записи в БД).

    usage — счётчик квоты: проба шлёт провайдеру настоящие запросы, и их
    расход должен быть виден, а не прятаться в фоне.
    """
    details, requests = await _probe_model(config, alias, skip_vision=skip_vision)
    if usage is not None and requests > 0:
        usage.bump(PROBE_ROLE, requests)
    return details


async def _probe_model(
    config: AppConfig, alias: str, *, skip_vision: bool
) -> tuple[dict[str, Any], int]:
    """Собственно проба: вернуть детали и число ушедших провайдеру запросов."""
    router = Router(config)
    spec = router.spec_for(alias)
    probe_cfg = config.models.get("probe") or {}
    # Поводок пробы — из моделей, а не «двадцать секунд на всё»: reasoning-модель
    # отвечает на JSON за 14–27 с, и на коротком поводке она выглядела мёртвой,
    # хотя в диалоге отвечала. Отсюда и «все модели отстранены пробами» в логах.
    timeout_ms = int(probe_cfg.get("timeout_ms", 45000))
    client = build_client(spec, _key(spec), timeout_ms)

    details: dict[str, Any] = {
        "model_id": spec.id,
        "protocol": spec.protocol,
        "transport": spec.transport,
        "provider": model.get("provider") if (model := router.config.model_alias(alias)) else None,
    }

    if spec.protocol == "systemone":
        details["systemone"] = await _check_systemone(client)
        details["ok"] = details["systemone"]["ok"]
        return details, int(getattr(client, "requests", 0) or 0)

    reachable, latency_ms = await _check_reachable(client)
    details["reachable"] = reachable
    details["latency_ms"] = round(latency_ms)

    if not reachable:
        details["ok"] = False
        return details, int(getattr(client, "requests", 0) or 0)

    details["stream"] = await _check_stream(
        client, int(probe_cfg.get("stream_max_tokens", 600))
    )
    if not details["stream"]["ok"]:
        # Модель, которая не умеет говорить, уже непригодна: вердикт тот же,
        # но без трёх JSON- и трёх инструментных запросов по таймауту каждый.
        # Без этого одна мёртвая модель задерживала всю ночную проверку на
        # минуты, а остальные ждали очереди.
        details["json_schema"] = {"ok": False, "note": "пропущено: поток не пошёл"}
        details["tool_plan"] = {"ok": False, "note": "пропущено: поток не пошёл"}
        details["ok"] = False
        return details, int(getattr(client, "requests", 0) or 0)

    details["json_schema"] = await _check_json_schema(
        client, min_ratio=float(probe_cfg.get("min_json_valid_ratio", 0.8))
    )
    details["tool_plan"] = await _check_tool_plan(
        client, min_ratio=float(probe_cfg.get("min_tool_plan_valid", 0.66))
    )

    if not skip_vision and spec.supports_vision:
        details["vision"] = {"ok": False, "note": "проверка зрения добавится вместе с Ф5"}

    details["ok"] = bool(
        details["stream"]["ok"]
        and details["json_schema"]["ok"]
        and details["tool_plan"]["ok"]
        and latency_ms <= float(probe_cfg.get("max_dialog_p50_ms", 3000)) * 2
    )
    return details, int(getattr(client, "requests", 0) or 0)


def _key(spec: ModelSpec | None = None) -> str:
    """Ключ модели — тем же правилом, что у роутера.

    Проба раньше знала про ключи по-своему и в первую же ночь объявила
    мёртвыми все модели, хотя они отвечали. Поэтому правило должно жить в
    одном месте, а не в двух похожих.
    """
    import os

    env_name = (spec.api_key_env if spec else None) or ""
    default = (spec.api_key_default if spec else None) or ""
    if not env_name and not default:
        raise LLMAuthError("У модели не задан api_key_env: ключ взять неоткуда")
    key = (os.environ.get(env_name, "") if env_name else "") or default
    if not key:
        raise LLMAuthError(f"{env_name} не задан: скопируй .env.example в .env")
    return key


async def run_probes(
    config: AppConfig,
    conn: sqlite3.Connection,
    aliases: list[str],
    router: Router | None = None,
) -> list[tuple[str, dict[str, Any]]]:
    """Прогнать пробы и записать результаты. Плохая модель не роняет остальные.

    router — тот же, что у сервиса: иначе пробы считали бы квоту в своём
    счётчике и затирали бы счётчики настоящих ролей.
    """
    if router is None:
        router = Router(config)
        router.bind_usage(conn)
    else:
        router.attach_usage_store(conn)
    results: list[tuple[str, dict[str, Any]]] = []
    for alias in aliases:
        try:
            router.check_budget(PROBE_ROLE)
        except BudgetExceeded as exc:
            # Пробы сами едят квоту провайдера: упёрлись в лимит — не тратим
            # её дальше, а ждём следующего окна.
            log.info("Пробы остановлены: %s", exc)
            break
        log.info("Проба модели %s ...", alias)
        try:
            # Проба занимает место у провайдера наравне с остальными: иначе
            # она могла бы завалить шлюз, пока человек ждёт реплику.
            async with router.gate.slot(PROBE_ROLE):
                details = await probe_model(config, alias, usage=router.usage)
        except LLMAuthError as exc:
            # Нет ключа — это не повод бросить остальные: модель просто
            # непригодна, и об этом пишется в её вердикт.
            details = {"ok": False, "error": f"LLMAuthError: {exc}"}
        except Exception as exc:  # noqa: BLE001 - вердикт пишется в любом случае
            details = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        router.save_probe(
            conn, alias, str(router.spec_for(alias).id), bool(details.get("ok")), details
        )
        router.save_usage(conn)
        results.append((alias, details))
        status = "OK" if details.get("ok") else "FAIL"
        log.info("Проба %s: %s %s", alias, status, json.dumps(details, ensure_ascii=False)[:160])
    return results


def aliases_to_probe(config: AppConfig, roles: list[str] | None = None) -> list[str]:
    """По умолчанию — все модели из ролей, кроме платных и записывающих провайдеров."""
    router = Router(config)
    out: list[str] = []
    for role, spec in config.role_models().items():
        if roles and role not in roles:
            continue
        for alias in [spec.get("primary"), *(spec.get("fallbacks") or [])]:
            if alias and alias not in out:
                try:
                    model_spec = router.spec_for(alias)
                except KeyError:
                    continue
                # платные и trial-провайдеры не трогаем без явного запроса
                if model_spec.privacy in {"standard", "trial_no_personal_data"}:
                    continue
                out.append(alias)
    return out


__all__ = ["check_catalog", "probe_model", "run_probes", "aliases_to_probe"]
