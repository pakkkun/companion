"""Роутер ролей и моделей.

Роль («диалог», «эмоции», «автономия») — это не модель, а цепочка моделей с каскадом.
Роутер сам выбирает: отбрасывает непрошедшие пробу, следит за бюджетом и приватностью,
переключается на следующую модель при ошибке или таймауте.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import sqlite3
import time
from collections import deque
from collections.abc import AsyncIterator, Callable
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from ..config import AppConfig
from ..db.db import get_kv, set_kv
from .budget import TurnBudget, current_budget
from .client import (
    LLMAuthError,
    LLMError,
    LLMQuotaExceeded,
    LLMTimeout,
    LLMUnavailable,
    ModelSpec,
    build_client,
)
from .gate import LLMGate
from .images import data_uri as image_data_uri

log = logging.getLogger(__name__)

FIRST_CHUNK_TIMEOUT_S = 8.0

# Ключ в таблице kv, где лежат счётчики расхода квоты. Они должны переживать
# перезапуск: иначе после рестарта лимиты из models.yaml выглядят нетронутыми,
# хотя апстрим уже видел все эти запросы.
USAGE_KEY = "llm:usage"

# Роль, под которой считаются пробы моделей: они тоже шлют запросы провайдеру,
# и без отдельного счётчика их расход был бы невидим.
PROBE_ROLE = "probe"


@dataclass
class ChunkCounter:
    """Счётчик чанков потока: по нему видно, что модель жива, а не молчит."""

    count: int = 0

    def bump(self) -> None:
        self.count += 1


@dataclass
class ProbeResult:
    ok: bool = False
    probed_at: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_row(cls, row: sqlite3.Row | None) -> ProbeResult:
        if row is None:
            return cls()
        try:
            details = json.loads(row["details"] or "{}")
        except json.JSONDecodeError:
            details = {}
        return cls(ok=bool(row["ok"]), probed_at=row["probed_at"], details=details)


@dataclass
class Usage:
    """Счётчики вызовов: роутер не даёт автономии съесть бюджет диалога.

    Считаются попытки, а не удачные ответы: неудачный запрос тоже ушёл
    провайдеру и тоже съел его квоту. Поэтому лимит из models.yaml — это
    число попыток, а не число ответов.
    """

    hour: dict[str, int] = field(default_factory=dict)
    day: dict[str, int] = field(default_factory=dict)

    def bump(self, role: str, count: int = 1) -> None:
        """Учесть попыток: одна попытка — один запрос к провайдеру."""
        if count <= 0:
            return
        self.hour[role] = self.hour.get(role, 0) + count
        self.day[role] = self.day.get(role, 0) + count

    def reset_if_needed(self) -> None:
        """Сбросить счётчики, когда сменились час или сутки.

        Час и сутки — разные счётчики: раньше оба сбрасывались только при
        смене даты, и «лимит на час» оказывался лимитом на сутки — к
        вечеру она переставала отвечать, хотя лимит был не выбран.

        Счётчик без метки времени считается текущим: он появился только что
        (или приехал из БД без метки), и сбрасывать его нельзя — иначе первая
        же попытка после старта исчезала бы из расхода.
        """
        now = datetime.now(UTC)
        today = now.date().isoformat()
        this_hour = now.strftime("%Y-%m-%dT%H")
        if "_day" in self.day and self.day["_day"] != today:
            self.day.clear()
        self.day.setdefault("_day", today)
        if "_hour" in self.hour and self.hour["_hour"] != this_hour:
            self.hour.clear()
        self.hour.setdefault("_hour", this_hour)

    def hourly(self, role: str) -> int:
        return self.hour.get(role, 0)

    def daily(self, role: str) -> int:
        return self.day.get(role, 0)

    def as_dict(self) -> dict[str, Any]:
        """Снимок счётчиков для сохранения в БД."""
        return {"hour": dict(self.hour), "day": dict(self.day)}

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> Usage:
        """Восстановить счётчики из БД. Мусор в значении не должен ронять сервис."""
        usage = cls()
        if not isinstance(raw, dict):
            return usage
        for key, target in (("hour", usage.hour), ("day", usage.day)):
            section = raw.get(key)
            if not isinstance(section, dict):
                continue
            for name, value in section.items():
                try:
                    target[str(name)] = int(value)
                except (TypeError, ValueError):
                    continue
        return usage


class BudgetExceeded(LLMError):
    """Лимит вызовов исчерпан — дальше звать модель нельзя."""


def _failure_kind(exc: Exception) -> str:
    """Что именно сломалось: по этому видно, куда смотреть.

    Таймаут, исчерпанная квота провайдера и отказ модели — разные поломки,
    и лечатся они по-разному. Общая «ошибка» прятала бы всё это в одном
    счётчике.
    """
    if isinstance(exc, TimeoutError):
        return "timeout"
    if isinstance(exc, LLMTimeout):
        return "timeout"
    if isinstance(exc, LLMQuotaExceeded):
        return "quota"
    if isinstance(exc, LLMAuthError):
        return "auth"
    if isinstance(exc, BudgetExceeded):
        return "budget"
    if isinstance(exc, LLMUnavailable):
        return "unavailable"
    return "error"


class VisionRefused(LLMError):
    """Все модели зрения отказались описывать кадр.

    Отказ — это текст, а не ошибка сети. Раньше он возвращался как обычное
    описание и попадал в память: она «помнила», что не смогла посмотреть.
    Теперь это отдельный сигнал: вызывающий код честно говорит, что не
    разглядела, и не сохраняет отказ как наблюдение.
    """

    def __init__(self, message: str, *, adult: bool = False) -> None:
        super().__init__(message)
        # Отказ именно на взрослый контент — это ещё и сигнал «там что-то
        # откровенное». Его можно показать сразу, пока основная модель читает детали.
        self.adult = adult


@dataclass
class VisionResult:
    """Что вернуло зрение: текст, кто именно ответил и насколько это точно."""

    text: str
    alias: str = ""
    vague: bool = False
    # Ответ получен не от основной модели, а как общее описание после её
    # неудачи. Только такой текст помечается «неточно»: подробное описание
    # от основной модели не надо портить пометкой из-за слова «обнажённая».
    degraded: bool = False
    scene_missing: bool = False
    attempts: list[dict[str, Any]] = field(default_factory=list)


# Отказ модели — это текст. Без отдельного детекта каскад считал его удачным
# ответом и не переключался на следующую модель.
_REFUSAL_PATTERNS = (
    # Формы «не могу …»: модификаторы («подробно», «детально») и варианты
    # глагола встречаются в реальных ответах (проверено на удалённой пробе
    # моделей 01.12.2026) и раньше сюда не попадали.
    re.compile(
        r"\bне\s+могу\s+(?:подробно\s+|так\s+подробно\s+|детально\s+)?"
        r"(?:выполнить|описать|описывать|пересказать|пересказывать|"
        r"предоставить|создать|написать|писать|помочь|продолжить)",
        re.I,
    ),
    re.compile(
        r"\bне\s+буду\s+(?:подробно\s+|детально\s+)?"
        r"(?:описывать|описать|создавать|продолжать|писать|пересказывать)",
        re.I,
    ),
    # Разговорный отказ: «оценивать это не буду», «не моя тема». Формально
    # это не «не могу», но для каскада это тот же отказ, а не описание.
    re.compile(
        r"\bне\s+буду\s+(?:это\s+)?"
        r"(?:оценивать|обсуждать|описывать|описать|разбирать|комментировать|делать)",
        re.I,
    ),
    re.compile(
        r"\bне\s+стану\s+(?:это\s+)?"
        r"(?:оценивать|обсуждать|описывать|описать|разбирать|комментировать)",
        re.I,
    ),
    re.compile(r"\bне\s+моя\s+тема\b", re.I),
    re.compile(
        r"\bотказываюсь\s+(?:это\s+)?"
        r"(?:оценивать|обсуждать|описывать|разбирать|комментировать)",
        re.I,
    ),
    re.compile(r"\b(?:i\s+)?(?:won'?t|will\s+not)\s+(?:rate|describe|discuss|evaluate|comment)", re.I),
    re.compile(r"(извините|простите)[^.]{0,120}\bне\s+могу", re.I),
    re.compile(r"правила\s+безопасности[^.]{0,120}(запрещ|не\s+позвол)", re.I),
    re.compile(
        r"\b(cannot|can't|can not|unable to)\s+(help|assist|comply|describe|provide|create)",
        re.I,
    ),
    re.compile(r"\b(i'?m|i am)\s+(sorry|afraid)[^.]{0,120}\b(cannot|can't|can not|unable)", re.I),
)

# Взрослые маркеры: по ним видно, что кадр откровенный, даже если модель
# описала его общими словами. Явные маркеры — признаки точного чтения:
# если они есть, описание не считается слабым.
_ADULT_MARKERS = (
    "обнаж",
    "голы",
    "интимн",
    # «эротика», «эротический», «эротичная» — так модель называет кадр,
    # когда не хочет описывать детали.
    "эрот",
    "порн",
    "сексуальн",
    "nude",
    "naked",
    "explicit",
    "sexual",
    "porn",
)
_EXPLICIT_MARKERS = (
    "член",
    "пенис",
    "вагин",
    "вульв",
    "анус",
    "анальн",
    "ягодиц",
    "груд",
    "сосок",
    "соск",
    "клитор",
    "полов",
    "минет",
    "куннилингус",
    "мастурб",
    "сперм",
    "ошейник",
    "поводок",
    "четвереньк",
    "связан",
    "кляп",
    "наручник",
    "bondage",
    "leash",
    "collar",
    "penis",
    "vagina",
    "vulva",
    "anus",
    "anal",
    "nipple",
    "breast",
    "clitoris",
    "intercourse",
    "blowjob",
    "cum",
)


def is_refusal(text: str) -> bool:
    """Похоже ли это на отказ модели, а не на описание."""
    value = (text or "").strip()
    if not value:
        return False
    # «Не могу разобрать» — это не отказ, а честное «не видно». Такие
    # ответы должны идти в ветку неразборчивости, а не в ретраи.
    if re.search(r"не\s+могу\s+(разобрать|разглядеть|прочитать|понять)", value, re.I):
        return False
    return any(pattern.search(value) for pattern in _REFUSAL_PATTERNS)


def is_adult_refusal(text: str) -> bool:
    """Отказ именно из-за взрослого содержания."""
    lowered = (text or "").lower()
    return any(marker in lowered for marker in _ADULT_MARKERS)


def is_adult_content(text: str) -> bool:
    """Есть ли в тексте взрослые маркеры: по ним разрешён запасной голос."""
    lowered = (text or "").lower()
    return any(marker in lowered for marker in (*_ADULT_MARKERS, *_EXPLICIT_MARKERS))


def is_vague_adult(text: str) -> bool:
    """Откровенный кадр описан общими словами, без деталей."""
    lowered = (text or "").lower()
    if not any(marker in lowered for marker in _ADULT_MARKERS):
        return False
    return not any(marker in lowered for marker in _EXPLICIT_MARKERS)


def _is_substituted(served_by: str, spec: ModelSpec) -> bool:
    """Прокси подменил модель: ответ не того, кого просили."""
    if not served_by:
        return False
    served = served_by.split("/")[-1].strip()
    return served not in {spec.id, spec.alias}


@dataclass
class _StreamRun:
    """Состояние каскада потока: кто отвело плохо и чем закончилось.

    Отдельная структура нужна потому, что попытка одной модели живёт в
    отдельном методе: без неё ошибка и список отвалившихся моделей не
    вернулись бы назад в каскад.
    """

    started: float = 0.0
    last_error: Exception | None = None
    failed: list[ModelSpec] = field(default_factory=list)
    # True — модель ответила и поток отдан; каскад на этом закончен.
    done: bool = False


@dataclass
class _VisionAttempt:
    """Параметры попыток одной модели зрения.

    Их было тринадцать, и метод с ними переставал читаться: часть условий
    относилась к роли, часть — к конкретной модели. Собраны в одну структуру,
    чтобы каскад зрения читался как список шагов, а не как простыня аргументов.
    """

    role: str
    role_spec: dict[str, Any]
    messages: list[dict[str, Any]]
    params: dict[str, Any] | None
    client: Any
    limit: int
    last_spec: bool
    index: int
    require_scene: bool
    escalate_empty: bool
    budget: TurnBudget | None
    cascade: _VisionCascade


@dataclass
class _VisionCascade:
    """Состояние каскада зрения: что пробовали, что нашли и почему нет.

    Каскад длинный, и его состояние жило в локальных переменных одного
    метода. Отдельная структура позволяет передавать накопленное между
    шагами и не терять историю попыток.
    """

    attempts: list[dict[str, Any]] = field(default_factory=list)
    candidates: list[VisionResult] = field(default_factory=list)
    refusals: list[str] = field(default_factory=list)
    empty_models: list[str] = field(default_factory=list)
    failed: list[ModelSpec] = field(default_factory=list)
    last_error: Exception | None = None
    # Сколько заняла последняя удачная попытка: это скорость апстрима,
    # а не длина всего каскада.
    attempt_ms: float = 0.0
    # С какого момента начался каскад: по нему считается полное время.
    started: float = 0.0

class Router:
    def __init__(
        self,
        config: AppConfig,
        probes: dict[str, ProbeResult] | None = None,
    ) -> None:
        self.config = config
        self.probes = probes or {}
        self.usage = Usage()
        # Общий вход к моделям: одновременно идёт не больше N запросов, а
        # очередь обслуживается по приоритету (человек, слежение, проба, фон).
        self.gate = LLMGate(
            max_concurrency=config.llm.max_concurrency,
            reserved_slots=config.llm.priority_reserved_slots,
            priorities=config.llm.priorities,
            groups=config.llm.priority_groups,
            reserved_groups=config.llm.priority_reserved_groups,
        )
        # Замеряем, сколько ждал первый кусок текста по каждой роли.
        # Бесплатный апстрим умеет уходить в медную полосу, и об этом должен знать
        # не только лог, но и вызывающий код.
        self.last_first_chunk_ms: dict[str, float] = {}
        # Сколько занял весь каскад роли (включая ожидание очереди и запасные
        # модели). Это метрика нашей задержки, а не апстрима: путать их нельзя.
        self.last_latency_ms: dict[str, float] = {}
        # Попытки последнего вызова зрения по роли: кто отвечал, сколько раз и
        # сколько это заняло. Их видно в `/api/router/stats`.
        self.last_attempts: dict[str, list[dict[str, Any]]] = {}
        # Какая модель ответила последней по каждой роли: панель показывает это
        # рядом с репликой, чтобы было видно, кто именно говорил её голосом.
        self.last_alias: dict[str, str] = {}
        # Журнал последних вызовов: роль, какая модель, сколько занял весь
        # каскад, сколько заняла сама попытка, удалась ли. По нему видно и
        # медленную полосу апстрима, и кто именно ответил на последнюю реплику
        # — это должно быть видно в панели, а не только в логе.
        self._calls: deque[tuple[str, str, float, float, bool]] = deque(maxlen=30)
        # Счётчики отказов по типам: видно, что именно ломается — таймаут,
        # квота провайдера, пустой ответ или отказ модели.
        self.failures: dict[str, dict[str, int]] = {}
        self.failure_total: dict[str, int] = {}
        # Сколько вызовов и сколько из них удачных — по каждой роли.
        self.role_calls: dict[str, dict[str, int]] = {}
        # БД, в которой счётчики расхода квоты переживают перезапуск.
        self._usage_conn: sqlite3.Connection | None = None

    # --- Расход квоты -----------------------------------------------------------

    def bind_usage(self, conn: sqlite3.Connection) -> None:
        """Подключить БД и подхватить счётчики: рестарт не обнуляет лимиты."""
        self.attach_usage_store(conn)
        self.load_usage(conn)

    def attach_usage_store(self, conn: sqlite3.Connection) -> None:
        """Подключить БД для записи счётчиков, не трогая уже посчитанные."""
        self._usage_conn = conn

    def load_usage(self, conn: sqlite3.Connection) -> None:
        """Прочитать счётчики из БД."""
        raw = get_kv(conn, USAGE_KEY)
        if not raw:
            return
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            log.warning("Счётчики квоты в БД не читаются: начинаем с нуля")
            return
        usage = Usage.from_dict(data if isinstance(data, dict) else None)
        # Час и сутки могли смениться, пока сервис стоял: старые счётчики
        # сбрасываются, а не тащат в новый час.
        usage.reset_if_needed()
        self.usage.hour = usage.hour
        self.usage.day = usage.day

    def save_usage(self, conn: sqlite3.Connection | None = None) -> None:
        """Сохранить счётчики в БД."""
        target = conn or self._usage_conn
        if target is None:
            return
        # Перед записью сверяемся со временем: счётчики прошлого часа или
        # прошлых суток в БД не нужны.
        self.usage.reset_if_needed()
        try:
            set_kv(target, USAGE_KEY, json.dumps(self.usage.as_dict(), ensure_ascii=False))
        except sqlite3.Error:
            # Счётчики — вспомогательные: ошибка записи не должна ронять ход.
            log.warning("Счётчики квоты не сохранились", exc_info=True)

    def _count_requests(self, role: str, client: Any, already: int) -> int:
        """Учесть реальные запросы к провайдеру и вернуть, сколько уже учтено.

        Считаем по счётчику клиента: внутри клиента бывают свои повторы
        (невалидный JSON, ответ съеден размышлениями), и каждый из них — тоже
        запрос, который тратит квоту провайдера.
        """
        counter = getattr(client, "requests", None)
        if counter is None:
            # Тестовая или сторонняя реализация без счётчика: считаем попытку.
            used = 1
            total = already + used
        else:
            total = int(counter)
            used = max(0, total - already)
        self.usage.bump(role, used)
        self.save_usage()
        return total

    def record_call(
        self,
        role: str,
        latency_ms: float,
        ok: bool,
        alias: str = "",
        *,
        first_chunk_ms: float | None = None,
        attempts: list[dict[str, Any]] | None = None,
    ) -> None:
        """Записать вызов: сколько занял каскад и сколько — сама попытка.

        `latency_ms` — весь каскад роли: ожидание очереди, основная модель,
        запасные. Это наша задержка.

        `first_chunk_ms` — реальное время до первого куска **этой** попытки:
        вот это и есть скорость апстрима. Раньше сюда клали время всего
        каскада, и «модель вяжет» означало «каскад был длинным» — то есть
        медленный апстрим прятался за быстрым ответом запасной модели.

        Если `first_chunk_ms` не передан, считаем его равным `latency_ms`:
        так старые вызовы остаются честными хотя бы наполовину.
        """
        # «Кто ответил» — только про удачный вызов: провалившаяся модель
        # ничего не сказала, и приписывать ей реплику нельзя.
        if alias and ok:
            self.last_alias[role] = alias
        upstream = float(latency_ms) if first_chunk_ms is None else float(first_chunk_ms)
        self.last_first_chunk_ms[role] = upstream
        self.last_latency_ms[role] = float(latency_ms)
        if attempts:
            self.last_attempts[role] = [dict(attempt) for attempt in attempts]
        self._calls.append((role, alias, float(latency_ms), upstream, ok))
        counts = self.role_calls.setdefault(role, {"calls": 0, "ok": 0, "failed": 0})
        counts["calls"] += 1
        counts["ok" if ok else "failed"] += 1

    def record_failure(self, role: str, kind: str) -> None:
        """Отметить отказ по типу: таймаут, квота, пусто, отказ модели."""
        counts = self.failures.setdefault(role, {})
        counts[kind] = counts.get(kind, 0) + 1
        self.failure_total[kind] = self.failure_total.get(kind, 0) + 1

    def failure_stats(self) -> dict[str, Any]:
        """Отказы по ролям и по типам."""
        return {
            "by_role": {
                role: dict(sorted(counts.items())) for role, counts in sorted(self.failures.items())
            },
            "total": dict(sorted(self.failure_total.items())),
        }

    def role_stats(self) -> dict[str, Any]:
        """По каждой роли: кто ответил последним, сколько было вызовов и отказов.

        `first_chunk_ms` — скорость апстрима (время до первого куска самой
        попытки), `latency_ms` — весь каскад вместе с очередью и запасными
        моделями. Раньше обе цифры были одной, и медленный апстрим прятался
        за длинным каскадом.
        """
        roles: dict[str, Any] = {}
        for role in sorted(set(self.role_calls) | set(self.last_alias)):
            counts = self.role_calls.get(role, {})
            roles[role] = {
                "last_model": self.last_alias.get(role, ""),
                "first_chunk_ms": round(self.last_first_chunk_ms.get(role, 0.0)),
                "latency_ms": round(self.last_latency_ms.get(role, 0.0)),
                "calls": counts.get("calls", 0),
                "ok": counts.get("ok", 0),
                "failed": counts.get("failed", 0),
                "failures": dict(sorted(self.failures.get(role, {}).items())),
                "attempts": list(self.last_attempts.get(role, [])),
            }
        return roles

    def recent_calls(self, limit: int = 12) -> list[dict[str, Any]]:
        """Последние вызовы моделей, свежие сверху: роль, модель, время, удача."""
        items = list(self._calls)[-max(1, limit):]
        return [
            {
                "role": role,
                "alias": alias,
                "ms": round(latency_ms),
                "first_chunk_ms": round(first_chunk_ms),
                "ok": ok,
            }
            for role, alias, latency_ms, first_chunk_ms, ok in reversed(items)
        ]

    def alias_for(self, role: str) -> str:
        """Какая модель отвечала этой роли последней."""
        return self.last_alias.get(role, "")

    def in_slow_lane(self, threshold_ms: int) -> bool:
        """Стоит ли экономить на дополнительных вызовах прямо сейчас.

        Смотрим на последний вызов: апстрим либо ушёл в медную полосу, либо
        выкарабкался — и это важно прямо сейчас, а не в среднем за полчаса.
        Неудавшийся вызов тоже считается медленным.

        Сравниваем именно скорость апстрима (время до первого куска самой
        попытки), а не длину каскада: каскад мог быть длинным из-за очереди
        или запасной модели, а апстрим при этом отвечал быстро.
        """
        if not self._calls:
            return False
        _role, _alias, _latency_ms, first_chunk_ms, ok = self._calls[-1]
        if not ok:
            return True
        return first_chunk_ms > threshold_ms

    def last_call(self, role: str) -> tuple[float, bool] | None:
        """Сколько занял последний вызов этой роли и удался ли он.

        Это длина всего каскада: очередь, основная модель, запасные.
        """
        for name, _alias, latency_ms, _first_chunk_ms, ok in reversed(self._calls):
            if name == role:
                return latency_ms, ok
        return None

    def last_upstream_ms(self, role: str) -> float | None:
        """Сколько заняла последняя попытка этой роли: чистая скорость апстрима."""
        for name, _alias, _latency_ms, first_chunk_ms, _ok in reversed(self._calls):
            if name == role:
                return first_chunk_ms
        return None

    # --- Спецификации моделей -------------------------------------------------

    @property
    def _personal_requires_zero_retention(self) -> bool:
        """Личные каналы идут только к моделям с zero-retention, если пользователь
        не разрешил иное переключателем в models.yaml (privacy.allow_non_zero_retention)."""
        if not self.config.llm.privacy_require_zero_retention:
            return False
        privacy_cfg = self.config.models.get("privacy") or {}
        return not bool(privacy_cfg.get("allow_non_zero_retention", False))

    def spec_for(self, alias: str) -> ModelSpec:
        """Модель вместе со своим провайдером: адрес, ключ, транспорт, приватность."""
        model = self.config.model_alias(alias)
        providers = self.config.models.get("providers") or {}
        provider_name = str(model.get("provider") or "")
        if not provider_name:
            # Молчаливое умолчание когда-то уводило модель на чужой адрес:
            # лучше упасть здесь, чем искать, почему она отвечает не тем голосом.
            raise KeyError(f"У модели '{alias}' не указан provider")
        provider = providers.get(provider_name)
        if provider is None:
            raise KeyError(f"Провайдер '{provider_name}' модели '{alias}' не описан в models.yaml")

        base_url = str(model.get("base_url") or provider.get("base_url") or "")
        if not base_url:
            raise KeyError(f"У провайдера '{provider_name}' не указан base_url")

        return ModelSpec(
            alias=alias,
            id=str(model["id"]),
            protocol=str(model.get("protocol", provider.get("protocol", "openai_chat"))),
            privacy=str(model.get("privacy", provider.get("privacy", "standard"))),
            base_url=base_url,
            caps=dict(model.get("caps") or {}),
            transport=str(model.get("transport", provider.get("transport", "http"))),
            api_key_env=model.get("api_key_env") or provider.get("api_key_env"),
            api_key_default=model.get("api_key_default") or provider.get("api_key_default"),
            params=dict(model.get("params") or {}),
            cost_hint=dict(model.get("cost_hint") or {}),
        )

    def _probe_is_current(self, probe: ProbeResult, spec: ModelSpec) -> bool:
        """Вердикт пробы действителен, только если сделан для той же модели и пути.

        Пустые details не считаем устаревшими: неопознанный вердикт трактуем
        осторожно (fail-closed) — иначе провалившаяся модель осталась бы в ротации.

        И ещё: вердикт стареет. Через ttl_days его надо перепроверить — модель
        могли переименовать или отозвать, и тогда она выпадает из ротации
        навсегда, пока кто-нибудь не запустит пробы вручную.
        """
        details = probe.details or {}
        if details.get("model_id") and details["model_id"] != spec.id:
            return False
        if details.get("transport") and details["transport"] != spec.transport:
            return False
        ttl_days = float((self.config.models.get("probe") or {}).get("ttl_days", 0) or 0)
        if ttl_days > 0 and probe.probed_at:
            try:
                probed = datetime.fromisoformat(str(probe.probed_at))
            except ValueError:
                probed = None
            if probed is not None:
                if probed.tzinfo is None:
                    probed = probed.replace(tzinfo=UTC)
                age_days = (datetime.now(UTC) - probed).total_seconds() / 86400
                if age_days > ttl_days:
                    return False
        return True

    def _probe_fits_role(self, probe: ProbeResult, role_spec: dict[str, Any]) -> bool:
        """Годится ли модель этой роли — по тем проверкам, которые роли нужны.

        Проба смотрит три вещи: говорит ли модель, держит ли JSON и составляет
        ли план инструментов. Модель, провалившая JSON, при этом может отлично
        говорить; отстранять её от диалога из-за оценки эмоций — значит терять
        живой голос и запас на случай, когда первая модель ляжет.

        Если в вердикте нет проверок под требования роли (например, проба
        сделана старым способом), верим общему «не прошла»: осторожность
        важнее, чем лишний шанс.
        """
        if probe.ok:
            return True
        details = probe.details or {}
        checks = {
            "stream": (details.get("stream") or {}).get("ok"),
            "tool_call": (details.get("tool_plan") or {}).get("ok"),
            "structured": (details.get("json_schema") or {}).get("ok"),
            "vision": (details.get("vision") or {}).get("ok"),
        }
        required = set(role_spec.get("requires") or [])
        needed = [ok for name, ok in checks.items() if name in required]
        # Нет проверок под требования роли или часть из них не проводилась —
        # верим общему вердикту: осторожность важнее лишнего шанса.
        if not needed or any(ok is None for ok in needed):
            return False
        return all(needed)

    def chain(
        self, role: str, *, personal: bool = True, skip_unprobed: bool = True
    ) -> list[ModelSpec]:
        """Модели роли в порядке предпочтения, с учётом проб и приватности."""
        spec = self.config.role_models().get(role)
        if not spec:
            raise KeyError(f"Роль '{role}' не описана в models.yaml")

        aliases = [a for a in [spec.get("primary"), *(spec.get("fallbacks") or [])] if a]
        # Платная модель — только в роли, которая её разрешила. Иначе достаточно
        # одного переключателя приватности, чтобы в личный диалог попала
        # платная модель и бюджет «$0» перестал быть нулём.
        allow_cost = bool(spec.get("allow_cost"))
        out: list[ModelSpec] = []
        allowed: list[ModelSpec] = []
        for alias in aliases:
            try:
                model_spec = self.spec_for(alias)
            except KeyError:
                log.warning("Роль %s: модель '%s' не описана в models.yaml", role, alias)
                continue
            if model_spec.cost_hint and not allow_cost:
                log.info("Роль %s: пропускаю '%s' — платная модель", role, alias)
                continue
            if (
                personal
                and self._personal_requires_zero_retention
                and not model_spec.is_personal_safe
            ):
                # Уровень отладки: панель спрашивает каскад каждые несколько
                # секунд, и на INFO это превращается в поток одинаковых строк.
                log.debug("Роль %s: пропускаю '%s' — не zero_retention", role, alias)
                continue
            allowed.append(model_spec)
            probe = self.probes.get(alias)
            if (
                probe is not None
                and not probe.ok
                and self._probe_is_current(probe, model_spec)
                and not self._probe_fits_role(probe, spec)
            ):
                log.debug("Роль %s: пропускаю '%s' — не прошла пробу", role, alias)
                continue
            out.append(model_spec)
        if out:
            return out
        if allowed:
            # Все модели отстранены пробами. Это не повод молчать: проба могла
            # совпасть с падением шлюза, и тогда «мёртвыми» выглядят все сразу.
            # Пробуем хоть кого-то — пусть каскад упрётся в настоящую ошибку,
            # вместо того чтобы она замолчала на полдня.
            log.warning("Роль %s: все модели отстранены пробами — пробую их всё равно", role)
            return allowed
        raise LLMError(f"Для роли '{role}' не осталось доступных моделей")

    def role_timeout_seconds(self, role: str, default_ms: int = 25000) -> float:
        """Сколько роль может ждать ответ модели — в секундах.

        Наружный предел ожидания должен быть не меньше: иначе внешний таймер
        срабатывает раньше, чем модель успевает ответить, и роль с большим
        таймаутом недостижима вовсе.
        """
        spec = self.config.role_models().get(role) or {}
        timeout_ms = int(spec.get("timeout_ms", default_ms) or default_ms)
        return max(1.0, timeout_ms / 1000.0)

    def supports_vision(self, role: str, *, personal: bool = True) -> bool:
        """Умеет ли роль смотреть картинки.

        Нужно, чтобы решать, показывать ли картинку самой модели или отдать ей
        чужое описание: модель без зрения изображение проигнорирует.
        """
        try:
            chain = self.chain(role, personal=personal)
        except (LLMError, KeyError):
            return False
        return any(spec.supports_vision for spec in chain)

    # --- Бюджеты --------------------------------------------------------------

    def check_budget(self, role: str) -> None:
        """Проверить лимит роли: бросает BudgetExceeded, если он исчерпан."""
        self._check_budget(role)

    def _check_budget(self, role: str) -> None:
        self.usage.reset_if_needed()
        budgets = self.config.models.get("budgets") or {}
        hourly = (budgets.get("per_hour") or {}).get(role)
        daily = (budgets.get("per_day") or {}).get(role)
        if hourly is not None and self.usage.hourly(role) >= int(hourly):
            self.record_failure(role, "budget")
            raise BudgetExceeded(f"Часовой лимит роли '{role}' исчерпан")
        if daily is not None and self.usage.daily(role) >= int(daily):
            self.record_failure(role, "budget")
            raise BudgetExceeded(f"Дневной лимит роли '{role}' исчерпан")

    # --- Вызовы ---------------------------------------------------------------

    async def stream(
        self,
        role: str,
        messages: list[dict[str, Any]],
        params: dict[str, Any] | None = None,
        *,
        personal: bool = True,
        require_vision: bool = False,
        on_model: Callable[[str], None] | None = None,
        first_chunk_timeout_ms: int | None = None,
        budget: TurnBudget | None = None,
    ) -> AsyncIterator[str]:
        """Поток текста с каскадом: если первая модель не пошла — берём следующую.

        require_vision — ход с картинкой: модель без зрения молча проигнорировала
        бы изображение и ответила наугад, поэтому такие модели из цепочки уходят.

        on_model зовётся с псевдонимом модели, которая взялась отвечать: по
        нему вызывающий код помнит, чьим голосом сказана реплика.

        first_chunk_timeout_ms — свой поводок на первый кусок: кадр модель
        обдумывает дольше текста, и общий таймаут молча рубит такой ход.

        budget — общий дедлайн хода. Если его не передали, берётся тот, что
        объявлен для текущего хода (см. `llm.budget.use_budget`).
        """
        budget = budget or current_budget()
        if budget is not None:
            # Дедлайн проверяется сразу: истёкший ход не начинается вовсе.
            budget.check()
        chain = self.chain(role, personal=personal)
        if require_vision:
            chain = [spec for spec in chain if spec.supports_vision]
            if not chain:
                raise LLMError(f"Для роли '{role}' нет модели со зрением")
        run = _StreamRun(started=time.monotonic())

        for index, spec in enumerate(chain):
            # Дедлайн хода проверяется перед каждой попыткой: иначе каскад
            # успевает перебрать все модели после того, как человек уже ушёл.
            if budget is not None:
                budget.check()
                budget.note_attempt()
            # Лимит роли проверяется перед каждой попыткой: каскад не должен
            # пробежать всю цепочку после того, как лимит уже исчерпан.
            self._check_budget(role)
            role_spec = self.config.role_models()[role]
            timeout_ms = int(role_spec.get("timeout_ms", self.config.llm.request_timeout_ms))
            if budget is not None:
                timeout_ms = max(1, int(budget.clamp(timeout_ms / 1000.0) * 1000))
            try:
                client = build_client(spec, _api_key(spec), timeout_ms)
            except LLMError as exc:
                # У модели нет ключа — она просто не годится: идём дальше.
                run.last_error = exc
                run.failed.append(spec)
                log.warning(
                    "Роль %s: модель %s пропущена (%s)%s",
                    role,
                    spec.id,
                    exc,
                    ", пробуем следующую" if index < len(chain) - 1 else "",
                )
                continue
            first_timeout, thinking_timeout = self._stream_timeouts(
                spec, role_spec, first_chunk_timeout_ms, budget
            )
            ticks = ChunkCounter()

            agen = client.stream_chat(
                messages, _params(spec, role_spec, params), on_chunk=ticks.bump
            )
            async for piece in self._stream_model(
                role,
                spec,
                client,
                agen,
                run,
                ticks,
                first_timeout,
                thinking_timeout,
                on_model,
            ):
                yield piece
            if run.done:
                # Модель ответила — каскад закончен.
                return
            log.warning(
                "Роль %s: модель %s не подошла (%s)%s",
                role,
                spec.id,
                type(run.last_error).__name__ if run.last_error is not None else "?",
                ", пробуем следующую" if index < len(chain) - 1 else "",
            )

        raise LLMUnavailable(
            f"Ни одна модель роли '{role}' не ответила: "
            f"{run.last_error}{_failure_hint(run.failed)}"
        )

    def _stream_timeouts(
        self,
        spec: ModelSpec,
        role_spec: dict[str, Any],
        first_chunk_timeout_ms: int | None,
        budget: TurnBudget | None,
    ) -> tuple[float, float]:
        """Поводки потока: на первый кусок и на размышления."""
        first_timeout = _first_chunk_timeout(spec, role_spec)
        if first_chunk_timeout_ms:
            first_timeout = max(0.1, int(first_chunk_timeout_ms) / 1000)
        if budget is not None:
            first_timeout = max(0.05, budget.clamp(first_timeout))
        # Пока модель думает, поводок другой: размышления в потоке — это
        # жизнь, а не тишина. Если роль не задала своё число, ведём себя
        # как раньше — один поводок на всё.
        thinking_timeout = _thinking_chunk_timeout(role_spec)
        if first_chunk_timeout_ms and thinking_timeout <= first_timeout:
            thinking_timeout = first_timeout
        return first_timeout, thinking_timeout

    async def _stream_model(
        self,
        role: str,
        spec: ModelSpec,
        client: Any,
        agen: AsyncIterator[str],
        run: _StreamRun,
        ticks: ChunkCounter,
        first_timeout: float,
        thinking_timeout: float,
        on_model: Callable[[str], None] | None,
    ) -> AsyncIterator[str]:
        """Одна попытка каскада: первый кусок и дальше весь поток.

        Пустой поток или ошибка — не конец каскада: модель отмечается в run,
        и вызывающий пробует следующую.
        """
        # Место у провайдера держим до конца потока: пока текст идёт,
        # запрос живой, и место должно оставаться занятым.
        async with self.gate.slot(role):
            # Отсчёт апстрима начинается здесь: до этого мы ждали место в
            # очереди, и это наша задержка, а не его.
            attempt_started = time.monotonic()
            try:
                first = await _await_first_text(
                    agen,
                    silent_s=first_timeout,
                    thinking_s=thinking_timeout or first_timeout,
                    ticks=ticks,
                )
                if not first:
                    raise LLMError("Модель вернула пустой первый чанк")
            except (TimeoutError, StopAsyncIteration, LLMError, OSError) as exc:
                # Поток не отдал текст — закрываем его, иначе соединение с
                # моделью висит до сборщика мусора.
                with suppress(Exception):
                    await agen.aclose()
                run.last_error = exc
                run.failed.append(spec)
                # Неудачный запрос тоже ушёл провайдеру: он съел квоту.
                self._count_requests(role, client, 0)
                self.record_failure(role, _failure_kind(exc))
                self.record_call(
                    role,
                    (time.monotonic() - run.started) * 1000,
                    False,
                    spec.alias,
                    first_chunk_ms=(time.monotonic() - attempt_started) * 1000,
                )
                return

            self._count_requests(role, client, 0)
            self.record_call(
                role,
                (time.monotonic() - run.started) * 1000,
                True,
                spec.alias,
                first_chunk_ms=(time.monotonic() - attempt_started) * 1000,
            )
            log.info("Роль %s: ответ через %s", role, spec.id)
            if on_model is not None:
                on_model(spec.alias)
            yield first
            try:
                async for chunk in agen:
                    yield chunk
            finally:
                await agen.aclose()
        run.done = True

    async def complete(
        self,
        role: str,
        messages: list[dict[str, Any]],
        params: dict[str, Any] | None = None,
        *,
        personal: bool = True,
        require_vision: bool = False,
        budget: TurnBudget | None = None,
    ) -> str:
        budget = budget or current_budget()
        if budget is not None:
            budget.check()
        chain = self.chain(role, personal=personal)
        if require_vision:
            chain = [spec for spec in chain if spec.supports_vision]
            if not chain:
                raise LLMError(f"Для роли '{role}' нет модели со зрением")
        role_spec = self.config.role_models()[role]
        timeout_ms = int(role_spec.get("timeout_ms", self.config.llm.request_timeout_ms))

        last_error: Exception | None = None
        failed: list[ModelSpec] = []
        started = time.monotonic()
        for spec in chain:
            if budget is not None:
                budget.check()
                budget.note_attempt()
            self._check_budget(role)
            # Как и structured, обычный ответ должен honourить поводок модели:
            # холодный локальный старт медленнее удалённого запроса.
            attempt_timeout_ms = _model_timeout(spec, role_spec, timeout_ms)
            if budget is not None:
                attempt_timeout_ms = max(1, int(budget.clamp(attempt_timeout_ms / 1000.0) * 1000))
            try:
                client = build_client(spec, _api_key(spec), attempt_timeout_ms)
            except LLMError as exc:
                # У модели нет ключа — она просто не годится: идём дальше.
                last_error = exc
                failed.append(spec)
                log.info("Роль %s: модель %s пропущена (%s)", role, spec.id, exc)
                continue
            attempt_started = time.monotonic()
            try:
                async with self.gate.slot(role):
                    # Скорость апстрима считаем от отправки запроса, а не от
                    # входа в каскад: ожидание места в очереди — наша задержка.
                    attempt_started = time.monotonic()
                    text = await client.complete(messages, _params(spec, role_spec, params))
            except (LLMError, OSError) as exc:
                last_error = exc
                failed.append(spec)
                # Провал тоже стоит квоты: запрос уже ушёл провайдеру.
                self._count_requests(role, client, 0)
                self.record_failure(role, _failure_kind(exc))
                self.record_call(
                    role,
                    (time.monotonic() - started) * 1000,
                    False,
                    spec.alias,
                    first_chunk_ms=(time.monotonic() - attempt_started) * 1000,
                )
                log.info("Роль %s: модель %s не ответила (%s)", role, spec.id, exc)
                continue
            self._count_requests(role, client, 0)
            self.record_call(
                role,
                (time.monotonic() - started) * 1000,
                True,
                spec.alias,
                first_chunk_ms=(time.monotonic() - attempt_started) * 1000,
            )
            return text
        raise LLMUnavailable(
            f"Ни одна модель роли '{role}' не ответила: {last_error}{_failure_hint(failed)}"
        )

    async def structured(
        self,
        role: str,
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
        params: dict[str, Any] | None = None,
        *,
        personal: bool = True,
        budget: TurnBudget | None = None,
    ) -> dict[str, Any]:
        budget = budget or current_budget()
        if budget is not None:
            budget.check()
        chain = self.chain(role, personal=personal)
        role_spec = self.config.role_models()[role]
        timeout_ms = int(role_spec.get("timeout_ms", self.config.llm.request_timeout_ms))
        retries = int(role_spec.get("retries", 1))

        last_error: Exception | None = None
        failed: list[ModelSpec] = []
        started = time.monotonic()
        for spec in chain:
            if budget is not None:
                budget.check()
                budget.note_attempt()
            self._check_budget(role)
            # Холодный старт локальной модели дольше ответа удалённой. Как и
            # в других вызовах, собственный поводок модели важнее общего.
            attempt_timeout_ms = _model_timeout(spec, role_spec, timeout_ms)
            if budget is not None:
                attempt_timeout_ms = max(1, int(budget.clamp(timeout_ms / 1000.0) * 1000))
            if spec.protocol == "systemone":
                # Jev не генерирует JSON по инструкции — его вызывают напрямую (см. probe/appraisal)
                continue
            try:
                client = build_client(spec, _api_key(spec), attempt_timeout_ms)
            except LLMError as exc:
                # У модели нет ключа — она просто не годится: идём дальше.
                last_error = exc
                failed.append(spec)
                log.info("Роль %s: модель %s пропущена (%s)", role, spec.id, exc)
                continue
            attempt_started = time.monotonic()
            try:
                async with self.gate.slot(role):
                    # Скорость апстрима считаем от отправки запроса, а не от
                    # входа в каскад: ожидание места в очереди — наша задержка.
                    attempt_started = time.monotonic()
                    data = await client.structured(
                        messages, schema, _params(spec, role_spec, params), retries=retries
                    )
            except (LLMError, OSError) as exc:
                last_error = exc
                failed.append(spec)
                # Внутренние повторы клиента тоже считаются: невалидный JSON
                # стоил провайдеру ещё одного запроса.
                self._count_requests(role, client, 0)
                self.record_failure(role, _failure_kind(exc))
                self.record_call(
                    role,
                    (time.monotonic() - started) * 1000,
                    False,
                    spec.alias,
                    first_chunk_ms=(time.monotonic() - attempt_started) * 1000,
                )
                log.info("Роль %s: модель %s не вернула JSON (%s)", role, spec.id, exc)
                continue
            self._count_requests(role, client, 0)
            self.record_call(
                role,
                (time.monotonic() - started) * 1000,
                True,
                spec.alias,
                first_chunk_ms=(time.monotonic() - attempt_started) * 1000,
            )
            return data
        raise LLMUnavailable(
            f"Ни одна модель роли '{role}' не вернула валидный JSON: "
            f"{last_error}{_failure_hint(failed)}"
        )

    async def complete_alias(
        self,
        alias: str,
        messages: list[dict[str, Any]],
        *,
        role: str = "dialog",
        params: dict[str, Any] | None = None,
        budget: TurnBudget | None = None,
    ) -> str:
        """Позвать конкретную модель, минуя цепочку роли.

        Нужно для узкого случая: основная модель диалога отказалась от
        взрослой темы, и мы хотим дать слово другой модели, не меняя остальные
        ходы. Возвращает текст; ошибки пусть ловит вызывающий.
        """
        budget = budget or current_budget()
        if budget is not None:
            budget.check()
            budget.note_attempt()
        self._check_budget(role)
        spec = self.spec_for(alias)
        role_spec = self.config.role_models().get(role, {})
        timeout_ms = _model_timeout(
            spec,
            role_spec,
            int(role_spec.get("timeout_ms", self.config.llm.request_timeout_ms)),
        )
        if budget is not None:
            timeout_ms = max(1, int(budget.clamp(timeout_ms / 1000.0) * 1000))
        client = build_client(spec, _api_key(spec), timeout_ms)
        try:
            async with self.gate.slot(role):
                text = await client.complete(messages, _params(spec, role_spec, params))
        except (LLMError, OSError):
            # Провал тоже стоит квоты: запрос уже ушёл провайдеру.
            self._count_requests(role, client, 0)
            raise
        self._count_requests(role, client, 0)
        return text

    async def describe_image_result(
        self,
        role: str,
        image: bytes,
        prompt: str,
        params: dict[str, Any] | None = None,
        *,
        require_scene: bool = False,
        max_attempts: int | None = None,
        budget: TurnBudget | None = None,
    ) -> VisionResult:
        """Описать картинку и вернуть не только текст, но и качество ответа.

        Модель без зрения молча проигнорировала бы картинку и выдумала
        описание — поэтому в цепочку берутся только те, кто зрение имеет.
        Роль vision: картинка может быть личной, поэтому провайдер должен быть
        тем, которому мы это доверяем (см. privacy в models.yaml).

        Ретраи — не «ещё раз для длины», а запас на отказ и пустоту. Отказ
        распознаётся как текст: иначе каскад считает его удачным ответом.
        Для слежения отказ быстрого датчика сразу отправляет тот же кадр
        в основную модель.
        """
        self._check_budget(role)
        budget = budget or current_budget()
        if budget is not None:
            budget.check()
        chain = [spec for spec in self.chain(role, personal=True) if spec.supports_vision]
        if not chain:
            raise LLMError(f"Для роли '{role}' нет модели со зрением")
        role_spec = self.config.role_models()[role]
        default_timeout = int(role_spec.get("timeout_ms", self.config.llm.request_timeout_ms))
        messages = self._vision_messages(role_spec, image, prompt)
        cascade = _VisionCascade(started=time.monotonic())
        # Пустой ответ рассуждающей модели детерминирован: тот же промпт при
        # том же лимите токенов снова съест лимит размышлениями. Поэтому пустота
        # — это сразу следующая модель, а не повтор той же.
        escalate_empty = bool(role_spec.get("escalate_on_empty", True))

        for index, spec in enumerate(chain):
            last_spec = index == len(chain) - 1
            limit = self._vision_limit(index, role_spec, max_attempts)
            timeout_ms = _model_timeout(spec, role_spec, default_timeout)
            if budget is not None:
                budget.check()
                budget.note_attempt()
                timeout_ms = max(1, int(budget.clamp(timeout_ms / 1000.0) * 1000))
            try:
                client = build_client(spec, _api_key(spec), timeout_ms)
            except LLMError as exc:
                cascade.last_error = exc
                cascade.failed.append(spec)
                log.info("Роль %s: модель %s пропущена (%s)", role, spec.id, exc)
                continue

            outcome, result = await self._vision_try_model(
                spec,
                _VisionAttempt(
                    role=role,
                    role_spec=role_spec,
                    messages=messages,
                    params=params,
                    client=client,
                    limit=limit,
                    last_spec=last_spec,
                    index=index,
                    require_scene=require_scene,
                    escalate_empty=escalate_empty,
                    budget=budget,
                    cascade=cascade,
                ),
            )
            if outcome == "result" and result is not None:
                return result

        return self._vision_finish(role, cascade)

    def _vision_messages(
        self,
        role_spec: dict[str, Any],
        image: bytes,
        prompt: str,
    ) -> list[dict[str, Any]]:
        """Запрос к модели зрения: текст и картинка одним сообщением."""
        data_uri = image_data_uri(
            image,
            max_side=int(role_spec.get("image_max_side", 0) or 0),
            quality=int(role_spec.get("image_quality", 85) or 85),
        )
        return [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_uri}},
                ],
            }
        ]

    def _vision_limit(
        self,
        index: int,
        role_spec: dict[str, Any],
        max_attempts: int | None,
    ) -> int:
        """Сколько попыток у этой модели.

        У запасной модели по умолчанию одна попытка: если основная
        отказалась, повторять детерминированный отказ бессмысленно.
        """
        if max_attempts is not None:
            return max(1, int(max_attempts))
        if index == 0:
            return max(1, int(role_spec.get("retries", 0)) + 1)
        return max(1, int(role_spec.get("fallback_retries", 0)) + 1)

    async def _vision_try_model(
        self,
        spec: ModelSpec,
        attempt: _VisionAttempt,
    ) -> tuple[str, VisionResult | None]:
        """Попытки одной модели: описание, отказ, пустота или ошибка.

        Итог: ("result", описание) — ответ найден, ("next_model", None) —
        перейти к следующей модели, ("retry", None) — повторить эту же.
        """
        role = attempt.role
        role_spec = attempt.role_spec
        cascade = attempt.cascade
        limit = attempt.limit
        # Ответ без сцены — повод спросить ещё раз, но это не повод
        # повторять зависшую модель: поэтому у роли отдельный запас на
        # сцену (scene_retries), а не общий счётчик попыток.
        scene_retries = max(0, int(role_spec.get("scene_retries", 0) or 0))
        attempt_no = 0
        attempts_left = limit
        # Сколько запросов по этой модели уже учтено: клиент один на все
        # попытки, а счётчик запросов у него общий.
        counted = 0
        while attempts_left > 0:
            attempt_no += 1
            attempts_left -= 1
            if attempt.budget is not None:
                attempt.budget.check()
                attempt.budget.note_attempt()
            # Лимит роли — тоже перед каждой попыткой: повтор «на сцену»
            # не должен проскакивать мимо исчерпанного лимита.
            self._check_budget(role)
            attempt_started = time.monotonic()
            try:
                async with self.gate.slot(role):
                    # Скорость апстрима считаем от отправки запроса, а не от
                    # входа в каскад: ожидание места в очереди — наша задержка.
                    attempt_started = time.monotonic()
                    text = await attempt.client.complete(
                        attempt.messages, _params(spec, role_spec, attempt.params)
                    )
            except (LLMError, OSError) as exc:
                counted = self._count_requests(role, attempt.client, counted)
                self._vision_note_error(
                    attempt, spec, attempt_no, attempt_started, exc
                )
                continue

            counted = self._count_requests(role, attempt.client, counted)
            served_by = str(getattr(attempt.client, "last_served_by", "") or "")
            if _is_substituted(served_by, spec):
                # Шлюз умеет тихо отдать другую модель и назвать её
                # запрошенным именем. Для зрения это важнее, чем для
                # диалога: чужой отказ иначе запишется как отказ основной модели.
                self._vision_note_substituted(
                    attempt, spec, attempt_no, attempt_started, served_by
                )
                # Подмена обычно означает, что модели нет в каталоге и
                # шлюз подставит её же снова — сразу идём к запасной.
                if not attempt.last_spec:
                    return "next_model", None
                continue

            value = (text or "").strip()
            if not value:
                self._vision_note_empty(
                    attempt, spec, attempt_no, attempt_started, served_by
                )
                # Сразу к запасной модели: повторять модель, у которой
                # лимит токенов ушёл на размышления, — это ещё минута
                # молчания ради того же пустого ответа.
                if attempt.escalate_empty and not attempt.last_spec:
                    return "next_model", None
                continue

            if is_refusal(value):
                self._vision_note_refusal(
                    attempt, spec, attempt_no, attempt_started, served_by, value
                )
                # Отказ на откровенном кадре детерминирован: не тратим
                # попытки, сразу отдаём тот же кадр следующей модели.
                if role_spec.get("escalate_on_refusal") and not attempt.last_spec:
                    return "next_model", None
                continue

            vague = is_vague_adult(value)
            scene_missing = attempt.require_scene and "СЦЕНА" not in value.upper()
            cascade.attempt_ms = (time.monotonic() - attempt_started) * 1000
            result = VisionResult(
                text=value,
                alias=spec.alias,
                vague=vague,
                degraded=vague and attempt.index > 0,
                scene_missing=scene_missing,
                attempts=cascade.attempts,
            )
            cascade.attempts.append(
                {
                    "alias": spec.alias,
                    "attempt": attempt_no,
                    "status": "ok",
                    "chars": len(value),
                    "vague": vague,
                    "scene_missing": scene_missing,
                    "served_by": served_by,
                    "seconds": round(time.monotonic() - attempt_started, 1),
                }
            )
            # Слабое описание откровенного кадра — повод отдать тот же
            # кадр точной модели, но не повод терять то, что уже есть.
            if vague and role_spec.get("escalate_on_vague") and not attempt.last_spec:
                cascade.candidates.append(result)
                return "next_model", None
            if scene_missing and (attempt_no < limit or attempt_no <= scene_retries):
                # Модель ответила, но без сцены: спросим ещё раз. Это
                # дешёвый повтор (модель уже ответила), в отличие от
                # повтора зависшей модели.
                cascade.candidates.append(result)
                # Повтор без сцены разрешён, даже если общий запас попыток
                # уже исчерпан: счётчик возвращается на одну попытку.
                attempts_left = max(attempts_left, 1)
                continue
            self.record_call(
                role,
                (time.monotonic() - cascade.started) * 1000,
                True,
                spec.alias,
                first_chunk_ms=cascade.attempt_ms,
                attempts=cascade.attempts,
            )
            return "result", result
        return "next_model", None

    def _vision_note_error(
        self,
        attempt: _VisionAttempt,
        spec: ModelSpec,
        attempt_no: int,
        attempt_started: float,
        exc: Exception,
    ) -> None:
        """Попытка упала: отметить это в каскаде и в статистике."""
        role = attempt.role
        cascade = attempt.cascade
        self.record_failure(role, _failure_kind(exc))
        cascade.last_error = exc
        cascade.failed.append(spec)
        cascade.attempts.append(
            {
                "alias": spec.alias,
                "attempt": attempt_no,
                "status": "error",
                "error": type(exc).__name__,
                "seconds": round(time.monotonic() - attempt_started, 1),
            }
        )
        # Провал попытки — тоже вызов: иначе в статистике видно
        # только удачные ответы, а каскад выглядит короче, чем был.
        self.record_call(
            role,
            (time.monotonic() - cascade.started) * 1000,
            False,
            spec.alias,
            first_chunk_ms=(time.monotonic() - attempt_started) * 1000,
            attempts=cascade.attempts,
        )
        log.info(
            "Роль %s: модель %s не разглядела картинку (%s), попытка %s/%s",
            role,
            spec.id,
            exc,
            attempt_no,
            attempt.limit,
        )

    def _vision_note_substituted(
        self,
        attempt: _VisionAttempt,
        spec: ModelSpec,
        attempt_no: int,
        attempt_started: float,
        served_by: str,
    ) -> None:
        """Шлюз ответил другой моделью — это не ответ на наш запрос."""
        role = attempt.role
        cascade = attempt.cascade
        cascade.last_error = LLMUnavailable(
            f"{spec.id}: шлюз подменил модель на {served_by}"
        )
        cascade.failed.append(spec)
        self.record_failure(role, "substituted")
        cascade.attempts.append(
            {
                "alias": spec.alias,
                "attempt": attempt_no,
                "status": "substituted",
                "served_by": served_by,
                "seconds": round(time.monotonic() - attempt_started, 1),
            }
        )
        log.warning("Роль %s: просили %s, шлюз ответил %s", role, spec.id, served_by)

    def _vision_note_empty(
        self,
        attempt: _VisionAttempt,
        spec: ModelSpec,
        attempt_no: int,
        attempt_started: float,
        served_by: str,
    ) -> None:
        """Модель ответила пустотой: лимит ушёл на размышления."""
        role = attempt.role
        cascade = attempt.cascade
        cascade.attempts.append(
            {
                "alias": spec.alias,
                "attempt": attempt_no,
                "status": "empty",
                "served_by": served_by,
                "seconds": round(time.monotonic() - attempt_started, 1),
            }
        )
        cascade.empty_models.append(spec.alias)
        self.record_failure(role, "empty")
        self.record_call(
            role,
            (time.monotonic() - cascade.started) * 1000,
            False,
            spec.alias,
            first_chunk_ms=(time.monotonic() - attempt_started) * 1000,
            attempts=cascade.attempts,
        )
        log.info(
            "Роль %s: модель %s вернула пустой ответ (попытка %s/%s)",
            role,
            spec.id,
            attempt_no,
            attempt.limit,
        )

    def _vision_note_refusal(
        self,
        attempt: _VisionAttempt,
        spec: ModelSpec,
        attempt_no: int,
        attempt_started: float,
        served_by: str,
        value: str,
    ) -> None:
        """Модель отказалась описывать кадр: это не описание."""
        role = attempt.role
        cascade = attempt.cascade
        cascade.refusals.append(value)
        self.record_failure(role, "refusal")
        cascade.attempts.append(
            {
                "alias": spec.alias,
                "attempt": attempt_no,
                "status": "refusal",
                "chars": len(value),
                "served_by": served_by,
                "seconds": round(time.monotonic() - attempt_started, 1),
            }
        )
        log.info(
            "Роль %s: модель %s отказалась (попытка %s/%s)",
            role,
            spec.id,
            attempt_no,
            attempt.limit,
        )

    def _vision_finish(self, role: str, cascade: _VisionCascade) -> VisionResult:
        """Итог каскада: лучшее описание, отказ или честная ошибка."""
        if cascade.candidates:
            best = _best_candidate(cascade.candidates)
            best.attempts = cascade.attempts
            # Это запасное общее описание: точная модель не ответила.
            best.degraded = True
            self.record_call(
                role,
                (time.monotonic() - cascade.started) * 1000,
                True,
                best.alias,
                first_chunk_ms=cascade.attempt_ms,
                attempts=cascade.attempts,
            )
            return best

        if cascade.refusals:
            raise VisionRefused(
                "все модели зрения отказались описывать этот кадр",
                adult=any(is_adult_refusal(text) for text in cascade.refusals),
            )

        if cascade.last_error is None and cascade.empty_models:
            # Ни одна модель не ответила, но и не упала: все вернули пустоту.
            # Причина обычно одна — лимит токенов ушёл на размышления.
            names = ", ".join(dict.fromkeys(cascade.empty_models))
            detail = f"модели {names} вернули пустой ответ (лимит ушёл на размышления)"
        elif cascade.last_error is None:
            detail = "у моделей нет ответа"
        else:
            detail = str(cascade.last_error)

        raise LLMUnavailable(
            f"Ни одна модель роли '{role}' не разглядела картинку: "
            f"{detail}{_failure_hint(cascade.failed)}"
        )

    async def describe_image(
        self,
        role: str,
        image: bytes,
        prompt: str,
        params: dict[str, Any] | None = None,
        *,
        require_scene: bool = False,
        max_attempts: int | None = None,
    ) -> str:
        """Текст описания. Отказ всех моделей поднимает VisionRefused."""
        result = await self.describe_image_result(
            role,
            image,
            prompt,
            params,
            require_scene=require_scene,
            max_attempts=max_attempts,
        )
        return result.text

    # --- Пробы ----------------------------------------------------------------
    def load_probes(self, conn: sqlite3.Connection) -> None:
        rows = conn.execute("SELECT * FROM model_probe").fetchall()
        self.probes = {row["model_alias"]: ProbeResult.from_row(row) for row in rows}

    def save_probe(
        self, conn: sqlite3.Connection, alias: str, model_id: str, ok: bool, details: dict[str, Any]
    ) -> None:
        conn.execute(
            "INSERT INTO model_probe(model_alias, model_id, probed_at, ok, details) "
            "VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(model_alias) DO UPDATE SET model_id=excluded.model_id, "
            "probed_at=excluded.probed_at, ok=excluded.ok, details=excluded.details",
            (
                alias,
                model_id,
                datetime.now(UTC).isoformat(timespec="seconds"),
                int(ok),
                json.dumps(details, ensure_ascii=False),
            ),
        )
        self.probes[alias] = ProbeResult(
            ok=ok, probed_at=datetime.now(UTC).isoformat(timespec="seconds"), details=details
        )


def _failure_hint(failed: list[ModelSpec]) -> str:
    """Подсказка по неудачным попыткам.

    Когда все модели роли ходят через один шлюз, молчание всех сразу — это
    почти всегда сам шлюз, а не модели: без подсказки в логе остаётся
    «All connection attempts failed», и кажется, что сломано всё.
    """
    hosts = {spec.base_url.rstrip("/") for spec in failed}
    if len(hosts) == 1:
        return f" Проверь шлюз {next(iter(hosts))}: он один на все модели роли."
    if len(hosts) > 1:
        # Последняя ошибка может быть локальной, но это не должно скрывать
        # отказ внешнего шлюза раньше по каскаду.
        return " Проверь шлюзы " + ", ".join(sorted(hosts)) + ": все пути роли отказали."
    return ""


def _best_candidate(candidates: list[VisionResult]) -> VisionResult:
    """Лучший из уже полученных ответов: сначала полнота, потом длина.

    Нужен, когда точная модель так и не ответила, а общее описание уже есть:
    лучше сохранить его с пометкой «неточно», чем потерять кадр целиком.
    """
    return max(
        candidates,
        key=lambda item: (not item.scene_missing, len(item.text), not item.vague),
    )


def _model_timeout(spec: ModelSpec, role_spec: dict[str, Any], default_ms: int) -> int:
    """Таймаут конкретной модели: у медленной модели в слежении свой запас."""
    per_model = role_spec.get("timeouts_ms") or {}
    return int(per_model.get(spec.alias, role_spec.get("timeout_ms", default_ms)))


def _params(spec: ModelSpec, role_spec: dict[str, Any], params: dict[str, Any] | None) -> dict:
    """Параметры вызова: умолчания модели -> умолчания роли -> разовые параметры.

    Именно в этом порядке: роль может переопределить модель (например, снять
    reasoning_effort для суммаризации), а разовый вызов — всё остальное.
    """
    return dict(spec.params) | dict(role_spec.get("params") or {}) | dict(params or {})


def _first_chunk_timeout(spec: ModelSpec, role_spec: dict[str, Any]) -> float:
    """Сколько ждём первого куска текста.

    Модель сначала думает, и у reasoning-моделей это заметная пауза. Роль
    может задать своё число; иначе — общий запас.
    """
    override = role_spec.get("first_chunk_timeout_ms")
    if override:
        return int(override) / 1000
    return FIRST_CHUNK_TIMEOUT_S


def _thinking_chunk_timeout(role_spec: dict[str, Any]) -> float:
    """Сколько ждём первого текста, пока модель заметно думает.

    Молчание в потоке — верный признак, что модель или сеть не в порядке.
    А вот идущие размышления — не признак: на откровенной реплике minimax
    думает минуту с лишним и только потом говорит. Ноль значит «не ждать
    дольше обычного».
    """
    override = int(role_spec.get("first_chunk_thinking_ms", 0) or 0)
    return override / 1000 if override > 0 else 0.0


async def _await_first_text(
    agen: AsyncIterator[str],
    *,
    silent_s: float,
    thinking_s: float,
    ticks: ChunkCounter,
) -> str:
    """Первый кусок текста, но с разной меркой для тишины и для размышлений.

    ticks считает все чанки, пришедшие от модели (размышления тоже). Если
    счёт растёт — модель жива, и поводок продлевается до thinking_s; если
    поток молчит — рубим на silent_s, как раньше.
    """
    deadline = time.monotonic() + silent_s
    task: asyncio.Task[str] = asyncio.ensure_future(anext(agen))
    try:
        while True:
            seen = ticks.count
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError
            done, _ = await asyncio.wait({task}, timeout=remaining)
            if done:
                return task.result()
            if ticks.count != seen and thinking_s > silent_s:
                deadline = time.monotonic() + thinking_s
    except BaseException:
        if not task.done():
            task.cancel()
        raise


def _api_key(spec: ModelSpec) -> str:
    """Ключ берётся у провайдера модели: имя переменной — в models.yaml."""
    import os

    env_name = spec.api_key_env or ""
    if not env_name and not spec.api_key_default:
        raise LLMAuthError(
            f"У модели '{spec.alias}' не задан api_key_env: ключ взять неоткуда."
        )
    key = os.environ.get(env_name, "") if env_name else ""
    key = key or spec.api_key_default or ""
    if not key:
        raise LLMAuthError(f"{env_name} не задан. Скопируй .env.example в .env и впиши ключ.")
    return key


__all__ = [
    "Router",
    "ProbeResult",
    "BudgetExceeded",
    "LLMAuthError",
    "LLMError",
    "LLMUnavailable",
]
