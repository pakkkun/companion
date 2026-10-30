"""Личные окна: она их не видит.

Есть окна, где лежит его личное: почта, диск, переписки. В такое окно она не
смотрит вообще — ни по прямой просьбе, ни сама. А если личное окно просто
видно на экране рядом с работой, его область закрывается чёрным до того, как
кадр уйдёт в модель. Незакрытый кадр не отправляется вообще: лучше она не
увидит ничего, чем увидит чужую почту.

Правила лежат в политике инструментов (tools_policy.yaml, раздел
machine_observation.private_windows): список личных окон — это политика
наблюдения, а не настройка модели, и ослабить его изнутри нельзя.
"""

from __future__ import annotations

import logging
import os
import sys
import time
from dataclasses import dataclass
from typing import Any

log = logging.getLogger(__name__)

IS_WINDOWS = sys.platform == "win32"

# Прямоугольник в координатах экрана: (лево, верх, ширина, высота).
Rect = tuple[int, int, int, int]

# Доля кадра, закрытая личным окном, при которой снимка не будет вовсе.
# Ниже этой доли окно просто закрывают чёрным: остальное на экране видно.
DEFAULT_REFUSE_COVER_RATIO = 0.8

# Имя процесса по pid не меняется, но pid переиспользуется: держим ответ
# недолго, чтобы чужая программа не выдала себя за Discord.
_PROCESS_TTL_SECONDS = 30.0
_process_names: dict[int, tuple[float, str]] = {}


@dataclass(frozen=True)
class PrivateWindowRule:
    """Правило: какое окно считается личным.

    title_contains — куски заголовка окна (без учёта регистра).
    processes — имена процессов, в которых такое окно живёт. Пустой список
    значит «любой процесс»: правило смотрит только на заголовок.
    """

    label: str
    title_contains: tuple[str, ...] = ()
    processes: tuple[str, ...] = ()

    def matches_title(self, title: str) -> bool:
        """Подходит ли заголовок окна под это правило.

        Процесс здесь не смотрится: лишний отказ она переживёт, а вот лишний
        взгляд в почту — нет. Поэтому проверка заголовка всегда ведёт к отказу.
        """
        text = str(title or "").casefold()
        if not text:
            return False
        return any(marker.casefold() in text for marker in self.title_contains if marker)

    def matches(self, title: str, process: str = "") -> bool:
        """Подходит ли окно под правило: заголовок и, если задан, процесс."""
        if not self.matches_title(title):
            return False
        if not self.processes:
            return True
        name = str(process or "").casefold()
        return any(name == item.casefold() for item in self.processes if item)


@dataclass(frozen=True)
class PrivacySettings:
    """Настройки приватности зрения."""

    # Включено ли вообще. Выключено — значит кадры не трогаются.
    enabled: bool = False
    # Закрывать ли личные окна чёрным, если они попали в кадр.
    mask: bool = True
    # Отказывать ли вообще, если кадр целиком закрыт личным окном.
    refuse: bool = True
    # Доля закрытого кадра, при которой снимка не будет вовсе.
    cover_ratio: float = DEFAULT_REFUSE_COVER_RATIO
    # Сами правила: какие окна считаются личными.
    rules: tuple[PrivateWindowRule, ...] = ()

    def active(self) -> bool:
        """Есть ли что закрывать."""
        return bool(self.enabled and self.rules)


@dataclass(frozen=True)
class WindowInfo:
    """Видимое окно: заголовок, процесс и прямоугольник на экране."""

    hwnd: int
    title: str
    class_name: str
    process: str
    rect: Rect


def settings_from_policy(policy: dict[str, Any] | None) -> PrivacySettings:
    """Настройки приватности из политики инструментов.

    Пустая политика — приватности нет: так безопаснее для старых конфигов,
    но правила в tools_policy.yaml есть по умолчанию.
    """
    observation = (policy or {}).get("machine_observation") or {}
    raw = observation.get("private_windows") or {}
    if not isinstance(raw, dict):
        return PrivacySettings()
    rules: list[PrivateWindowRule] = []
    for item in raw.get("rules") or []:
        if not isinstance(item, dict):
            continue
        titles = tuple(
            str(value).strip()
            for value in (item.get("title_contains") or [])
            if str(value).strip()
        )
        processes = tuple(
            str(value).strip()
            for value in (item.get("processes") or [])
            if str(value).strip()
        )
        if not titles and not processes:
            continue
        rules.append(
            PrivateWindowRule(
                label=str(item.get("label") or "").strip() or "личное окно",
                title_contains=titles,
                processes=processes,
            )
        )
    ratio = raw.get("cover_ratio", DEFAULT_REFUSE_COVER_RATIO)
    try:
        cover_ratio = float(ratio)
    except (TypeError, ValueError):
        cover_ratio = DEFAULT_REFUSE_COVER_RATIO
    if cover_ratio <= 0:
        cover_ratio = DEFAULT_REFUSE_COVER_RATIO
    return PrivacySettings(
        enabled=bool(raw.get("enabled", True)),
        mask=bool(raw.get("mask", True)),
        refuse=bool(raw.get("refuse", True)),
        cover_ratio=cover_ratio,
        rules=tuple(rules),
    )


# Настройки, по которым работает весь сервис. Их один раз ставит старт
# сервиса из политики: чтобы правило нельзя было забыть применить в одном
# из путей к снимку.
_settings = PrivacySettings()

# Сколько личных окон закрыто на последнем кадре: модель об этом не знает, и
# без подсказки она решит, что это просто чёрный прямоугольник.
_masked_count = 0


def apply_settings(settings: PrivacySettings) -> PrivacySettings:
    """Задать настройки приватности для всего сервиса."""
    global _settings
    _settings = settings
    return settings


def apply_policy(policy: dict[str, Any] | None) -> PrivacySettings:
    """Взять настройки из политики и применить их."""
    return apply_settings(settings_from_policy(policy))


def default_settings() -> PrivacySettings:
    """Настройки, по которым сейчас работает зрение."""
    return _settings


def note_masked(count: int) -> None:
    """Запомнить, сколько личных окон закрыто на последнем кадре."""
    global _masked_count
    _masked_count = max(0, int(count))


def last_masked() -> int:
    """Сколько личных окон закрыто на последнем кадре."""
    return _masked_count


def _process_name(pid: int) -> str:
    """Имя процесса по его pid."""
    if pid <= 0:
        return ""
    now = time.monotonic()
    cached = _process_names.get(pid)
    if cached is not None and now - cached[0] < _PROCESS_TTL_SECONDS:
        return cached[1]
    name = ""
    try:
        import psutil

        name = str(psutil.Process(pid).name() or "")
    except Exception as exc:  # noqa: BLE001 - процесс мог закрыться
        log.debug("Имя процесса %s не узнать: %s", pid, exc)
    _process_names[pid] = (now, name)
    return name


def visible_windows() -> list[WindowInfo]:
    """Видимые окна: заголовок, процесс и прямоугольник на экране.

    Свои окна и свёрнутые в список не попадают: свёрнутое окно на экране не
    видно, а значит и закрывать нечего.
    """
    if not IS_WINDOWS:
        return []
    try:
        import win32gui  # type: ignore[import-not-found]
        import win32process  # type: ignore[import-not-found]
    except Exception as exc:  # noqa: BLE001 - без pywin32 окон не видно
        log.debug("Окна недоступны: %s", exc)
        return []
    own_pid = os.getpid()
    found: list[WindowInfo] = []

    def _collect(hwnd: int, _param: Any) -> None:
        try:
            if not win32gui.IsWindowVisible(hwnd) or win32gui.IsIconic(hwnd):
                return
            _, pid = win32process.GetWindowThreadProcessId(hwnd)
            if int(pid) == own_pid:
                return
            title = str(win32gui.GetWindowText(hwnd) or "").strip()
            if not title:
                return
            left, top, right, bottom = win32gui.GetWindowRect(hwnd)
            width, height = int(right) - int(left), int(bottom) - int(top)
            if width <= 0 or height <= 0:
                return
            try:
                class_name = str(win32gui.GetClassName(hwnd) or "")
            except Exception:  # noqa: BLE001 - не критично
                class_name = ""
            found.append(
                WindowInfo(
                    hwnd=int(hwnd),
                    title=title,
                    class_name=class_name,
                    process=_process_name(int(pid)),
                    rect=(int(left), int(top), width, height),
                )
            )
        except Exception:  # noqa: BLE001 - окно могло закрыться
            return

    try:
        win32gui.EnumWindows(_collect, None)
    except Exception as exc:  # noqa: BLE001 - перечисление окон может не сработать
        log.debug("Окна не перечислились: %s", exc)
    return found


def matching_windows(
    settings: PrivacySettings | None = None,
) -> list[tuple[WindowInfo, PrivateWindowRule]]:
    """Видимые окна, которые считаются личными."""
    settings = settings or default_settings()
    if not settings.active():
        return []
    found: list[tuple[WindowInfo, PrivateWindowRule]] = []
    for window in visible_windows():
        for rule in settings.rules:
            if rule.matches(window.title, window.process):
                found.append((window, rule))
                break
    return found


def intersect(first: Rect, second: Rect) -> Rect | None:
    """Общая часть двух прямоугольников. None — они не пересекаются."""
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[0] + first[2], second[0] + second[2])
    bottom = min(first[1] + first[3], second[1] + second[3])
    if right <= left or bottom <= top:
        return None
    return left, top, right - left, bottom - top


def mask_rects(
    settings: PrivacySettings | None = None, region: Rect | None = None
) -> list[Rect]:
    """Прямоугольники личных окон, попавших в кадр.

    region — кусок экрана, который снимают: всё, что вне его, в кадр не
    попадёт и закрывать его незачем.
    """
    settings = settings or default_settings()
    rects: list[Rect] = []
    for window, _rule in matching_windows(settings):
        rect = window.rect
        if region is not None:
            rect = intersect(rect, region)
        if rect is None:
            continue
        rects.append(rect)
    return rects


def is_private_title(title: str, settings: PrivacySettings | None = None) -> bool:
    """Личное ли это окно по заголовку.

    Заголовок личного окна — тоже личное: «Входящие (3) - user@gmail.com» или
    «#болото - Discord» модели показывать нельзя.
    """
    settings = settings or default_settings()
    if not settings.active():
        return False
    return any(rule.matches_title(title) for rule in settings.rules)


def refusal_reason(
    settings: PrivacySettings | None = None,
    *,
    region: Rect | None = None,
    title: str = "",
) -> str:
    """Почему смотреть нельзя. Пустая строка — можно.

    Два случая: окно личное целиком (по заголовку или по геометрии кадра) —
    тогда снимка не будет вовсе. Иначе личное окно просто закрывается чёрным.
    """
    settings = settings or default_settings()
    if not settings.active() or not settings.refuse:
        return ""
    for rule in settings.rules:
        if rule.matches_title(title):
            return f"не смотрю сюда: «{rule.label}» — личное окно"
    if region is not None:
        area = max(1, region[2] * region[3])
        for window, rule in matching_windows(settings):
            covered = intersect(window.rect, region)
            if covered is None:
                continue
            share = (covered[2] * covered[3]) / area
            if share >= settings.cover_ratio:
                return f"не смотрю сюда: «{rule.label}» — личное окно"
    return ""


__all__ = [
    "DEFAULT_REFUSE_COVER_RATIO",
    "PrivateWindowRule",
    "PrivacySettings",
    "Rect",
    "WindowInfo",
    "apply_policy",
    "apply_settings",
    "default_settings",
    "intersect",
    "is_private_title",
    "last_masked",
    "mask_rects",
    "matching_windows",
    "note_masked",
    "refusal_reason",
    "settings_from_policy",
    "visible_windows",
]
