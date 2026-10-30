"""Снимок экрана, который уходит в Discord мимо модели.

Обычный взгляд — это кадр в модель: она его видит и знает, что на нём. Здесь
наоборот: снимок всего экрана уходит в беседу Discord сразу, а модель
получает только метаданные («отправлено, два мегабайта, в его личку»).
Содержимое кадра через неё не проходит ни разу — ни в модель, ни в OCR, ни в
её память.

Поэтому кадр лежит в отдельной папке (data/direct): она не входит ни в
песочницу файлов, ни в папки отправки, ни в папки картинок, поэтому прочитать
её нельзя даже потом. Сразу после отправки файл удаляется: на диске не
остаётся ничего.

Закрывать ли личные окна на таком кадре — решение пользователя, и оно лежит
в политике (machine_observation.direct_send.mask).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import screen

log = logging.getLogger(__name__)

# Папка для таких снимков по умолчанию: вне песочницы, вне папок отправки и
# вне папок картинок.
DEFAULT_FOLDER = "data/direct"

# Сколько секунд не отправлять экран в ту же беседу повторно.
DEFAULT_REPEAT_WINDOW = 60.0

# Когда последний раз отправляли в каждую беседу: по этой памяти считается,
# что повтор не нужен.
_sent_at: dict[str, float] = {}


@dataclass(frozen=True)
class DirectSendSettings:
    """Настройки прямой отправки снимка экрана."""

    # Включено ли вообще.
    enabled: bool = False
    # Закрывать ли личные окна на кадре. Пользователь решает это в политике.
    mask: bool = True
    # Папка, где лежит кадр, пока он отправляется.
    folder: str = DEFAULT_FOLDER
    # Пауза перед повторной отправкой в ту же беседу.
    repeat_window_seconds: float = DEFAULT_REPEAT_WINDOW

    def active(self) -> bool:
        """Есть ли чем отправлять."""
        return bool(self.enabled)


def settings_from_policy(policy: dict[str, Any] | None) -> DirectSendSettings:
    """Настройки прямой отправки из политики инструментов.

    Пустая политика — отправки нет: так безопаснее для старых конфигов, а
    правило по умолчанию лежит в tools_policy.yaml.
    """
    observation = (policy or {}).get("machine_observation") or {}
    raw = observation.get("direct_send") or {}
    if not isinstance(raw, dict):
        return DirectSendSettings()
    folder = str(raw.get("folder") or DEFAULT_FOLDER).strip() or DEFAULT_FOLDER
    try:
        repeat = float(raw.get("repeat_window_seconds", DEFAULT_REPEAT_WINDOW))
    except (TypeError, ValueError):
        repeat = DEFAULT_REPEAT_WINDOW
    if repeat < 0:
        repeat = 0.0
    return DirectSendSettings(
        enabled=bool(raw.get("enabled", False)),
        mask=bool(raw.get("mask", True)),
        folder=folder,
        repeat_window_seconds=repeat,
    )


def folder_path(root: Path, settings: DirectSendSettings | None = None) -> Path:
    """Папка, где лежит кадр, пока он отправляется."""
    settings = settings or DirectSendSettings()
    return Path(root) / settings.folder


def folder_is_private(
    folder: Path,
    root: Path,
    policy: dict[str, Any] | None = None,
) -> bool:
    """Папка с кадром недоступна ей: не песочница, не отправка, не картинки.

    Если кадр лежит в папке, которую она может прочитать или отправить сама,
    то «мимо модели» не получится: содержимое вернётся к ней через
    image.look или fs.read. Поэтому такая папка — отказ.
    """
    from ..channels.attachments import image_dirs
    from ..tools.files import attach_roots

    try:
        base = Path(root).resolve()
        target = Path(folder).resolve()
    except OSError:
        return False
    if target != base and base not in target.parents:
        # За пределами проекта писать нельзя: там ей и подавно нечего делать.
        return False
    forbidden: list[Path] = list(attach_roots(base, policy or {}))
    fs = (policy or {}).get("filesystem") or {}
    for key in ("sandbox_roots", "read_only_roots"):
        for name in fs.get(key) or []:
            forbidden.append((base / str(name)).resolve())
    for name in image_dirs():
        forbidden.append((base / str(name)).resolve())
    for other in forbidden:
        if target == other or other in target.parents:
            return False
    return True


def screenshot_allowed(policy: dict[str, Any] | None = None) -> bool:
    """Разрешён ли снимок экрана политикой."""
    observation = (policy or {}).get("machine_observation") or {}
    return "screenshot" in set(observation.get("allowed") or [])


def _target_key(friend: str, server: str, channel: str) -> str:
    """Ключ беседы: в одну и ту же отправку повторяться незачем."""
    return "|".join(
        [
            str(friend or "").strip().casefold(),
            str(server or "").strip().casefold(),
            str(channel or "").strip().casefold(),
        ]
    )


def sent_recently(target: str, window: float) -> bool:
    """Отправляли ли в эту беседу только что."""
    if window <= 0:
        return False
    when = _sent_at.get(target)
    if when is None:
        return False
    return (time.monotonic() - when) < window


def note_sent(target: str, window: float) -> None:
    """Запомнить: в эту беседу только что отправляли."""
    if window <= 0:
        return
    now = time.monotonic()
    _sent_at[target] = now
    # Старое забываем: память не должна расти вечно.
    for key, when in list(_sent_at.items()):
        if now - when > 3600:
            _sent_at.pop(key, None)


def reset_state() -> None:
    """Забыть все отправки. Для тестов и перезапуска."""
    _sent_at.clear()


def _remove(path: Path) -> None:
    """Удалить кадр: на диске незакрытого снимка остаться не должно."""
    try:
        path.unlink()
    except OSError as exc:  # noqa: BLE001 - чистка не критична
        log.info("Снимок после отправки не убран: %s", exc)


async def send_screen(
    bot: Any,
    *,
    root: Path,
    policy: dict[str, Any] | None = None,
    caption: str = "",
    friend: str = "",
    server: str = "",
    channel: str = "",
) -> dict[str, Any]:
    """Снять весь экран и отправить его в Discord, не показывая модели.

    Возвращает только метаданные: что отправлено, куда и какого размера.
    Ни байтов, ни пути к файлу, ни описания содержимого в результате нет —
    иначе содержимое вернулось бы к ней через контекст.
    """
    settings = settings_from_policy(policy)
    if not settings.active():
        return {"ok": False, "reason": "прямая отправка снимков выключена политикой"}
    if bot is None:
        return {"ok": False, "reason": "Discord не подключён"}
    if not screenshot_allowed(policy):
        return {"ok": False, "reason": "снимки экрана запрещены политикой"}
    folder = folder_path(root, settings)
    if not folder_is_private(folder, root, policy):
        return {
            "ok": False,
            "reason": "папка для снимков доступна ей: отправлять отсюда нельзя",
        }
    target = _target_key(friend, server, channel)
    if sent_recently(target, settings.repeat_window_seconds):
        return {
            "ok": True,
            "sent": False,
            "detail": "этот экран я уже отправляла только что",
        }
    dest = screen.shot_path(folder, "send")
    path = screen.capture_screen(dest, mask=settings.mask)
    if path is None:
        return {"ok": False, "reason": "снимок не получился"}
    size = 0
    try:
        size = path.stat().st_size
    except OSError:
        size = 0
    width, height = screen.image_size(path)
    try:
        result = await bot.send_file(
            path=str(path),
            caption=str(caption or ""),
            chat=str(friend or ""),
            server=str(server or ""),
            channel=str(channel or ""),
        )
    except Exception as exc:  # noqa: BLE001 - отправка не должна ронять сервис
        log.info("Снимок в Discord не ушёл: %s", exc)
        result = {"ok": False, "reason": str(exc) or type(exc).__name__}
    finally:
        # Файл удаляется всегда: незакрытый снимок на диске — лишний риск.
        _remove(path)
    if not isinstance(result, dict) or not result.get("ok"):
        reason = ""
        if isinstance(result, dict):
            reason = str(result.get("reason") or "")
        return {"ok": False, "reason": reason or "не отправилось"}
    note_sent(target, settings.repeat_window_seconds)
    return {
        "ok": True,
        "sent": True,
        # Только метаданные: содержимое кадра через модель не проходит.
        "bytes": size,
        "size": f"{width}x{height}" if width else "",
        "masked": settings.mask,
        "target": str(result.get("source") or ""),
    }


__all__ = [
    "DEFAULT_FOLDER",
    "DEFAULT_REPEAT_WINDOW",
    "DirectSendSettings",
    "folder_is_private",
    "folder_path",
    "note_sent",
    "reset_state",
    "screenshot_allowed",
    "send_screen",
    "sent_recently",
    "settings_from_policy",
]
