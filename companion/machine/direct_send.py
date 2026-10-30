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

import asyncio
import hashlib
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

# Сколько секунд одинаковый экран не отправляется в ту же беседу второй раз.
# Важно именно содержимое кадра: другой экран проходит даже сразу после
# предыдущего.
DEFAULT_REPEAT_WINDOW = 60.0

# Подпись, когда модель не дала своей.
DEFAULT_CAPTION = "вот, как сейчас выглядит экран"

# Сколько максимум можно ждать перед снимком («через 5 секунд»).
DEFAULT_MAX_DELAY = 30.0

# Что отправляли в каждую беседу: хэш кадра -> когда.
_sent_hashes: dict[str, dict[str, float]] = {}


@dataclass(frozen=True)
class DirectSendSettings:
    """Настройки прямой отправки снимка экрана."""

    # Включено ли вообще.
    enabled: bool = False
    # Закрывать ли личные окна на кадре. Пользователь решает это в политике.
    mask: bool = True
    # Папка, где лежит кадр, пока он отправляется.
    folder: str = DEFAULT_FOLDER
    # Пауза перед повторной отправкой того же самого кадра в ту же беседу.
    repeat_window_seconds: float = DEFAULT_REPEAT_WINDOW
    # Подпись по умолчанию, если модель не дала своей.
    default_caption: str = DEFAULT_CAPTION
    # Больше этого ждать перед снимком нельзя.
    max_delay_seconds: float = DEFAULT_MAX_DELAY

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
    caption = str(raw.get("default_caption") or DEFAULT_CAPTION).strip() or DEFAULT_CAPTION
    try:
        max_delay = float(raw.get("max_delay_seconds", DEFAULT_MAX_DELAY))
    except (TypeError, ValueError):
        max_delay = DEFAULT_MAX_DELAY
    if max_delay < 0:
        max_delay = 0.0
    return DirectSendSettings(
        enabled=bool(raw.get("enabled", False)),
        mask=bool(raw.get("mask", True)),
        folder=folder,
        repeat_window_seconds=repeat,
        default_caption=caption,
        max_delay_seconds=max_delay,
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
    return not any(target == other or other in target.parents for other in forbidden)


def screenshot_allowed(policy: dict[str, Any] | None = None) -> bool:
    """Разрешён ли снимок экрана политикой."""
    observation = (policy or {}).get("machine_observation") or {}
    return "screenshot" in set(observation.get("allowed") or [])


def _target_key(friend: str, server: str, channel: str, chat_id: str = "") -> str:
    """Ключ беседы: в одну и ту же отправку повторяться незачем."""
    return "|".join(
        [
            str(friend or "").strip().casefold(),
            str(server or "").strip().casefold(),
            str(channel or "").strip().casefold(),
            str(chat_id or "").strip().casefold(),
        ]
    )


def file_digest(path: Path | str) -> str:
    """Хэш содержимого файла: по нему один и тот же кадр узнаётся.

    Считается по байтам, а не по имени: имя у каждого снимка своё, а
    содержимое может быть тем же самым.
    """
    digest = hashlib.sha256()
    try:
        with Path(path).open("rb") as handle:
            for chunk in iter(lambda: handle.read(65536), b""):
                digest.update(chunk)
    except OSError as exc:  # хэш не критичен для отправки
        log.info("Хэш снимка не посчитан: %s", exc)
        return ""
    return digest.hexdigest()


def sent_recently(target: str, window: float, digest: str = "") -> bool:
    """Отправляли ли в эту беседу только что такой-то кадр.

    Сравнивается содержимое кадра, а не время: другой экран пройдёт даже
    сразу после предыдущего, а вот тот же самый — нет.
    """
    if window <= 0:
        return False
    hashes = _sent_hashes.get(target)
    if not hashes:
        return False
    if not digest:
        # Без хэша сравнивать нечего: считаем, что кадр новый.
        return False
    when = hashes.get(digest)
    if when is None:
        return False
    return (time.monotonic() - when) < window


def note_sent(target: str, window: float, digest: str = "") -> None:
    """Запомнить: в эту беседу только что отправляли такой-то кадр."""
    now = time.monotonic()
    hashes = _sent_hashes.setdefault(target, {})
    if digest:
        hashes[digest] = now
    # Старое забываем: память не должна расти вечно.
    for key, when in list(hashes.items()):
        if now - when > 3600:
            hashes.pop(key, None)


def reset_state() -> None:
    """Забыть все отправки. Для тестов и перезапуска."""
    _sent_hashes.clear()


def _remove(path: Path) -> None:
    """Удалить кадр: на диске незакрытого снимка остаться не должно."""
    try:
        path.unlink()
    except OSError as exc:  # чистка не критична
        log.info("Снимок после отправки не убран: %s", exc)


async def _resolve_area(
    window: str,
) -> tuple[tuple[int, int, int, int] | None, str, str]:
    """Куда снимать: область экрана, название окна и причина отказа.

    Пустое окно — весь виртуальный экран. Название окна ищется по заголовку,
    как это делает `screen.capture`: тот же список окон, тот же смысл.
    """
    want = str(window or "").strip()
    if not want or want.casefold() in screen.WHOLE_SCREEN_WORDS:
        return None, "", ""
    found = await asyncio.to_thread(screen.find_window, want)
    if found is None:
        return None, "", f"окно «{want}» не нашлось"
    rect = await asyncio.to_thread(screen.window_rect, found[0])
    if rect is None:
        return None, "", f"окно «{found[1]}» не показать нечем"
    return rect, found[1], ""


def _screen_refusal(
    settings: DirectSendSettings,
    bot: Any,
    policy: dict[str, Any] | None,
    root: Path,
) -> str:
    """Причина отказа до съёмки; пустая строка — можно снимать."""
    if not settings.active():
        return "прямая отправка снимков выключена политикой"
    if bot is None:
        return "Discord не подключён"
    if not screenshot_allowed(policy):
        return "снимки экрана запрещены политикой"
    folder = folder_path(root, settings)
    if not folder_is_private(folder, root, policy):
        return "папка для снимков доступна ей: отправлять отсюда нельзя"
    return ""


async def _capture_for_send(
    folder: Path, settings: DirectSendSettings, region: tuple[int, int, int, int] | None, primary: bool
) -> Path | None:
    """Снять экран в папку отправки; None — снимок не получился."""
    dest = screen.shot_path(folder, "send")
    return await asyncio.to_thread(
        screen.capture_screen, dest, mask=settings.mask, region=region, primary=primary
    )


async def _file_size(path: Path) -> int:
    """Размер файла снимка; не посчитан — ноль."""
    try:
        return (await asyncio.to_thread(path.stat)).st_size
    except OSError:
        return 0


async def _deliver(
    bot: Any,
    path: Path,
    text: str,
    friend: str,
    server: str,
    channel: str,
    chat_id: str,
) -> Any:
    """Отправить файл и убрать его с диска; ответ — как от бота."""
    try:
        result = await bot.send_file(
            path=str(path),
            caption=text,
            chat=str(friend or ""),
            server=str(server or ""),
            channel=str(channel or ""),
            chat_id=str(chat_id or ""),
        )
    except Exception as exc:  # noqa: BLE001 - отправка не должна ронять сервис
        log.info("Снимок в Discord не ушёл: %s", exc)
        result = {"ok": False, "reason": str(exc) or type(exc).__name__}
    finally:
        # Файл удаляется всегда: незакрытый снимок на диске — лишний риск.
        await asyncio.to_thread(_remove, path)
    return result


async def send_screen(  # noqa: PLR0913 - публичный вызов из слоя инструментов
    bot: Any,
    *,
    root: Path,
    policy: dict[str, Any] | None = None,
    caption: str = "",
    friend: str = "",
    server: str = "",
    channel: str = "",
    chat_id: str = "",
    window: str = "",
    primary: bool = False,
    delay_seconds: float = 0.0,
) -> dict[str, Any]:
    """Снять экран и отправить его в Discord, не показывая модели.

    Возвращает только метаданные: что отправлено, куда и какого размера.
    Ни байтов, ни пути к файлу, ни описания содержимого в результате нет —
    иначе содержимое вернулось бы к ней через контекст.

    Цель по умолчанию — текущая беседа (chat_id). Если её нет или это не
    Discord, снимок уходит в его личку.

    Повтор определяется содержимым кадра: тот же самый экран второй раз не
    уходит, а другой проходит сразу.
    """
    settings = settings_from_policy(policy)
    refusal = _screen_refusal(settings, bot, policy, root)
    if refusal:
        return {"ok": False, "reason": refusal}
    folder = folder_path(root, settings)
    target = _target_key(friend, server, channel, chat_id)
    region, window_title, error = await _resolve_area(window)
    if error:
        return {"ok": False, "reason": error}
    delay = max(0.0, float(delay_seconds or 0.0))
    delay = min(delay, settings.max_delay_seconds)
    if delay > 0:
        # Ждём асинхронно: цикл событий в это время не должен стоять.
        await asyncio.sleep(delay)
    path = await _capture_for_send(folder, settings, region, primary)
    if path is None:
        return {"ok": False, "reason": "снимок не получился"}
    size = await _file_size(path)
    width, height = await asyncio.to_thread(screen.image_size, path)
    digest = await asyncio.to_thread(file_digest, path)
    if sent_recently(target, settings.repeat_window_seconds, digest):
        # Тот же самый кадр уже отправляли: второй раз это дубль у человека.
        await asyncio.to_thread(_remove, path)
        return {
            "ok": True,
            "sent": False,
            "detail": "этот экран я уже отправляла только что",
        }
    text = str(caption or "").strip() or settings.default_caption
    result = await _deliver(bot, path, text, friend, server, channel, chat_id)
    if not isinstance(result, dict) or not result.get("ok"):
        reason = ""
        if isinstance(result, dict):
            reason = str(result.get("reason") or "")
        return {"ok": False, "reason": reason or "не отправилось"}
    note_sent(target, settings.repeat_window_seconds, digest)
    return {
        "ok": True,
        "sent": True,
        # Только метаданные: содержимое кадра через модель не проходит.
        "bytes": size,
        "size": f"{width}x{height}" if width else "",
        "masked": settings.mask,
        "window": window_title,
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
