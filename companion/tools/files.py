"""Правила для файлов, которые она отправляет.

Отправка файла — это вынос данных с компьютера вовне, поэтому список
разрешённого узкий: её собственные рабочие файлы (снимки экрана, присланные
картинки, скачанное) и те файлы, которые он назвал своими словами. Всё
остальное — мимо, даже если файл существует.

Правила живут здесь, а не в промпте: личность их не видит и не может
ослабить. Список папок — в политике (`tools_policy.yaml` → `filesystem`).
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

# Путь в сообщении: «C:\Users\...\pic.png» или «data/screenshots/shot.png».
_PATH_RE = re.compile(
    r"[A-Za-z]:[\\/][^\s<>\"'|]+"
    r"|data[\\/][A-Za-z0-9_./\\-]+",
    re.IGNORECASE,
)

# Сколько его последних сообщений смотрят: он мог назвать файл минуту назад.
MENTION_WINDOW = 30


def attach_roots(root: Path, policy: dict[str, Any]) -> list[Path]:
    """Папки, из которых файлы отправлять можно: из политики."""
    fs = (policy or {}).get("filesystem") or {}
    names = fs.get("attach_roots") or []
    return [(Path(root) / str(name)).resolve() for name in names]


def mentioned_files(
    conn: Any,
    root: Path,
    limit: int = MENTION_WINDOW,
    *,
    channel: str = "",
    chat_id: str = "",
    forbidden: list[str] | None = None,
) -> set[Path]:
    """Файлы, которые он назвал в последних сообщениях.

    Путь он мог назвать по-разному: целиком, с кавычками, через «например».
    Ищем похожие на путь куски текста и оставляем те, что действительно есть.

    Три правила, иначе «названный файл» становится лазейкой:
      * путь с «..» не считается названным — иначе «data/her/../../.env»
        схлопывается в настоящий файл с ключами;
      * сообщения смотрятся только в той же беседе, откуда пришёл вызов:
        чужая реплика из серверного канала не должна разрешать отправку;
      * запрещённые политикой места остаются запрещёнными, даже если он назвал
        их вслух.
    """
    if conn is None:
        return set()
    try:
        if channel or chat_id:
            rows = conn.execute(
                "SELECT text FROM messages WHERE role = 'user' AND channel = ? AND chat_id = ? "
                "ORDER BY id DESC LIMIT ?",
                (channel, chat_id, int(limit)),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT text FROM messages WHERE role = 'user' ORDER BY id DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
    except Exception as exc:  # noqa: BLE001 - базы может не быть
        log.debug("Не прочитала его сообщения: %s", exc)
        return set()
    base = Path(root)
    out: set[Path] = set()
    for row in rows:
        text = str(row[0] or "")
        for match in _PATH_RE.findall(text):
            raw = match.strip().strip('"\'()[]{}<>')
            if _has_parent_segment(raw):
                continue
            candidate = Path(raw)
            if not candidate.is_absolute():
                candidate = base / candidate
            try:
                resolved = candidate.resolve()
            except OSError:
                continue
            if _is_forbidden(resolved, forbidden):
                continue
            if resolved.is_file():
                out.add(resolved)
    return out


def _has_parent_segment(raw: str) -> bool:
    """Есть ли в пути «..» — до того, как путь схлопнется.

    «data/her/../../.env» после resolve() — это настоящий файл с ключами,
    а называл он папку. Такое имя не считается названным.
    """
    parts = str(raw or "").replace("\\", "/").split("/")
    return ".." in parts


def _is_forbidden(resolved: Path, forbidden: list[str] | None) -> bool:
    """Запрещённые политикой места — даже если он назвал их вслух."""
    lowered = str(resolved).lower().replace("\\", "/")
    for entry in forbidden or []:
        marker = str(entry).lower().replace("\\", "/")
        if marker and lowered.startswith(marker):
            return True
    return False


def resolve_sendable(
    path: str,
    *,
    root: Path,
    max_bytes: int,
    roots: list[Path],
    allowed: set[Path] | None = None,
) -> tuple[Path | None, str]:
    """Можно ли отправить этот файл. Возвращает путь и причину отказа.

    Пустая причина — значит, можно.
    """
    raw = str(path or "").strip().strip('"')
    if not raw:
        return None, "не указан файл"
    base = Path(root)
    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = base / candidate
    try:
        resolved = candidate.resolve()
    except OSError:
        return None, "не поняла путь"
    if not resolved.exists():
        return None, "файла нет"
    if not resolved.is_file():
        return None, "это не файл"
    try:
        size = resolved.stat().st_size
    except OSError:
        return None, "файл не читается"
    if size <= 0:
        return None, "файл пустой"
    if max_bytes and size > max_bytes:
        return None, f"файл слишком большой ({size // 1024} КБ)"
    inside = any(resolved == folder or folder in resolved.parents for folder in roots)
    if not inside and resolved not in (allowed or set()):
        return None, "это не её файл и ты его не называл"
    return resolved, ""


def save_download(data: bytes, filename: str, root: Path) -> str:
    """Положить скачанный файл в data/downloads: чтобы можно было отправить.

    Имя файла из сети не доверяем: оставляем только безопасные символы.
    """
    from ..channels.attachments import _SAFE_NAME

    try:
        folder = Path(root) / "data" / "downloads"
        folder.mkdir(parents=True, exist_ok=True)
        safe = _SAFE_NAME.sub("_", filename or "file.bin")[-60:] or "file.bin"
        target = folder / safe
        index = 1
        while target.exists():
            stem, _, suffix = safe.rpartition(".")
            target = folder / (f"{stem or safe}_{index}.{suffix}" if stem else f"{safe}_{index}")
            index += 1
        target.write_bytes(data)
        return str(target)
    except OSError as exc:  # noqa: BLE001 - файл не сохранился
        log.info("Скачанный файл не сохранил: %s", exc)
        return ""


__all__ = [
    "MENTION_WINDOW",
    "attach_roots",
    "mentioned_files",
    "resolve_sendable",
    "save_download",
]
