"""Её собственные файлы: то, что она пишет сама.

Песочница — из политики (`tools_policy.yaml` → `filesystem.sandbox_roots`).
Правило одно: путь должен лежать внутри разрешённой папки, поэтому она может
писать только себе (например в `data/her`) и никуда больше.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

# Сколько текста за раз принимает запись: больше — это уже не заметка.
MAX_WRITE_CHARS = 20000
# Сколько строк отдаёт чтение.
MAX_READ_LINES = 400


def _resolve(root: Path, raw: str) -> Path:
    """Путь относительно корня репозитория."""
    candidate = Path(str(raw or "").strip())
    if not candidate.is_absolute():
        candidate = Path(root) / candidate
    return candidate


def write_file(
    root: Path, path: str, text: str, *, append: bool = False
) -> dict[str, Any]:
    """Записать (или дописать) файл."""
    target = _resolve(root, path)
    body = str(text or "")[:MAX_WRITE_CHARS]
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a" if append else "w", encoding="utf-8") as handle:
            handle.write(body)
    except OSError as exc:
        return {"ok": False, "reason": f"не записалось: {exc}"}
    return {
        "ok": True,
        "path": str(target.relative_to(Path(root)))
        if str(target).startswith(str(root))
        else str(target),
        "chars": len(body),
    }


def read_file(root: Path, path: str, limit: int = MAX_READ_LINES) -> dict[str, Any]:
    """Прочитать файл."""
    target = _resolve(root, path)
    if not target.exists():
        return {"ok": False, "reason": "файла нет"}
    if not target.is_file():
        return {"ok": False, "reason": "это не файл"}
    try:
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        return {"ok": False, "reason": f"не читается: {exc}"}
    return {
        "ok": True,
        "path": str(target),
        "lines": lines[: max(1, int(limit))],
        "total_lines": len(lines),
    }


def list_dir(root: Path, path: str = "") -> dict[str, Any]:
    """Что лежит в папке."""
    target = _resolve(root, path) if path else Path(root)
    if not target.exists():
        return {"ok": False, "reason": "папки нет"}
    if not target.is_dir():
        return {"ok": False, "reason": "это не папка"}
    items: list[dict[str, Any]] = []
    try:
        for child in sorted(target.iterdir()):
            try:
                size = child.stat().st_size if child.is_file() else 0
            except OSError:
                size = 0
            items.append(
                {
                    "name": child.name,
                    "path": str(child),
                    "dir": child.is_dir(),
                    "bytes": size,
                }
            )
    except OSError as exc:
        return {"ok": False, "reason": f"не прочиталась: {exc}"}
    return {"ok": True, "path": str(target), "items": items[:200]}


__all__ = ["MAX_READ_LINES", "MAX_WRITE_CHARS", "list_dir", "read_file", "write_file"]
