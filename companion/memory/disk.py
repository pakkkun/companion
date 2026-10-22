"""Вес её домашних данных: сколько места занимает всё, что она помнит."""

import logging
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

# Порог, после которого стоит сказать человеку. Пока лишнее убирается сама
# (ночные сны чистят базу и снимки), но если она не справляется — человек
# должен знать, сколько места занимает проект.
DEFAULT_LIMIT_GB = 10.0

# Папки, которые растут сами по себе и которые стоит показать отдельно.
INTERESTING = ("discord_profile", "screenshots", "attachments", "backups", "downloads", "logs")


def directory_size(path: Path) -> int:
    """Размер папки в байтах. Ошибки чтения не мешают подсчёту."""
    total = 0
    try:
        for item in path.rglob("*"):
            try:
                if item.is_file():
                    total += item.stat().st_size
            except OSError:
                continue
    except OSError:
        return total
    return total


def disk_usage(data_dir: Path, *, limit_gb: float = DEFAULT_LIMIT_GB) -> dict[str, Any]:
    """Сколько места занимает её папка и что именно растёт.

    limit_gb — порог предупреждения. Он в конфиге: это число про диск, а не
    про код.
    """
    data_dir = Path(data_dir)
    total = directory_size(data_dir)
    # Нулевой или отрицательный порог — это забытая настройка, а не «нельзя
    # ничего»: берём значение по умолчанию.
    limit_value = float(limit_gb or 0.0)
    if limit_value <= 0:
        limit_value = DEFAULT_LIMIT_GB
    limit = limit_value * 1024**3
    parts: list[tuple[str, int]] = []
    try:
        for child in data_dir.iterdir():
            if not child.is_dir():
                continue
            parts.append((child.name, directory_size(child)))
    except OSError:
        parts = []
    parts.sort(key=lambda item: item[1], reverse=True)
    return {
        "total_bytes": total,
        "total_gb": round(total / 1024**3, 2),
        "limit_gb": round(limit / 1024**3, 2),
        "over_limit": total > limit,
        "parts": [
            {"name": name, "mb": round(size / 1024**2, 1)}
            for name, size in parts
            if name in INTERESTING and size > 0
        ],
    }


def warn_if_heavy(data_dir: Path, *, limit_gb: float = DEFAULT_LIMIT_GB) -> dict[str, Any]:
    """Посчитать вес и один раз предупредить, если он перевалил за порог."""
    usage = disk_usage(data_dir, limit_gb=limit_gb)
    if usage["over_limit"]:
        log.warning(
            "Она занимает %.1f ГБ (порог %.0f ГБ) — пора чистить",
            usage["total_gb"],
            usage["limit_gb"],
        )
    return usage


__all__ = ["DEFAULT_LIMIT_GB", "directory_size", "disk_usage", "warn_if_heavy"]
