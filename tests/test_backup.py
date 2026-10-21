"""Бэкапы базы и уборка старых снимков."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from companion.backup import backup_now, list_backups, prune
from companion.machine.screen import prune_screenshots


def test_a_backup_contains_the_latest_rows(tmp_path: Path):
    """Копия делается с журналом: свежие строки в ней есть."""
    db_path = tmp_path / "data" / "companion.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE IF NOT EXISTS facts (id INTEGER PRIMARY KEY, text TEXT)")
    conn.execute("INSERT INTO facts (text) VALUES ('первая')")
    conn.commit()
    conn.execute("INSERT INTO facts (text) VALUES ('вторая')")
    conn.commit()
    # Журнал не слит с файлом: копия без журнала потеряла бы эту строку.
    conn.close()

    target = backup_now(tmp_path, keep=3)
    assert target.exists()
    copy = sqlite3.connect(target)
    rows = [row[0] for row in copy.execute("SELECT text FROM facts")]
    copy.close()
    assert rows == ["первая", "вторая"]


def test_only_the_last_copies_are_kept(tmp_path: Path):
    """Старые копии — в мусор: папка не должна расти вечно."""
    db_path = tmp_path / "data" / "companion.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    sqlite3.connect(db_path).close()
    for _ in range(5):
        backup_now(tmp_path, keep=2)
    items = list_backups(tmp_path)
    assert len(items) <= 3
    assert prune(tmp_path, keep=1) >= 1


def test_old_screenshots_are_removed(tmp_path: Path):
    """Снимки копятся: старые уходят, свежие остаются."""
    folder = tmp_path / "shots"
    folder.mkdir(parents=True, exist_ok=True)
    for index in range(6):
        path = folder / f"shot-{index}.png"
        path.write_bytes(b"x")
        # Разные времена, чтобы порядок был определён.
        import os

        os.utime(path, (1_700_000_000 + index, 1_700_000_000 + index))
    removed = prune_screenshots(folder, keep=2)
    assert removed == 4
    left = sorted(p.name for p in folder.glob("*.png"))
    assert left == ["shot-4.png", "shot-5.png"]
