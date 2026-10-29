"""Уборка по возрасту: журнал аудита, мусор и загрузки.

Клеймора растёт сама по себе: журнал вызовов инструментов, забытые файлы
в мусоре, скачанные файлы. Если никто их не убирает, папки и база полнятся
медленно, но необратимо, и человек узнаёт об этом только когда упрётся.

Проверяем то, что не видно глазами: старые записи и файлы уходят, свежие
остаются, срок «ноль или меньше» означает «не трогать совсем», а ссылки
не трогаются никогда — через них можно уйти из папки.
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from companion.config import load_config
from companion.core.clock import db_ts
from companion.db.db import connect, init_db
from companion.memory.cleanup import (
    prune_activities,
    prune_files,
    prune_machine_observations,
    prune_tool_audit,
)
from companion.memory.dream import Dreamer

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def cfg():
    return load_config(REPO_ROOT)


@pytest.fixture()
def db(tmp_path):
    conn = connect(tmp_path / "cleanup.db")
    init_db(conn)
    yield conn
    conn.close()


def _age(path: Path, days: float) -> Path:
    """Создать файл и сделать вид, что он старый: время изменения в прошлом."""
    if not path.exists():
        path.write_bytes(b"x")
    stamp = time.time() - days * 86400
    os.utime(path, (stamp, stamp))
    return path


def _db_path(conn) -> Path:
    """Путь к базе, к которой подключено соединение."""
    rows = conn.execute("PRAGMA database_list").fetchall()
    return Path(str(rows[0][2]))


def _audit_row(conn, *, days_old: float) -> None:
    """Запись в журнале аудита с меткой времени в прошлом."""
    when = db_ts(datetime.now(UTC) - timedelta(days=days_old))
    conn.execute(
        "INSERT INTO tool_audit(ts, tool, args, result_summary, approved, outcome) "
        "VALUES (?, 'fs.read', '{}', 'ок', 1, 'ok')",
        (when,),
    )


# --- журнал аудита ------------------------------------------------------------


def test_old_audit_rows_are_removed(db):
    """Запись старше срока уходит из журнала."""
    _audit_row(db, days_old=200)
    assert db.execute("SELECT COUNT(*) FROM tool_audit").fetchone()[0] == 1

    removed = prune_tool_audit(db, 180)

    assert removed == 1
    assert db.execute("SELECT COUNT(*) FROM tool_audit").fetchone()[0] == 0


def test_fresh_audit_rows_stay(db):
    """Свежая запись нужна для разбора: что она делала и с каким итогом."""
    _audit_row(db, days_old=3)

    assert prune_tool_audit(db, 180) == 0
    assert db.execute("SELECT COUNT(*) FROM tool_audit").fetchone()[0] == 1


def test_a_non_positive_term_keeps_the_audit_log(db):
    """Ноль или меньше — «не трогать»: забытая настройка не должна съесть журнал."""
    _audit_row(db, days_old=900)

    assert prune_tool_audit(db, 0) == 0
    assert prune_tool_audit(db, -5) == 0
    assert db.execute("SELECT COUNT(*) FROM tool_audit").fetchone()[0] == 1


def test_a_missing_audit_table_does_not_break_the_sleep(db):
    """Журнала может не быть (старая база): уборка не должна ронять сон."""
    db.execute("DROP TABLE tool_audit")

    assert prune_tool_audit(db, 180) == 0


# --- мусор и загрузки ---------------------------------------------------------


def test_old_files_are_removed_and_fresh_ones_stay(tmp_path):
    """Старое уходит, свежее остаётся."""
    folder = tmp_path / "trash"
    folder.mkdir()
    old = _age(folder / "old.png", 90)
    fresh = folder / "fresh.png"
    fresh.write_bytes(b"x")

    removed = prune_files(folder, 30)

    assert removed == 1
    assert not old.exists()
    assert fresh.exists()


def test_files_in_subfolders_are_removed_too(tmp_path):
    """Мусор лежит во вложенных папках — убирать надо и их."""
    folder = tmp_path / "trash"
    nested = folder / "attachments"
    nested.mkdir(parents=True)
    old = _age(nested / "old.png", 90)

    assert prune_files(folder, 30) == 1
    assert not old.exists()


def test_empty_folders_are_tidied_up(tmp_path):
    """Пустые папки в мусоре — мусор: их тоже убираем."""
    folder = tmp_path / "trash"
    nested = folder / "attachments"
    nested.mkdir(parents=True)
    _age(nested / "old.png", 90)

    prune_files(folder, 30)

    assert not nested.exists()
    assert folder.exists(), "сама папка мусора должна остаться"


def test_a_non_positive_term_keeps_the_files(tmp_path):
    """Ноль или меньше — «не трогать»: файлы на месте."""
    folder = tmp_path / "downloads"
    folder.mkdir()
    old = _age(folder / "movie.mp4", 400)

    assert prune_files(folder, 0) == 0
    assert prune_files(folder, -1) == 0
    assert old.exists()


def test_links_are_not_touched(tmp_path):
    """Ссылка может вести куда угодно: трогать её нельзя.

    На Windows создание ссылки часто требует прав, поэтому если не вышло —
    проверка просто пропускается, а не падает.
    """
    folder = tmp_path / "trash"
    folder.mkdir()
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"x")
    _age(outside, 900)
    try:
        link = folder / "link.png"
        os.symlink(outside, link)
    except (OSError, NotImplementedError):
        pytest.skip("ссылки на этой машине создавать нельзя")

    prune_files(folder, 30)

    assert link.exists() or link.is_symlink()
    assert outside.exists(), "цель ссылки не должна пострадать"


def test_a_file_that_looks_like_a_link_is_left_alone(tmp_path, monkeypatch):
    """Проверка ссылки не зависит от прав на машину: подменяем сам признак.

    Так ветка «это ссылка — не трогаем» покрыта всегда, а не только там,
    где Windows разрешает создавать симлинки.
    """
    folder = tmp_path / "trash"
    folder.mkdir()
    link = _age(folder / "link.png", 900)
    real = Path.is_symlink

    def _is_symlink(self) -> bool:
        return self == link or real(self)

    monkeypatch.setattr(Path, "is_symlink", _is_symlink)

    assert prune_files(folder, 30) == 0
    assert link.exists()


def test_a_missing_folder_is_not_an_error(tmp_path):
    """Папки может не быть — это не поломка."""
    assert prune_files(tmp_path / "нет-такой", 30) == 0


# --- активность и наблюдения --------------------------------------------------


def _activity_row(conn, *, days_old: float) -> None:
    """Запись активности с меткой времени в прошлом."""
    when = db_ts(datetime.now(UTC) - timedelta(days=days_old))
    conn.execute(
        "INSERT INTO activities(ts, kind, target, result, note) "
        "VALUES (?, 'game', 'steam', 'сыграла', '')",
        (when,),
    )


def _observation_row(conn, *, days_old: float, kind: str = "screen") -> None:
    """Наблюдение за машиной с меткой времени в прошлом."""
    when = db_ts(datetime.now(UTC) - timedelta(days=days_old))
    conn.execute(
        "INSERT INTO machine_observations(ts, kind, payload) VALUES (?, ?, '{}')",
        (when, kind),
    )


def test_old_activities_are_removed_and_fresh_ones_stay(db):
    """Активность — биография: свежая нужна, старая превращается в архив."""
    _activity_row(db, days_old=200)
    _activity_row(db, days_old=2)

    removed = prune_activities(db, 180)

    assert removed == 1
    assert db.execute("SELECT COUNT(*) FROM activities").fetchone()[0] == 1


def test_old_observations_are_removed_and_fresh_ones_stay(db):
    """Наблюдения читают недавние: старые уходят без вреда."""
    _observation_row(db, days_old=200)
    _observation_row(db, days_old=1)

    removed = prune_machine_observations(db, 180)

    assert removed == 1
    assert db.execute("SELECT COUNT(*) FROM machine_observations").fetchone()[0] == 1


def test_a_non_positive_term_keeps_the_tables(db):
    """Ноль или меньше — «не трогать»: забытая настройка не должна съесть историю."""
    _activity_row(db, days_old=900)
    _observation_row(db, days_old=900)

    assert prune_activities(db, 0) == 0
    assert prune_activities(db, -5) == 0
    assert prune_machine_observations(db, 0) == 0
    assert prune_machine_observations(db, -5) == 0
    assert db.execute("SELECT COUNT(*) FROM activities").fetchone()[0] == 1
    assert db.execute("SELECT COUNT(*) FROM machine_observations").fetchone()[0] == 1


def test_a_missing_table_does_not_break_the_sleep(db):
    """Таблицы может не быть (старая база): уборка не должна ронять сон."""
    db.execute("DROP TABLE activities")
    db.execute("DROP TABLE machine_observations")

    assert prune_activities(db, 180) == 0
    assert prune_machine_observations(db, 180) == 0


def test_the_sleep_prunes_the_tables_by_the_config_terms(cfg, db):
    """Сроки таблиц берутся из конфига, а не из кода."""
    _activity_row(db, days_old=200)
    _observation_row(db, days_old=200)
    memory = replace(
        cfg.memory,
        keep_activities_days=180,
        keep_machine_observations_days=180,
    )
    dreamer = Dreamer(replace(cfg, memory=memory), db, router=None)

    result = dreamer._prune_tables()

    assert result["activities"] == 1
    assert result["observations"] == 1
    assert db.execute("SELECT COUNT(*) FROM activities").fetchone()[0] == 0
    assert db.execute("SELECT COUNT(*) FROM machine_observations").fetchone()[0] == 0


def test_the_sleep_keeps_the_tables_with_a_zero_term(cfg, db):
    """Срок «ноль» — значит, не трогать: даже сон ничего не удаляет."""
    _activity_row(db, days_old=900)
    memory = replace(cfg.memory, keep_activities_days=0)
    dreamer = Dreamer(replace(cfg, memory=memory), db, router=None)

    result = dreamer._prune_tables()

    assert result["activities"] == 0
    assert db.execute("SELECT COUNT(*) FROM activities").fetchone()[0] == 1


# --- сон ----------------------------------------------------------------------


def test_the_sleep_prunes_the_audit_by_the_policy_term(cfg, db):
    """Срок журнала берётся из tools_policy.yaml, а не из кода."""
    _audit_row(db, days_old=200)
    policy = {**cfg.tool_policy, "audit": {"keep_days": 180}}
    dreamer = Dreamer(replace(cfg, tool_policy=policy), db, router=None)

    assert dreamer._prune_audit() == 1
    assert db.execute("SELECT COUNT(*) FROM tool_audit").fetchone()[0] == 0


def test_the_sleep_prunes_trash_and_downloads(cfg, db, tmp_path):
    """Мусор и загрузки убираются по срокам из конфига."""
    trash = tmp_path / "trash"
    downloads = tmp_path / "downloads"
    trash.mkdir()
    downloads.mkdir()
    old_trash = _age(trash / "old.png", 90)
    old_download = _age(downloads / "old.mp4", 90)
    fresh_download = downloads / "fresh.mp4"
    fresh_download.write_bytes(b"x")

    paths = replace(
        cfg.paths,
        trash_dir=trash,
        downloads_dir=downloads,
        trash_keep_days=30,
        downloads_keep_days=30,
        db_file=_db_path(db),
    )
    dreamer = Dreamer(replace(cfg, paths=paths), db, router=None)

    result = dreamer._prune_files()

    assert result["trash"] == 1
    assert result["downloads"] == 1
    assert not old_trash.exists()
    assert not old_download.exists()
    assert fresh_download.exists()


def test_the_sleep_does_not_prune_files_with_a_foreign_database(cfg, db, tmp_path):
    """Сон с чужой базой не трогает общие папки проекта.

    Так тесты однажды унесли настоящие файлы: сон решил, что всё лишнее.
    """
    trash = tmp_path / "trash"
    trash.mkdir()
    old = _age(trash / "old.png", 900)
    paths = replace(cfg.paths, trash_dir=trash, downloads_dir=tmp_path / "dl")
    dreamer = Dreamer(replace(cfg, paths=paths), db, router=None)

    assert dreamer._cleanup_allowed() is False
    dreamer._prune_files()  # вызов без проверки — как в run_once
    assert old.exists(), "сон с чужой базой не должен уносить файлы"


# --- команда вручную ------------------------------------------------------------


def test_the_manual_cleanup_removes_old_stuff(cfg, db, tmp_path, monkeypatch):
    """Команда `companion cleanup` убирает по срокам из конфига."""
    from companion import __main__ as cli

    trash = tmp_path / "trash"
    downloads = tmp_path / "downloads"
    trash.mkdir()
    downloads.mkdir()
    old_trash = _age(trash / "old.png", 90)
    old_download = _age(downloads / "old.mp4", 90)
    _audit_row(db, days_old=200)

    paths = replace(
        cfg.paths,
        trash_dir=trash,
        downloads_dir=downloads,
        db_file=_db_path(db),
        trash_keep_days=30,
        downloads_keep_days=30,
    )
    policy = {**cfg.tool_policy, "audit": {"keep_days": 180}}
    monkeypatch.setattr(
        cli, "load_config", lambda: replace(cfg, paths=paths, tool_policy=policy)
    )

    args = argparse.Namespace(dry_run=False)
    assert cli._cleanup(args) == 0

    assert not old_trash.exists()
    assert not old_download.exists()
    assert db.execute("SELECT COUNT(*) FROM tool_audit").fetchone()[0] == 0


def test_the_dry_run_keeps_everything(cfg, db, tmp_path, monkeypatch):
    """`--dry-run` только показывает, что уйдёт, и ничего не трогает."""
    from companion import __main__ as cli

    trash = tmp_path / "trash"
    trash.mkdir()
    old = _age(trash / "old.png", 90)
    _audit_row(db, days_old=200)
    _activity_row(db, days_old=200)
    _observation_row(db, days_old=200)

    paths = replace(cfg.paths, trash_dir=trash, downloads_dir=tmp_path / "dl", db_file=_db_path(db))
    policy = {**cfg.tool_policy, "audit": {"keep_days": 180}}
    monkeypatch.setattr(
        cli, "load_config", lambda: replace(cfg, paths=paths, tool_policy=policy)
    )

    args = argparse.Namespace(dry_run=True)
    assert cli._cleanup(args) == 0

    assert old.exists()
    assert db.execute("SELECT COUNT(*) FROM tool_audit").fetchone()[0] == 1
    assert db.execute("SELECT COUNT(*) FROM activities").fetchone()[0] == 1
    assert db.execute("SELECT COUNT(*) FROM machine_observations").fetchone()[0] == 1
