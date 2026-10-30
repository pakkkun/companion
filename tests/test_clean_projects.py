"""Чистка выдуманной работы: журналы проектов, база знаний и дневник.

Скрипт общий и работает с любой базой: конкретных проектов в нём нет, есть
правила. Проверяем именно правила — что уходит, а что остаётся.
"""

from __future__ import annotations

import importlib.util
import sqlite3
import sys

import pytest

from companion.config import load_config
from companion.db.db import connect, init_db, set_kv

REPO_ROOT = load_config().root


@pytest.fixture(scope="module")
def script():
    """Скрипт из `scripts/` — он не пакет, поэтому грузим его по пути."""
    path = REPO_ROOT / "scripts" / "clean_projects.py"
    spec = importlib.util.spec_from_file_location("clean_projects", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def db(tmp_path):
    conn = connect(tmp_path / "clean.db")
    init_db(conn)
    yield conn
    conn.close()


def _add_project(conn: sqlite3.Connection, title: str, notes: str = "", step: str = "") -> int:
    cur = conn.execute(
        "INSERT INTO projects(created_at, title, notes, next_step) VALUES (?, ?, ?, ?)",
        ("2026-10-01 12:00:00", title, notes, step),
    )
    return int(cur.lastrowid)


def test_mentions_are_found_in_any_case(script):
    """Название проекта узнаётся и по падежу, и по теме."""
    assert script.mentions_project("вернулась к Выбор в играх", ("Выбор в играх",))
    assert script.mentions_project("мой проект про выбор", ("Выбор в играх",))
    assert not script.mentions_project("читала книгу", ("Выбор в играх",))


def test_self_reports_leave_the_journal(script, db):
    """Отчёт о несуществующей работе в журнале не остаётся."""
    notes = "\n".join(
        [
            "[21.10 11:52] взяла текст, разобрала, записала",
            "[21.10 12:10] начну читать следующую главу",
            "[21.10 12:30] разобрала Darkest Dungeon II",
        ]
    )
    project_id = _add_project(db, "Выбор в играх", notes=notes)
    report = script.clean_project_journals(db, ())
    assert report["journal_lines_removed"] == 2
    remaining = db.execute(
        "SELECT notes FROM projects WHERE id = ?", (project_id,)
    ).fetchone()["notes"]
    assert "Darkest Dungeon II" in remaining
    assert "взяла текст" not in remaining


def test_next_step_of_a_finished_work_is_dropped(script, db):
    """Шаг, который описывает сделанное, планом не является."""
    project_id = _add_project(db, "Чтение людей", step="записала разбор Darkest Dungeon II")
    report = script.clean_project_journals(db, ())
    assert report["next_steps_removed"] == 1
    step = db.execute("SELECT next_step FROM projects WHERE id = ?", (project_id,)).fetchone()
    assert step["next_step"] is None


def test_next_step_with_named_material_stays(script, db):
    """Настоящий план со сроком и материалом остаётся."""
    project_id = _add_project(db, "Чтение людей", step="разобрать Darkest Dungeon II")
    script.clean_project_journals(db, ())
    step = db.execute("SELECT next_step FROM projects WHERE id = ?", (project_id,)).fetchone()
    assert "Darkest Dungeon II" in str(step["next_step"])


def test_closed_project_is_reset_from_scratch(script, db):
    """Закрываемый проект обнуляется целиком."""
    project_id = _add_project(db, "Выбор в играх", notes="что-то", step="что-то")
    db.execute(
        "UPDATE projects SET last_progress_ts = datetime('now'), sources = '[]' WHERE id = ?",
        (project_id,),
    )
    report = script.clean_project_journals(db, ("Выбор в играх",))
    assert report["projects_reset"] == 1
    row = db.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
    assert row["notes"] is None
    assert row["next_step"] is None
    assert row["last_progress_ts"] is None


def test_self_reports_leave_knowledge(script, db):
    """Рассказ о своей работе в базе знаний уходит, а знание о мире остаётся."""
    db.execute(
        "INSERT INTO knowledge(title, text, source, ts) VALUES (?, ?, ?, datetime('now'))",
        ("Разбор", "прочитала и записала", "свой проект"),
    )
    db.execute(
        "INSERT INTO knowledge(title, text, source, ts) VALUES (?, ?, ?, datetime('now'))",
        ("Darkest Dungeon II", "в игре четыре героя", "игра"),
    )
    removed = script.clean_knowledge(db, ())
    assert removed == 1
    titles = [row["title"] for row in db.execute("SELECT title FROM knowledge")]
    assert titles == ["Darkest Dungeon II"]


def test_knowledge_about_closed_project_is_removed(script, db):
    """Знание о закрываемом проекте уходит вместе с проектом."""
    db.execute(
        "INSERT INTO knowledge(title, text, source, ts) VALUES (?, ?, ?, datetime('now'))",
        ("Выбор в играх", "разбор темы", "игра",),
    )
    assert script.clean_knowledge(db, ("Выбор в играх",)) == 1
    assert script.clean_knowledge(db, ()) == 0


def test_diary_is_cleaned_only_for_closed_projects(script, db):
    """Мысли о закрываемом проекте уходят, остальные остаются."""
    db.execute(
        "INSERT INTO solo_thoughts(ts, topic, text) VALUES (datetime('now'), ?, ?)",
        ("Выбор в играх", "вернулась к выбору в играх и подумала"),
    )
    db.execute(
        "INSERT INTO solo_thoughts(ts, topic, text) VALUES (datetime('now'), ?, ?)",
        ("Книги", "прочитала книгу и выдохнула"),
    )
    assert script.clean_diary(db, ()) == 0
    assert script.clean_diary(db, ("Выбор в играх",)) == 1
    topics = [row["topic"] for row in db.execute("SELECT topic FROM solo_thoughts")]
    assert topics == ["Книги"]


def test_marks_of_closed_project_are_removed(script, db):
    """Отметки о прочитанном и о работе закрытого проекта снимаются."""
    set_kv(db, "project:evidence:7", "материал")
    set_kv(db, "project:worked:7", "123")
    set_kv(db, "project:evidence:9", "материал")
    db.execute(
        "INSERT INTO activities(ts, kind, target, result) VALUES (datetime('now'), 'self', ?, ?)",
        ("projects.progress", "по проекту «Выбор в играх»: читала"),
    )
    db.execute(
        "INSERT INTO activities(ts, kind, target, result) VALUES (datetime('now'), 'self', ?, ?)",
        ("projects.progress", "по проекту «Книги»: читала"),
    )
    removed = script.clean_closed_marks(db, [7], ("Выбор в играх",))
    assert removed == 3
    keys = {row["key"] for row in db.execute("SELECT key FROM kv")}
    assert keys == {"project:evidence:9"}
    # Чужой проект не трогаем: его работа остаётся в биографии.
    results = [row["result"] for row in db.execute("SELECT result FROM activities")]
    assert results == ["по проекту «Книги»: читала"]


def test_backup_is_a_consistent_copy(script, tmp_path, monkeypatch):
    """Перед правками делается копия базы."""
    monkeypatch.setattr(script, "REPO_ROOT", tmp_path)
    db_path = tmp_path / "companion.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute("CREATE TABLE t (a TEXT)")
    conn.execute("INSERT INTO t VALUES ('строка')")
    conn.commit()
    conn.close()

    backup = script.backup_database(db_path)
    assert backup.exists()
    copy = sqlite3.connect(str(backup))
    try:
        rows = copy.execute("SELECT a FROM t").fetchall()
    finally:
        copy.close()
    assert rows == [("строка",)]


def test_dry_run_changes_nothing(script, tmp_path, monkeypatch):
    """Прогноз не трогает базу."""
    monkeypatch.setattr(script, "REPO_ROOT", tmp_path)
    db_path = tmp_path / "companion.db"
    conn = connect(db_path)
    init_db(conn)
    _add_project(conn, "Выбор в играх", notes="[21.10 11:52] взяла текст, разобрала")
    conn.commit()
    conn.close()

    monkeypatch.setattr(
        sys, "argv", ["clean_projects.py", "--db", str(db_path), "--dry-run"]
    )
    assert script.main() == 0

    conn = connect(db_path)
    try:
        notes = conn.execute("SELECT notes FROM projects").fetchone()["notes"]
    finally:
        conn.close()
    assert "взяла текст" in notes
    assert not (tmp_path / "data" / "backups").exists()


def test_main_cleans_and_backs_up(script, tmp_path, monkeypatch):
    """Обычный запуск чистит базу и оставляет копию."""
    monkeypatch.setattr(script, "REPO_ROOT", tmp_path)
    db_path = tmp_path / "companion.db"
    conn = connect(db_path)
    init_db(conn)
    _add_project(conn, "Выбор в играх", notes="[21.10 11:52] взяла текст, разобрала")
    conn.commit()
    conn.close()

    monkeypatch.setattr(sys, "argv", ["clean_projects.py", "--db", str(db_path)])
    assert script.main() == 0

    conn = connect(db_path)
    try:
        notes = conn.execute("SELECT notes FROM projects").fetchone()["notes"]
    finally:
        conn.close()
    assert notes is None
    backups = list((tmp_path / "data" / "backups").glob("companion-*.db"))
    assert backups
