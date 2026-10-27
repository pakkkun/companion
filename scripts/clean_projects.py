"""Чистка накопленной ерунды в журналах проектов и в базе знаний.

Ситуация, из-за которой скрипт написан: журналы проектов наполнились
самоотчётами («взяла текст, разобрала, записала»), которых не было, — она
ничего не читала, а журнал считался полным. Проекты «Выбор в играх» и
«Чтение людей» с этого момента закрываются: журнал, следующий шаг и отметка
о прогрессе обнуляются, а из базы знаний уходят записи об этих проектах и
пустые самоотчёты.

Скрипт ничего не удаляет молча: сначала делается копия базы в `data/backups`,
потом правки, потом отчёт — что и сколько убрано.

Запуск:
    python scripts/clean_projects.py --dry-run    # только посмотреть
    python scripts/clean_projects.py              # с бэкапом и правками
"""

from __future__ import annotations

import argparse
import re
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from companion.autonomy import projects  # noqa: E402

# Проекты, которые закрываются «с нуля».
DEFAULT_TITLES = ("Выбор в играх", "Чтение людей")

# Слово с большой буквы не в начале строки — признак названного материала
# («Darkest Dungeon II», «Elden Ring»). Без него запись выглядит отчётом о
# действии, а не заметкой о разборе.
_NAMED_RE = re.compile(r"[А-ЯЁ][а-яё]{2,}|[A-Z][A-Za-z]{2,}")

# Отметка времени в начале строки журнала: «[21.10 11:52] ».
_STAMP_RE = re.compile(r"^\[[^\]]*\]\s*")

# Глаголы прошедшего времени, которыми она отчитывалась о несуществующей
# работе: «взяла», «сравнила», «разобрала». Следующий шаг с таким словом —
# тоже самоотчёт, а не план.
_SELF_REPORT_VERBS = (
    "взяла",
    "сравнила",
    "разобрала",
    "записала",
    "собрала",
    "связала",
    "прочитала",
    "изучила",
    "посмотрела",
    "нашла",
    "сохранила",
    "переписала",
)


def _named_material(text: str) -> bool:
    """Назван ли в строке конкретный материал."""
    raw = str(text or "")
    for match in _NAMED_RE.finditer(raw):
        # Первое слово строки — это её начало, а не название материала.
        if match.start() > 0:
            return True
    return False


def _journal_line(line: str) -> str:
    """Строка журнала без отметки времени и ведущего дефиса."""
    return _STAMP_RE.sub("", str(line or "").strip().lstrip("- ")).strip()


def backup_database(db_path: Path) -> Path:
    """Копия базы целиком: sqlite backup API, чтобы файл был согласованным."""
    backup_dir = REPO_ROOT / "data" / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    target = backup_dir / f"companion-{stamp}.db"
    source = sqlite3.connect(str(db_path))
    try:
        dest = sqlite3.connect(str(target))
        try:
            source.backup(dest)
        finally:
            dest.close()
    finally:
        source.close()
    return target


def clean_projects(
    conn: sqlite3.Connection, titles: tuple[str, ...]
) -> dict[str, int]:
    """Журналы проектов: вычистить самоотчёты и упоминания закрытых проектов."""
    report = {"projects_reset": 0, "journal_lines_removed": 0}
    # Колонка источников появилась позже: если её ещё нет, сбрасывать нечего.
    columns = {
        str(row[1]) for row in conn.execute("PRAGMA table_info(projects)").fetchall()
    }
    has_sources = "sources" in columns
    for row in conn.execute(
        "SELECT id, title, notes, next_step FROM projects"
    ).fetchall():
        title = str(row["title"] or "")
        notes = str(row["notes"] or "")
        lines = [line for line in notes.splitlines() if line.strip()]
        if title in titles:
            # Закрытый проект: журнал с нуля.
            fields = ["notes = NULL", "next_step = NULL", "next_step_ts = NULL"]
            fields.append("last_progress_ts = NULL")
            if has_sources:
                fields.append("sources = NULL")
            conn.execute(
                f"UPDATE projects SET {', '.join(fields)} WHERE id = ?",
                (int(row["id"]),),
            )
            report["projects_reset"] += 1
            report["journal_lines_removed"] += len(lines)
            continue
        kept: list[str] = []
        for line in lines:
            text = _journal_line(line)
            if any(name in line for name in titles):
                report["journal_lines_removed"] += 1
                continue
            if projects.looks_like_plan(text):
                # Намерение — это план, а не заметка о сделанном.
                report["journal_lines_removed"] += 1
                continue
            if not _named_material(text):
                # Отчёт о действии без названного материала: «взяла и записала».
                report["journal_lines_removed"] += 1
                continue
            kept.append(line)
        if len(kept) != len(lines):
            conn.execute(
                "UPDATE projects SET notes = ? WHERE id = ?",
                ("\n".join(kept), int(row["id"])),
            )
        # Следующий шаг с глаголом прошедшего времени — это отчёт о работе,
        # которой не было. Планом он быть не может. Шаг без названного
        # материала («возьму следующий текст») — это тот же круг: читать
        # нечего, а план обещает разбор.
        step = str(row["next_step"] or "").strip()
        if step and (
            any(verb in step.lower() for verb in _SELF_REPORT_VERBS)
            or not _named_material(step)
        ):
            conn.execute(
                "UPDATE projects SET next_step = NULL, next_step_ts = NULL WHERE id = ?",
                (int(row["id"]),),
            )
            report["journal_lines_removed"] += 1
    return report


def clean_knowledge(conn: sqlite3.Connection, titles: tuple[str, ...]) -> int:
    """База знаний: убрать пустые самоотчёты и упоминания закрытых проектов."""
    removed = 0
    for row in conn.execute("SELECT id, title, text, source FROM knowledge").fetchall():
        blob = f"{row['title'] or ''}\n{row['text'] or ''}"
        source = str(row["source"] or "").strip()
        empty_self_report = source == "свой проект"
        mentions = any(name in blob for name in titles)
        if not (empty_self_report or mentions):
            continue
        conn.execute("DELETE FROM knowledge WHERE id = ?", (int(row["id"]),))
        removed += 1
    return removed


def clean_activities(conn: sqlite3.Connection) -> int:
    """Журнал занятий: убрать отметки о проектах, которых не было."""
    cur = conn.execute("DELETE FROM activities WHERE target = 'projects.progress'")
    return int(cur.rowcount or 0)


def clean_marks(conn: sqlite3.Connection) -> int:
    """Отметки о прочитанном и о недавней работе: они больше не про эту историю."""
    cur = conn.execute(
        "DELETE FROM kv WHERE key LIKE 'project:evidence:%' "
        "OR key LIKE 'project:worked:%'"
    )
    return int(cur.rowcount or 0)


def main() -> int:
    parser = argparse.ArgumentParser(description="Чистка проектов и базы знаний")
    parser.add_argument("--db", default="", help="путь к базе (по умолчанию data/companion.db)")
    parser.add_argument(
        "--titles",
        default=";".join(DEFAULT_TITLES),
        help="проекты, которые закрываются с нуля (через «;»)",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="только показать, что будет убрано"
    )
    args = parser.parse_args()

    db_path = Path(args.db) if args.db else REPO_ROOT / "data" / "companion.db"
    titles = tuple(part.strip() for part in args.titles.split(";") if part.strip())
    if not db_path.exists():
        print(f"Базы нет: {db_path}")
        return 1

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        if args.dry_run:
            projects_state = {
                int(row["id"]): str(row["notes"] or "")
                for row in conn.execute("SELECT id, notes FROM projects")
            }
            lines_total = sum(
                len([line for line in notes.splitlines() if line.strip()])
                for notes in projects_state.values()
            )
            knowledge_total = int(
                conn.execute("SELECT count(*) FROM knowledge").fetchone()[0]
            )
            activities_total = int(
                conn.execute(
                    "SELECT count(*) FROM activities WHERE target = 'projects.progress'"
                ).fetchone()[0]
            )
            print(f"Строк в журналах проектов: {lines_total}")
            print(f"Записей в базе знаний: {knowledge_total}")
            print(f"Отметок о работе по проектам: {activities_total}")
            print("Это только прогноз: база не тронута.")
            return 0

        backup = backup_database(db_path)
        print(f"Копия базы: {backup}")

        project_report = clean_projects(conn, titles)
        knowledge_removed = clean_knowledge(conn, titles)
        activities_removed = clean_activities(conn)
        marks_removed = clean_marks(conn)
        conn.commit()

        print(
            "Проектов закрыто с нуля: "
            f"{project_report['projects_reset']} "
            f"({', '.join(titles)})"
        )
        print(f"Строк журнала убрано: {project_report['journal_lines_removed']}")
        print(f"Записей базы знаний убрано: {knowledge_removed}")
        print(f"Отметок о работе по проектам убрано: {activities_removed}")
        print(f"Служебных отметок убрано: {marks_removed}")
        return 0
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
