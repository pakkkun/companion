"""Чистка выдуманной работы: журналы проектов, база знаний и дневник.

Скрипт общий: он не знает ни про какие конкретные проекты и работает с любой
базой. Правила, которые он применяет:

* Журнал проекта — это сделанное, а не намерение. Строка без названного
  материала («взяла текст, разобрала, записала») и строка-намерение («начну
  читать») из журнала уходят: иначе она потом считает свою работу сделанной.
* Следующий шаг, который описывает уже сделанное («записала разбор»), или
  обещает чтение без названного материала («возьму следующий текст»), планом
  не является. Такой шаг снимается.
* Запись в базе знаний с источником «свой проект» и без названного материала —
  самоотчёт, а не знание: она уходит.
* Проекты из `--close` закрываются с нуля: журнал, следующий шаг и отметка о
  прогрессе обнуляются, а из базы знаний и дневника уходят записи об этих
  проектах. Отметки о прочитанном (`project:evidence`) и о недавней работе
  (`project:worked`) для них тоже снимаются.

Дневник чистится только по закрываемым проектам: мысли о проекте вообще —
её собственная биография, а не отчёт о несуществующей работе.

Скрипт ничего не удаляет молча: сначала делается копия базы в `data/backups`,
потом правки, потом отчёт — что и сколько убрано.

Запуск:
    python scripts/clean_projects.py --dry-run                # только посмотреть
    python scripts/clean_projects.py                          # общая чистка
    python scripts/clean_projects.py --close "Проект;Другой"   # и закрыть проекты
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

# Окончания русских слов, из-за которых одно и то же название пишется по-разному:
# «Выбор в играх», «Выборе в играх», «выбора в игре». Основа слова отбрасывается
# одинаково для всех падежей — иначе упоминание проекта в родительном падеже
# проскочило бы мимо чистки.
_WORD_ENDINGS = (
    "иями",
    "ями",
    "ами",
    "его",
    "ому",
    "ыми",
    "ими",
    "ях",
    "ах",
    "ой",
    "ей",
    "ый",
    "ий",
    "ая",
    "яя",
    "ое",
    "ее",
    "ам",
    "ям",
    "ом",
    "ем",
    "ы",
    "и",
    "а",
    "о",
    "е",
    "у",
    "ю",
    "ь",
)
# Короче трёх букв основа не разбирается: «игра» и «игр» должны сойтись.
_MIN_STEM = 3


def _named_material(text: str) -> bool:
    """Назван ли в строке конкретный материал."""
    raw = str(text or "")
    # Первое слово строки — это её начало, а не название материала.
    return any(match.start() > 0 for match in _NAMED_RE.finditer(raw))


def _journal_line(line: str) -> str:
    """Строка журнала без отметки времени и ведущего дефиса."""
    return _STAMP_RE.sub("", str(line or "").strip().lstrip("- ")).strip()


def _stem(word: str) -> str:
    """Основа слова без падежного окончания."""
    text = str(word or "").strip().lower().replace("ё", "е")
    changed = True
    while changed and len(text) > _MIN_STEM:
        changed = False
        for ending in _WORD_ENDINGS:
            if text.endswith(ending) and len(text) - len(ending) >= _MIN_STEM:
                text = text[: -len(ending)]
                changed = True
                break
    return text


def project_mention_patterns(title: str) -> list[re.Pattern[str]]:
    """Как в тексте может встретиться название проекта.

    Два вида упоминаний: само название («Выбор в играх») и «проект про
    выбор» — когда проект называют не названием, а темой.
    """
    words = [word for word in re.split(r"\W+", str(title or "").lower()) if word]
    stems = [_stem(word) for word in words]
    if not stems:
        return []
    title_re = r"\s+".join(rf"{re.escape(stem)}\w*" for stem in stems)
    # «проект про выбор» и «проект о чтении»: тема вместо названия.
    topic_re = rf"проект\w*\s+(?:про|о)\s+{re.escape(stems[0])}\w*"
    return [re.compile(pattern, re.IGNORECASE) for pattern in (title_re, topic_re)]


def mentions_project(text: str, titles: tuple[str, ...]) -> bool:
    """Назван ли в тексте один из закрываемых проектов."""
    blob = str(text or "")
    if not blob:
        return False
    return any(
        pattern.search(blob) for title in titles for pattern in project_mention_patterns(title)
    )


def _closed_project_ids(conn: sqlite3.Connection, titles: tuple[str, ...]) -> list[int]:
    """Идентификаторы проектов, которые закрывают с нуля."""
    if not titles:
        return []
    return [
        int(row["id"])
        for row in conn.execute("SELECT id, title FROM projects")
        if str(row["title"] or "") in titles
    ]


def clean_project_journals(
    conn: sqlite3.Connection, closed_titles: tuple[str, ...]
) -> dict[str, int]:
    """Журналы проектов: вычистить самоотчёты и упоминания закрываемых проектов.

    Закрываемый проект обнуляется целиком: журнал, следующий шаг и отметка о
    прогрессе. Остальные проекты теряют только самоотчёты и обещания.
    """
    report = {"projects_reset": 0, "journal_lines_removed": 0, "next_steps_removed": 0}
    # Колонка источников появилась позже: если её ещё нет, сбрасывать нечего.
    columns = {str(row[1]) for row in conn.execute("PRAGMA table_info(projects)").fetchall()}
    has_sources = "sources" in columns
    for row in conn.execute("SELECT id, title, notes, next_step FROM projects").fetchall():
        title = str(row["title"] or "")
        notes = str(row["notes"] or "")
        lines = [line for line in notes.splitlines() if line.strip()]
        if title in closed_titles:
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
            if any(name in line for name in closed_titles):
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
                ("\n".join(kept) if kept else None, int(row["id"])),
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
            report["next_steps_removed"] += 1
    return report


def clean_knowledge(conn: sqlite3.Connection, closed_titles: tuple[str, ...]) -> int:
    """База знаний: убрать самоотчёты и упоминания закрываемых проектов.

    Запись, рождённая её собственным проектом (источник «свой проект»), —
    не знание, а рассказ о работе: такие уходят все. Знания о мире (из
    игры, разговора, экрана) остаются, если не говорят о закрываемом проекте.
    """
    removed = 0
    for row in conn.execute("SELECT id, title, text, source FROM knowledge").fetchall():
        blob = f"{row['title'] or ''}\n{row['text'] or ''}"
        source = str(row["source"] or "").strip()
        own_project_report = source == "свой проект"
        mentions = bool(closed_titles) and mentions_project(blob, closed_titles)
        if not (own_project_report or mentions):
            continue
        conn.execute("DELETE FROM knowledge WHERE id = ?", (int(row["id"]),))
        removed += 1
    return removed


def clean_diary(conn: sqlite3.Connection, closed_titles: tuple[str, ...]) -> int:
    """Дневник: убрать рассуждения о закрываемых проектах.

    Удаляются записи, где проект назван прямо («Выбор в играх», «Выборе в
    играх») или назван темой («мой проект про выбор»). Мысли о выборе вообще
    остаются: это её собственная биография, а не отчёт о несуществующей работе.
    """
    if not closed_titles:
        return 0
    rows = conn.execute("SELECT id, topic, text FROM solo_thoughts").fetchall()
    removed = 0
    for row in rows:
        blob = f"{row['topic'] or ''}\n{row['text'] or ''}"
        if not mentions_project(blob, closed_titles):
            continue
        conn.execute("DELETE FROM solo_thoughts WHERE id = ?", (int(row["id"]),))
        removed += 1
    return removed


def clean_closed_marks(
    conn: sqlite3.Connection, project_ids: list[int], closed_titles: tuple[str, ...] = ()
) -> int:
    """Отметки закрываемых проектов: что читала и когда работала.

    Отметки о прочитанном и о недавней работе относятся к конкретному
    проекту, поэтому убираются только у тех, что закрывают с нуля. Записи
    журнала активности («по проекту «X»: …») — тоже: о закрытом проекте
    в биографии оставаться не должно. Проекты, которые не закрывают, не
    трогаются.
    """
    if not project_ids:
        return 0
    removed = 0
    for project_id in project_ids:
        for prefix in ("project:evidence:", "project:worked:"):
            cur = conn.execute(
                "DELETE FROM kv WHERE key = ?", (f"{prefix}{int(project_id)}",)
            )
            removed += int(cur.rowcount or 0)
    if closed_titles:
        rows = conn.execute(
            "SELECT id, result FROM activities WHERE target = 'projects.progress'"
        ).fetchall()
        for row in rows:
            blob = str(row["result"] or "")
            if not mentions_project(blob, closed_titles):
                continue
            conn.execute("DELETE FROM activities WHERE id = ?", (int(row["id"]),))
            removed += 1
    return removed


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


def _dry_run(conn: sqlite3.Connection, titles: tuple[str, ...]) -> None:
    """Показать, что будет убрано, ничего не меняя."""
    projects_state = {
        int(row["id"]): str(row["notes"] or "")
        for row in conn.execute("SELECT id, notes FROM projects")
    }
    lines_total = sum(
        len([line for line in notes.splitlines() if line.strip()])
        for notes in projects_state.values()
    )
    knowledge_total = int(conn.execute("SELECT count(*) FROM knowledge").fetchone()[0])
    diary_total = int(conn.execute("SELECT count(*) FROM solo_thoughts").fetchone()[0])
    diary_hits = sum(
        1
        for row in conn.execute("SELECT topic, text FROM solo_thoughts")
        if mentions_project(f"{row['topic'] or ''}\n{row['text'] or ''}", titles)
    )
    print(f"Строк в журналах проектов: {lines_total}")
    print(f"Записей в базе знаний: {knowledge_total}")
    print(f"Записей в дневнике: {diary_total} (из них уйдут: {diary_hits})")
    if titles:
        print(f"Проекты, закрываемые с нуля: {', '.join(titles)}")
    print("Это только прогноз: база не тронута.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Чистка проектов и базы знаний")
    parser.add_argument("--db", default="", help="путь к базе (по умолчанию data/companion.db)")
    parser.add_argument(
        "--close",
        default="",
        help="проекты, которые закрываются с нуля (через «;»)",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="только показать, что будет убрано"
    )
    args = parser.parse_args()

    db_path = Path(args.db) if args.db else REPO_ROOT / "data" / "companion.db"
    titles = tuple(part.strip() for part in args.close.split(";") if part.strip())
    if not db_path.exists():
        print(f"Базы нет: {db_path}")
        return 1

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        if args.dry_run:
            _dry_run(conn, titles)
            return 0

        backup = backup_database(db_path)
        print(f"Копия базы: {backup}")

        project_report = clean_project_journals(conn, titles)
        knowledge_removed = clean_knowledge(conn, titles)
        diary_removed = clean_diary(conn, titles)
        marks_removed = clean_closed_marks(
            conn, _closed_project_ids(conn, titles), titles
        )
        conn.commit()

        print(f"Проектов закрыто с нуля: {project_report['projects_reset']}")
        print(f"Строк журнала убрано: {project_report['journal_lines_removed']}")
        print(f"Планов убрано: {project_report['next_steps_removed']}")
        print(f"Записей базы знаний убрано: {knowledge_removed}")
        print(f"Записей дневника убрано: {diary_removed}")
        print(f"Служебных отметок убрано: {marks_removed}")
        return 0
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
