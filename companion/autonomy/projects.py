"""Её собственные проекты.

Проект — это то, что она делает сама, между разговорами: разобраться в чём-то,
вести свои заметки, нарисовать картинку. Темы выбирает она сама: завести
проект можно инструментом `projects.start`. Прогресс записывается честно,
потому что истории о себе она рассказывает из этого журнала.
"""

from __future__ import annotations

import re
import sqlite3
import time
from datetime import datetime
from typing import Any

from ..db.db import get_kv, set_kv

# Сколько проектов может быть одновременно и сколько она может завести за
# день. Ограничение техническое: «по сотне каждый день» — это уже не замысел,
# а мусор в базе.
MAX_ACTIVE = 10
MAX_PER_DAY = 10

# Ключ в kv: когда она последний раз подступалась к проекту. Нужен для
# кулдауна — иначе она возвращается к тому же проекту каждый тик.
WORK_KEY = "project:worked:{}"

# Журнал проекта пишется строкой «- [21.10 11:52] текст». В промпт он идёт
# без ведущего дефиса: это её записи, а не список.
_JOURNAL_PREFIX = "- "
# Метка времени в начале записи: «[21.10 11:52] ».
_STAMP_RE = re.compile(r"^\[[^\]]*\]\s*")

# Первое слово-повод: «надо начать», «нужно разобрать». Это всегда план.
_PLAN_LEADS = frozenset({"надо", "нужно", "пора"})

# Глаголы-намерения. Это список её собственных формулировок из журнала, а не
# «все глаголы»: русская морфология слишком богата для шаблона, а вот её
# обороты повторяются. Прошедшее время («записала», «начала», «вернулась»)
# сюда не попадает — это отчёт о сделанном.
_PLAN_VERBS = frozenset(
    {
        "начну",
        "начинаю",
        "начать",
        "начинать",
        "продолжу",
        "продолжаю",
        "продолжать",
        "покопаюсь",
        "покопаться",
        "копаюсь",
        "копаться",
        "копаю",
        "копну",
        "копнусь",
        "займусь",
        "заняться",
        "возьмусь",
        "взяться",
        "вернусь",
        "вернуться",
        "возвращаюсь",
        "загляну",
        "заглядываю",
        "разберу",
        "разбираю",
        "разбирать",
        "разобрать",
        "запишу",
        "записываю",
        "записать",
        "записывать",
        "пишу",
        "писать",
        "напишу",
        "написать",
        "оформлю",
        "оформляю",
        "оформить",
        "выделю",
        "выделяю",
        "выделить",
        "соберу",
        "собираю",
        "собирать",
        "собрать",
        "накидаю",
        "накидать",
        "набрасываю",
        "набросаю",
        "ищу",
        "поищу",
        "искать",
        "готовлю",
        "готовить",
        "заношу",
        "заносить",
        "вношу",
        "вносить",
        "делаю",
        "сделаю",
        "сделать",
        "приведу",
        "привести",
        "посмотрю",
        "смотрю",
        "смотреть",
        "посмотреть",
        "открою",
        "открываю",
        "открыть",
        "раскрываю",
        "зафиксирую",
        "фиксирую",
        "зафиксировать",
        "добавлю",
        "добавляю",
        "добавить",
        "проверю",
        "проверяю",
        "проверить",
        "сведу",
        "свожу",
        "свести",
        "свяжу",
        "связываю",
        "связать",
        "составлю",
        "составляю",
        "составить",
        "допишу",
        "дописываю",
        "дописать",
        "пересмотрю",
        "пересматриваю",
        "пересмотреть",
        "обновлю",
        "обновляю",
        "обновить",
        "продумаю",
        "продумать",
        "пойму",
        "понять",
        "выпишу",
        "выписываю",
        "выписать",
        "разложу",
        "раскладываю",
        "разложить",
        "отмечу",
        "отмечаю",
        "отметить",
        "прочитаю",
        "читаю",
        "прочитать",
        "читать",
        "изучу",
        "изучаю",
        "изучить",
        "сравню",
        "сравниваю",
        "сравнить",
        "дочитаю",
        "подберу",
        "подобрать",
        "пройду",
        "выясню",
        "сформулирую",
        "формулирую",
        "систематизирую",
        "систематизировать",
        "уточню",
        "уточняю",
        "дополню",
        "дополняю",
        "перечитываю",
        "просматриваю",
        "заведу",
        "завести",
        "веду",
        "вести",
        "сажусь",
        "поработаю",
        "понаблюдать",
        "собираюсь",
        "планирую",
        "хочу",
        "попробую",
    }
)


def list_projects(conn: sqlite3.Connection, only_active: bool = False) -> list[dict[str, Any]]:
    sql = "SELECT * FROM projects"
    if only_active:
        sql += " WHERE status = 'active'"
    sql += " ORDER BY last_progress_ts IS NULL DESC, last_progress_ts DESC, id DESC"
    return [dict(row) for row in conn.execute(sql).fetchall()]


def create_project(
    conn: sqlite3.Connection, title: str, goal: str = ""
) -> dict[str, Any]:
    """Звести проект: она сама решает, чем будет заниматься.

    Темы придумывает она: заготовок нет, потому что чужие темы ей не её.
    """
    name = str(title or "").strip()[:120]
    if not name:
        return {"ok": False, "reason": "не названо, чем заниматься"}
    active = int(
        conn.execute(
            "SELECT COUNT(*) AS c FROM projects WHERE status = 'active'"
        ).fetchone()["c"]
    )
    if active >= MAX_ACTIVE:
        return {
            "ok": False,
            "reason": f"проектов уже {active}, новый не заводя: закончи старые",
        }
    today = int(
        conn.execute(
            "SELECT COUNT(*) AS c FROM projects "
            "WHERE created_at >= datetime('now', 'start of day')"
        ).fetchone()["c"]
    )
    if today >= MAX_PER_DAY:
        return {
            "ok": False,
            "reason": f"сегодня уже {today} новых проектов — это слишком много",
        }
    existing = conn.execute(
        "SELECT id, title FROM projects WHERE lower(title) = lower(?)", (name,)
    ).fetchone()
    if existing is not None:
        return {
            "ok": False,
            "reason": f"такой уже есть: «{existing['title']}»",
            "project_id": int(existing["id"]),
        }
    conn.execute(
        "INSERT INTO projects(title, goal, status, created_at) VALUES (?, ?, 'active', datetime('now'))",
        (name, str(goal or "").strip()[:400]),
    )
    row = conn.execute("SELECT * FROM projects WHERE id = last_insert_rowid()").fetchone()
    return {"ok": True, "project": dict(row)}


def close_project(conn: sqlite3.Connection, project_id: int) -> dict[str, Any]:
    """Закрыть проект: он не удаляется, а просто больше не тянет её.

    Закрытое можно открыть снова — поэтому в базе видно, что было и чем
    она закончила.
    """
    row = conn.execute("SELECT id, title, status FROM projects WHERE id = ?", (int(project_id),)).fetchone()
    if row is None:
        return {"ok": False, "reason": "нет такого проекта"}
    conn.execute(
        "UPDATE projects SET status = 'done', last_progress_ts = datetime('now') WHERE id = ?",
        (int(project_id),),
    )
    return {
        "ok": True,
        "project_id": int(row["id"]),
        "title": str(row["title"] or ""),
        "status": "done",
    }


def seed_projects(conn: sqlite3.Connection, seeds: list[dict[str, Any]] | None) -> int:
    """Посеять проекты из конфига — только если у неё их ещё нет.

    Заготовки в коде убрали: темы должны быть её. Но если человек описал
    проект в конфиге — это его слово, и оно выполняется.
    """
    if not seeds:
        return 0
    row = conn.execute("SELECT COUNT(*) AS c FROM projects").fetchone()
    if row and int(row["c"]) > 0:
        return 0
    created = 0
    for item in seeds:
        result = create_project(conn, str(item.get("title") or ""), str(item.get("goal") or ""))
        if result.get("ok"):
            created += 1
    return created


def add_progress(
    conn: sqlite3.Connection,
    project_id: int,
    note: str,
    *,
    next_step: str | None = None,
    require_done: bool = True,
) -> dict[str, Any] | None:
    """Отметить продвижение. Это и есть «биография» проекта.

    Запись принимается, только если в ней есть сделанное: «разобрала»,
    «записала», «готово». Намерение («начну», «записать», «надо») — это
    план, а не прогресс: она сама принимала его за дело, и журнал заполнялся
    обещаниями. Такой текст уходит в `next_step`, а `last_progress_ts` стоит
    на месте — долг остаётся долгом.
    """
    row = conn.execute("SELECT * FROM projects WHERE id = ?", (int(project_id),)).fetchone()
    if row is None:
        return None
    text = str(note or "").strip()[:400]
    if require_done and text and looks_like_plan(text):
        planned = set_next_step(conn, project_id, next_step or text)
        if planned is None:
            return None
        # Пометка живёт только в ответе: в базе у проекта нет такого поля, и
        # журнал не должен притворяться, что шаг сделан.
        return {**planned, "plan_only": True}
    merged = (row["notes"] or "").strip()
    stamp = datetime.now().strftime("%d.%m %H:%M")
    if text:
        merged = f"{merged}\n- [{stamp}] {text}".strip()
    fields = ["notes = ?", "last_progress_ts = datetime('now')"]
    params: list[Any] = [merged]
    if next_step is not None:
        fields += ["next_step = ?", "next_step_ts = datetime('now')"]
        params.append(str(next_step or "").strip()[:300])
    params.append(int(project_id))
    conn.execute(f"UPDATE projects SET {', '.join(fields)} WHERE id = ?", params)
    return dict(conn.execute("SELECT * FROM projects WHERE id = ?", (int(project_id),)).fetchone())


def set_next_step(
    conn: sqlite3.Connection, project_id: int, next_step: str
) -> dict[str, Any] | None:
    """Поставить себе следующий шаг, не выдавая его за уже сделанное."""
    row = conn.execute("SELECT id FROM projects WHERE id = ?", (int(project_id),)).fetchone()
    if row is None:
        return None
    conn.execute(
        "UPDATE projects SET next_step = ?, next_step_ts = datetime('now') WHERE id = ?",
        (str(next_step or "").strip()[:300], int(project_id)),
    )
    return dict(conn.execute("SELECT * FROM projects WHERE id = ?", (int(project_id),)).fetchone())


def looks_like_plan(note: str) -> bool:
    """Это намерение, а не рассказ о сделанном?

    Ищем глагол-намерение («начну», «покопаюсь», «записать», «продолжаю») или
    повод вроде «надо». Такая запись — план, а не дело. Прошедшее время
    («записала», «разобрала», «вернулась») планом не считается.
    """
    words = re.findall(r"[а-яё]+", str(note or "").lower())
    if not words:
        return False
    if words[0] in _PLAN_LEADS:
        return True
    return any(word in _PLAN_VERBS for word in words)


def journal_tail(
    project: dict[str, Any], limit: int = 3, *, deeds_only: bool = True
) -> list[str]:
    """Последние записи журнала проекта — без служебного дефиса.

    Без этого журнал был write-only: она писала в него неделю, а в промпт
    попадали только название и цель, и каждый раз начинала с чистого листа.
    `deeds_only` отбрасывает намерения и служебные «вернулась к…»: читать
    надо то, что действительно сделано, иначе она принимает свои старые
    планы за проделанную работу.
    """
    raw = str((project or {}).get("notes") or "")
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    cleaned = [
        line[len(_JOURNAL_PREFIX) :].strip() if line.startswith(_JOURNAL_PREFIX) else line
        for line in lines
    ]
    if deeds_only:
        cleaned = [
            item
            for item in cleaned
            if not looks_like_plan(item)
            and not _STAMP_RE.sub("", item).lower().startswith(
                ("вернулась к «", "поработала над «")
            )
        ]
    return cleaned[-max(0, int(limit)) :]


def mark_worked(
    conn: sqlite3.Connection, project_id: int, *, when: float | None = None
) -> None:
    """Запомнить, что она подступилась к проекту: дальше работает кулдаун."""
    set_kv(conn, WORK_KEY.format(int(project_id)), str(time.time() if when is None else when))


def minutes_since_work(conn: sqlite3.Connection, project_id: int) -> float | None:
    """Сколько минут назад она бралась за проект. None — ещё не бралась."""
    value = get_kv(conn, WORK_KEY.format(int(project_id)))
    try:
        stamp = float(value) if value else None
    except (TypeError, ValueError):
        return None
    if stamp is None:
        return None
    return max(0.0, (time.time() - stamp) / 60.0)


def choose_project(
    conn: sqlite3.Connection, *, cooldown_minutes: float = 0.0
) -> dict[str, Any] | None:
    """Проект, над которым есть смысл поработать: самый давно брошенный.

    Проекты, к которым она подступалась только что, пропускаются: иначе один
    и тот же проект тянет её каждые три минуты, и это не работа, а круг.
    None — значит, все проекты на кулдауне.
    """
    projects = list_projects(conn, only_active=True)
    if not projects:
        return None
    if cooldown_minutes > 0:
        ready = []
        for item in projects:
            age = minutes_since_work(conn, int(item["id"]))
            if age is None or age >= cooldown_minutes:
                ready.append(item)
        if not ready:
            return None
        projects = ready
    projects.sort(key=lambda p: (p["last_progress_ts"] or "", p["created_at"] or ""))
    return projects[0]


def rotate(conn: sqlite3.Connection) -> dict[str, Any] | None:
    """Выбрать проект, над которым есть смысл поработать: самый давно без прогресса."""
    return choose_project(conn)


def remember_in_knowledge(
    conn: sqlite3.Connection,
    project: dict[str, Any],
    note: str,
    *,
    min_chars: int | None = None,
) -> dict[str, Any] | None:
    """Положить сделанное по проекту в её базу знаний.

    Журнал проекта она читает только в промпте, а знания — в разговоре и в
    панели. Короткие служебные записи («вернулась к «…»») в базу не идут:
    там должны быть её выводы, а не отметки о присутствии.
    """
    from ..config import load_config
    from ..memory import knowledge

    if min_chars is None:
        min_chars = int(load_config().autonomy.project_knowledge_min_chars)
    text = str(note or "").strip()
    if len(text) < max(0, int(min_chars)):
        return None
    title = str(project.get("title") or "свой проект").strip()
    first = re.split(r"(?<=[.!?])\s+", text)[0].strip()
    category = knowledge.ensure_category(conn, f"Проекты / {title}"[:120])
    return knowledge.write_record(
        conn,
        title=first[:80] or title[:80],
        text=text[:600],
        category_id=int(category["id"]) if category else None,
        source="свой проект",
        confidence=0.7,
    )


__all__ = [
    "MAX_ACTIVE",
    "MAX_PER_DAY",
    "WORK_KEY",
    "add_progress",
    "choose_project",
    "close_project",
    "create_project",
    "journal_tail",
    "list_projects",
    "looks_like_plan",
    "mark_worked",
    "minutes_since_work",
    "remember_in_knowledge",
    "rotate",
    "seed_projects",
    "set_next_step",
]