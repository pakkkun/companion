"""Её собственные проекты.

Проект — это то, что она делает сама, между разговорами: разобраться в чём-то,
вести свои заметки, нарисовать картинку. Темы выбирает она сама: завести
проект можно инструментом `projects.start`. Прогресс записывается честно,
потому что истории о себе она рассказывает из этого журнала.
"""

from __future__ import annotations

import json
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

# Ключ в kv: чем она последний раз читала материал по проекту. Пока
# прочитанного нет, запись о проекте не может считаться сделанной.
EVIDENCE_KEY = "project:evidence:{}"

# Ключ в kv: последнее прочитанное вообще, без привязки к проекту. Такая
# отметка подойдёт любому проекту, но сработает только один раз.
LAST_EVIDENCE_KEY = "project:evidence:last"

# Ключ в kv: поиски по проекту — какие запросы уже уходили и что по ним
# нашлось. Без этой памяти один и тот же запрос уходит в поисковик снова
# и снова, а проект так и стоит на одной и той же выдаче.
SEARCH_KEY = "project:searches:{}"

# Какие бывают источники материала: адрес страницы, поисковый запрос, файл
# в её песочнице или кусок текста, который ей дали.
SOURCE_KINDS = ("url", "query", "file", "text")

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
    require_evidence: bool = True,
    evidence_tools: tuple[str, ...] | None = None,
    evidence_window_minutes: float | None = None,
) -> dict[str, Any] | None:
    """Отметить продвижение. Это и есть «биография» проекта.

    Запись принимается, только если в ней есть сделанное: «разобрала»,
    «записала», «готово». Намерение («начну», «записать», «надо») — это
    план, а не прогресс: она сама принимала его за дело, и журнал заполнялся
    обещаниями. Такой текст уходит в `next_step`, а `last_progress_ts` стоит
    на месте — долг остаётся долгом.

    Второе условие — прочитано. Пока она ничего не читала и не смотрела,
    запись о разборе не считается сделанным: именно так журнал наполнился
    отчётами о чтении, которого не было. Без прочитанного текст уходит в
    следующий шаг, а проект продолжает стоять.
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
    other = names_other_project(conn, row, text)
    if other:
        # Заметка про другой проект: в журнал она попала бы не туда, и через
        # несколько записей её уже не отличить от настоящей работы.
        return {
            "ok": False,
            "wrong_project": True,
            "reason": f"это заметка про «{other}», а не про «{row['title']}»",
            "project": dict(row),
        }
    if require_evidence and text:
        fresh, evidence = has_evidence(
            conn,
            project_id,
            window_minutes=evidence_window_minutes,
            tools=evidence_tools,
        )
        if not fresh:
            # Мысль не теряется: она становится следующим шагом, а проект
            # остаётся стоящим — пока читать нечего, врать не о чем.
            planned = set_next_step(conn, project_id, next_step or text)
            return {
                **(planned or dict(row)),
                "ok": False,
                "no_evidence": True,
                "reason": "ничего не прочитано: сначала прочитай, потом записывай",
                "project": dict(row),
            }
        # Заметка должна говорить о прочитанном, а не о самом чтении.
        # «Прочитала текст и разобрала» — это отчёт о действии; без общего
        # слова с материалом это снова самоотчёт.
        need = 1
        min_len = 6
        try:
            from ..config import load_config

            cfg = load_config()
            need = int(cfg.autonomy.project_note_ground_words)
            min_len = int(cfg.autonomy.project_note_ground_min_len)
        except Exception:  # noqa: BLE001 - без конфига берём значения по умолчанию
            pass
        material = str(evidence.get("text") or "")
        # Проверяем привязку только когда текст известен: если прочитанное
        # не сохранилось текстом, судить не по чему, и доказательством
        # остаётся сам факт чтения.
        if material and not grounded(text, material, need=need, min_len=min_len):
            planned = set_next_step(conn, project_id, next_step or text)
            return {
                **(planned or dict(row)),
                "ok": False,
                "not_grounded": True,
                "reason": (
                    "заметка не связана с прочитанным: назови материал "
                    "(название, автора, цитату) и то, что из него поняла"
                ),
                "project": dict(row),
            }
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
    # Одно прочитанное — одна запись: иначе один кадр годен был бы десятку
    # заметок, и журнал снова наполнился бы отчётами.
    clear_evidence(conn, project_id)
    return dict(conn.execute("SELECT * FROM projects WHERE id = ?", (int(project_id),)).fetchone())


# --- материал проекта --------------------------------------------------------


def _sources_raw(project: Any) -> list[dict[str, Any]]:
    """Список источников проекта из JSON-колонки."""
    raw = str((project or {}).get("sources") or "").strip()
    if not raw:
        return []
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return []
    if not isinstance(data, list):
        return []
    return [item for item in data if isinstance(item, dict)]


def list_sources(conn: sqlite3.Connection, project_id: int) -> list[dict[str, Any]]:
    """Источники материала проекта: что читать, когда берётся за дело."""
    row = conn.execute(
        "SELECT sources FROM projects WHERE id = ?", (int(project_id),)
    ).fetchone()
    if row is None:
        return []
    return _sources_raw(dict(row))


def add_source(
    conn: sqlite3.Connection,
    project_id: int,
    kind: str,
    value: str,
    *,
    note: str = "",
    max_sources: int | None = None,
) -> dict[str, Any] | None:
    """Прикрепить материал к проекту: адрес, запрос, файл или кусок текста.

    Материал — это то, что можно прочитать. Пока источников нет, записать
    «я разобрала» не на чем, и проект честно стоит.
    """
    row = conn.execute("SELECT * FROM projects WHERE id = ?", (int(project_id),)).fetchone()
    if row is None:
        return None
    kind = str(kind or "").strip().lower()
    if kind not in SOURCE_KINDS:
        return {"ok": False, "reason": f"не знаю, что это за материал: {kind}"}
    text = str(value or "").strip()
    if not text:
        return {"ok": False, "reason": "пустой материал"}
    if max_sources is None:
        from ..config import load_config

        max_sources = int(load_config().autonomy.project_sources_max)
    sources = _sources_raw(dict(row))
    if len(sources) >= max(0, int(max_sources)):
        return {
            "ok": False,
            "reason": f"источников уже {len(sources)}, больше не прикрепить",
        }
    sources.append(
        {
            "kind": kind,
            "value": text[:500],
            "note": str(note or "").strip()[:200],
            "ts": datetime.now().isoformat(timespec="seconds"),
            "used_ts": "",
        }
    )
    conn.execute(
        "UPDATE projects SET sources = ? WHERE id = ?",
        (json.dumps(sources, ensure_ascii=False), int(project_id)),
    )
    return {"ok": True, "project_id": int(project_id), "source": sources[-1], "count": len(sources)}


def next_source(conn: sqlite3.Connection, project_id: int) -> dict[str, Any] | None:
    """Следующий не использованный источник: сначала прикреплённые."""
    for item in list_sources(conn, project_id):
        if not item.get("used_ts"):
            return item
    return None


def mark_source_used(conn: sqlite3.Connection, project_id: int, value: str) -> None:
    """Отметить источник прочитанным: в следующий раз возьмёт другой."""
    row = conn.execute(
        "SELECT sources FROM projects WHERE id = ?", (int(project_id),)
    ).fetchone()
    if row is None:
        return
    sources = _sources_raw(dict(row))
    changed = False
    for item in sources:
        if str(item.get("value") or "") == str(value or "") and not item.get("used_ts"):
            item["used_ts"] = datetime.now().isoformat(timespec="seconds")
            changed = True
            break
    if changed:
        conn.execute(
            "UPDATE projects SET sources = ? WHERE id = ?",
            (json.dumps(sources, ensure_ascii=False), int(project_id)),
        )


# --- память о поисках --------------------------------------------------------


def search_history(conn: sqlite3.Connection, project_id: int) -> list[dict[str, Any]]:
    """История поисков по проекту: какие запросы уходили и что нашлось."""
    raw = str(get_kv(conn, SEARCH_KEY.format(int(project_id))) or "")
    if not raw:
        return []
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return []
    if not isinstance(data, list):
        return []
    return [item for item in data if isinstance(item, dict)]


def used_search_queries(conn: sqlite3.Connection, project_id: int) -> set[str]:
    """Запросы, которые уже уходили в поисковик по этому проекту.

    Неудачные попытки (поисковик не ответил) сюда не входят: их надо
    повторить, когда браузер оживёт.
    """
    return {
        str(item.get("query") or "").strip()
        for item in search_history(conn, project_id)
        if item.get("search_ok") and str(item.get("query") or "").strip()
    }


def read_urls(conn: sqlite3.Connection, project_id: int) -> set[str]:
    """Адреса, которые она уже прочитала: к ним больше не ходим."""
    return {
        str(item.get("url") or "").strip()
        for item in search_history(conn, project_id)
        if item.get("read_ok") and str(item.get("url") or "").strip()
    }


def url_attempts(conn: sqlite3.Connection, project_id: int) -> dict[str, int]:
    """Сколько раз пробовали прочитать каждый адрес по проекту."""
    counts: dict[str, int] = {}
    for item in search_history(conn, project_id):
        url = str(item.get("url") or "").strip()
        if not url:
            continue
        counts[url] = counts.get(url, 0) + 1
    return counts


def remember_search(
    conn: sqlite3.Connection,
    project_id: int,
    query: str,
    url: str = "",
    *,
    search_ok: bool = True,
    read_ok: bool = True,
    max_entries: int | None = None,
) -> None:
    """Запомнить поиск по проекту: запрос, адрес и чем он закончился.

    Пустой `url` означает, что выдача была, а взять из неё было нечего:
    такой запрос тоже запоминается, чтобы не спрашивать его снова.
    `search_ok=False` — поисковик не ответил: такой запрос стоит повторить
    позже, когда браузер оживёт.
    """
    if max_entries is None:
        from ..config import load_config

        max_entries = int(load_config().autonomy.project_searches_max)
    entries = search_history(conn, project_id)
    entries.append(
        {
            "query": str(query or "").strip()[:200],
            "url": str(url or "").strip()[:500],
            "ts": datetime.now().isoformat(timespec="seconds"),
            "search_ok": bool(search_ok),
            "read_ok": bool(read_ok),
        }
    )
    limit = max(1, int(max_entries))
    set_kv(
        conn,
        SEARCH_KEY.format(int(project_id)),
        json.dumps(entries[-limit:], ensure_ascii=False),
    )


# --- доказательство чтения ---------------------------------------------------

# Слова, из-за которых слово считается служебным, а не содержательным.
GROUND_STOPWORDS = frozenset(
    {
        "который",
        "которая",
        "которое",
        "которые",
        "этого",
        "этому",
        "также",
        "потому",
        "поэтому",
        "своими",
        "своих",
        "свой",
        "своя",
        "свое",
        "сделала",
        "взяла",
        "прочитала",
        "записала",
        "разобрала",
        "сравнила",
        "посмотрела",
        "изучила",
        "нашла",
        "говорит",
        "сказано",
        "написано",
        "можно",
        "нужно",
        "чтобы",
        "прочитал",
        "прочитано",
        "сделано",
        "записано",
        "разобрано",
    }
)


def significant_words(text: str, min_len: int = 6) -> set[str]:
    """Значащие слова текста: длинные и не служебные."""
    pattern = rf"[а-яёa-z]{{{max(1, int(min_len))},}}"
    words = set(re.findall(pattern, str(text or "").lower()))
    return words - GROUND_STOPWORDS


def grounded(note: str, material: str, need: int = 1, min_len: int = 6) -> bool:
    """Заметка привязана к материалу: есть ли общее значащее слово.

    Без этой проверки модель писала «прочитала и разобрала» — отчёт о
    действии, в котором нет ни слова о том, что именно она читала.
    """
    if int(need) <= 0:
        return True
    note_words = significant_words(note, min_len)
    if not note_words:
        return False
    material_words = significant_words(material, min_len)
    return len(note_words & material_words) >= int(need)


def record_evidence(
    conn: sqlite3.Connection,
    project_id: int,
    tool: str,
    detail: str = "",
    text: str = "",
) -> dict[str, Any]:
    """Запомнить, что она прочитала: чем, что, когда и сам текст.

    Это то, чем потом проверяется запись о проекте. Без такой отметки
    прогресс не засчитывается, а без текста — нельзя проверить, что
    заметка говорит о прочитанном, а не о самом факте чтения.

    `project_id` = 0 означает «читала, но не для конкретного проекта»:
    такая отметка подойдёт любому проекту, но не более одной записи.
    """
    payload = {
        "ts": time.time(),
        "tool": str(tool or ""),
        "detail": str(detail or "")[:300],
        "text": str(text or "")[:20000],
        "project_id": int(project_id or 0),
    }
    body = json.dumps(payload, ensure_ascii=False)
    if int(project_id or 0):
        set_kv(conn, EVIDENCE_KEY.format(int(project_id)), body)
    else:
        # Общая отметка: читала, но не для конкретного проекта. Такая
        # отметка подойдёт любому проекту, но сработает только один раз.
        set_kv(conn, LAST_EVIDENCE_KEY, body)
    return payload


def has_evidence(
    conn: sqlite3.Connection,
    project_id: int,
    *,
    window_minutes: float | None = None,
    tools: tuple[str, ...] | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Прочитала ли она что-нибудь по этому проекту недавно.

    Возвращает (свежее ли, отметка). Пустой список инструментов означает
    «любой инструмент считается чтением».
    """
    if window_minutes is None:
        from ..config import load_config

        window_minutes = float(load_config().autonomy.project_evidence_window_minutes)
    if tools is None:
        from ..config import load_config

        tools = tuple(load_config().autonomy.project_evidence_tools)

    def _fresh(raw: str) -> tuple[bool, dict[str, Any]]:
        if not raw:
            return False, {}
        try:
            data = json.loads(raw)
        except (TypeError, ValueError):
            return False, {}
        if not isinstance(data, dict):
            return False, {}
        try:
            stamp = float(data.get("ts") or 0.0)
        except (TypeError, ValueError):
            return False, {}
        if stamp <= 0:
            return False, {}
        if (time.time() - stamp) / 60.0 > max(0.0, float(window_minutes)):
            return False, data
        if tools and str(data.get("tool") or "") not in tools:
            return False, data
        return True, data

    fresh, data = _fresh(get_kv(conn, EVIDENCE_KEY.format(int(project_id)), ""))
    if fresh:
        return True, data
    # Общая отметка: читала без привязки к проекту. Если отметка была
    # сделана для конкретного проекта — она к этому проекту не относится.
    fresh, data = _fresh(get_kv(conn, LAST_EVIDENCE_KEY, ""))
    if not fresh:
        return False, data
    if int(data.get("project_id") or 0) not in (0, int(project_id)):
        return False, data
    return True, data


def clear_evidence(conn: sqlite3.Connection, project_id: int) -> None:
    """Сбросить отметку о чтении: следующая запись снова потребует материала."""
    if int(project_id or 0):
        set_kv(conn, EVIDENCE_KEY.format(int(project_id)), "")
    set_kv(conn, LAST_EVIDENCE_KEY, "")


def names_other_project(
    conn: sqlite3.Connection, project: Any, note: str
) -> str:
    """Назван ли в заметке другой проект: вернуть его название.

    Она путала «Чтение людей» с «Выбор в играх» — и заметка о разборе уезжала
    в чужой журнал. Теперь такая заметка не принимается вовсе.
    """
    text = str(note or "").strip()
    if not text:
        return ""
    # Проект приходит и как словарь, и как строка из sqlite — берём
    # название одинаково, чтобы проверка не ломалась на типе.
    if isinstance(project, dict):
        current = str(project.get("title") or "").strip().lower()
    else:
        try:
            current = str(project["title"] or "").strip().lower()
        except (KeyError, IndexError, TypeError):
            current = ""
    for item in list_projects(conn, only_active=True):
        title = str(item.get("title") or "").strip()
        if not title:
            continue
        lowered = title.lower()
        if lowered == current:
            continue
        if f"«{title}»" in text or f"«{title.lower()}»" in text:
            return title
        # Название без кавычек — только если оно длинное и не совпадает
        # с общим словом: «выбор в играх» внутри фразы — ещё одно дело.
        if len(title) >= 8 and lowered in text.lower():
            return title
    return ""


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
    "EVIDENCE_KEY",
    "MAX_ACTIVE",
    "MAX_PER_DAY",
    "SEARCH_KEY",
    "SOURCE_KINDS",
    "WORK_KEY",
    "add_progress",
    "add_source",
    "choose_project",
    "clear_evidence",
    "close_project",
    "create_project",
    "has_evidence",
    "journal_tail",
    "list_projects",
    "list_sources",
    "looks_like_plan",
    "mark_source_used",
    "mark_worked",
    "minutes_since_work",
    "names_other_project",
    "next_source",
    "read_urls",
    "record_evidence",
    "remember_in_knowledge",
    "remember_search",
    "rotate",
    "search_history",
    "seed_projects",
    "set_next_step",
    "url_attempts",
    "used_search_queries",
]