"""Свои образы: она заводит их сама, по тому что увидела.

Образ — узнаваемый вид (персонаж, место, стиль, предмет), который она хочет
помнить и потом узнавать по картинке. Раньше такие образы появлялись только
вручную: инструменты image.profile_create и image.profile_add были, но
автономия до них не доходила, а список её занятий их не содержал. Теперь у неё
есть отдельный сценарий: свежий кадр -> разбор на части -> имя от модели ->
образ заведён, а кусок лежит в его опорах.

Ограничения намеренные: зрение стоит квоты, а имя, выдуманное моделью, иногда
оказывается мусором. Поэтому частота разборов, лимит новых образов за сутки,
порог уверенности и слова, которые именем быть не могут, живут в
`config.yaml`, а не в коде.
"""

from __future__ import annotations

import logging
import sqlite3
import time
from datetime import datetime
from typing import Any

from ..db.db import get_kv, set_kv
from ..machine.parts import PROFILE_KINDS

log = logging.getLogger(__name__)

# Когда она последний раз разбирала кадр на части.
LAST_PASS_KEY = "autonomy:portrait:last_pass"
# Сколько образов завела сегодня: в ключе дата, поэтому счётчик сам обнуляется.
CREATED_KEY = "autonomy:portrait:created:{day}"
# Какой кадр она уже разбирала: иначе один и тот же кадр крошится каждый тик.
FRAME_KEY = "autonomy:portrait:frame:{image_id}"

# Источники кадров, из которых она берёт части: то, что она видела сама.
# Присланные картинки сюда не попадают — их она и так разбирала по просьбе.
FRAME_SOURCES = ("watch", "screen.look")

# Сколько кадров она перебирает за один раз, прежде чем решить, что новых нет.
FRAME_LIMIT = 20

PORTRAIT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "portraits": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "index": {
                        "type": "integer",
                        "description": "номер части в списке, начиная с 1",
                    },
                    "name": {
                        "type": "string",
                        "description": "имя образа: как персонажа или место называют",
                    },
                    "kind": {
                        "type": "string",
                        "enum": list(PROFILE_KINDS),
                        "description": "вид образа",
                    },
                    "note": {
                        "type": "string",
                        "description": "одна фраза: кто это и чем видно",
                    },
                    "confidence": {
                        "type": "number",
                        "description": "насколько уверена в имени, от 0 до 1",
                    },
                    "worth": {
                        "type": "integer",
                        "description": "1 — образ стоит завести, 0 — нет",
                    },
                },
                "required": ["index", "name", "kind", "confidence", "worth"],
            },
        },
    },
    "required": ["portraits"],
}


def fresh_frames(conn: sqlite3.Connection, *, minutes: int) -> list[dict[str, Any]]:
    """Свежие кадры, из которых она может взять части.

    Только то, что она видела сама: снимки экрана и кадры слежения.
    """
    window = max(1, int(minutes or 1))
    rows = conn.execute(
        "SELECT id, path, description, last_seen_ts FROM attachments "
        "WHERE source IN (?, ?) AND last_seen_ts IS NOT NULL "
        "AND last_seen_ts >= datetime('now', ?) "
        "ORDER BY last_seen_ts DESC LIMIT ?",
        (*FRAME_SOURCES, f"-{window} minutes", FRAME_LIMIT),
    ).fetchall()
    return [dict(row) for row in rows]


def person_in_frame(frame: dict[str, Any], hints: tuple[str, ...]) -> bool:
    """Похоже, что в кадре есть кто-то.

    Слово «похоже» честное: решение всё равно принимает модель, а список слов
    нужен только затем, чтобы не тратить зрение на кадры, где заведомо никого
    нет (терминал, таблица, пустой рабочий стол).
    """
    text = str(frame.get("description") or "").casefold()
    if not text:
        return False
    return any(word and word.casefold() in text for word in hints)


def generic_name(name: str, stopwords: tuple[str, ...]) -> bool:
    """Имя не годится: это описание, а не имя.

    «Девушка» или «персонаж» — это про кого-то, а не кто. Такое имя образу
    не помогает: по нему она не узнает никого.
    """
    text = str(name or "").strip()
    if len(text) < 2:
        return True
    words = set(text.casefold().replace(",", " ").replace("-", " ").split())
    stop = {str(word).strip().casefold() for word in stopwords if str(word).strip()}
    if words & stop:
        return True
    # Имя из одних цифр или знаков — не имя.
    return not any(char.isalpha() for char in text)


def frame_seen(conn: sqlite3.Connection, image_id: int) -> bool:
    """Разбирала ли она уже этот кадр."""
    return bool(get_kv(conn, FRAME_KEY.format(image_id=int(image_id)), ""))


def mark_frame(conn: sqlite3.Connection, image_id: int) -> None:
    """Отметить кадр разобранным: второй раз он не нужен."""
    set_kv(conn, FRAME_KEY.format(image_id=int(image_id)), str(time.time()))


def unmark_frame(conn: sqlite3.Connection, image_id: int) -> None:
    """Вернуть кадр в очередь: разбор не удался, а кадр ещё может пригодиться.

    Помечать кадр разобранным нужно, чтобы не жечь зрение на нём каждый
    тик. Но если разбор сорвался из-за отказа апстрима, кадр не виноват:
    без возврата в очередь он потерялся бы навсегда, и персонаж остался бы
    без образа.
    """
    conn.execute("DELETE FROM kv WHERE key = ?", (FRAME_KEY.format(image_id=int(image_id)),))


def pass_allowed(conn: sqlite3.Connection, cooldown_minutes: float) -> bool:
    """Пора ли снова смотреть кадр."""
    last = float(get_kv(conn, LAST_PASS_KEY, "0") or 0)
    gap = max(0.0, float(cooldown_minutes or 0)) * 60
    return (time.time() - last) >= gap


def note_pass(conn: sqlite3.Connection) -> None:
    """Отметить разбор кадра."""
    set_kv(conn, LAST_PASS_KEY, str(time.time()))


def created_today(conn: sqlite3.Connection) -> int:
    """Сколько новых образов она завела сегодня."""
    key = CREATED_KEY.format(day=datetime.now().strftime("%Y-%m-%d"))
    return int(get_kv(conn, key, "0") or 0)


def note_created(conn: sqlite3.Connection) -> int:
    """Записать, что образ заведён, и вернуть счётчик за сегодня."""
    key = CREATED_KEY.format(day=datetime.now().strftime("%Y-%m-%d"))
    count = created_today(conn) + 1
    set_kv(conn, key, str(count))
    return count


def pick_frame(
    conn: sqlite3.Connection,
    *,
    minutes: int,
    hints: tuple[str, ...],
) -> dict[str, Any] | None:
    """Самый свежий кадр, в котором может быть персонаж.

    Кадры без людей отмечаются сразу разобранными: они и завтра будут
    бесполезны, а зрение на них тратить нельзя.
    """
    for frame in fresh_frames(conn, minutes=minutes):
        image_id = int(frame.get("id") or 0)
        if not image_id or frame_seen(conn, image_id):
            continue
        if not person_in_frame(frame, hints):
            mark_frame(conn, image_id)
            continue
        return frame
    return None


def naming_prompt(parts: list[dict[str, Any]], *, known: list[str]) -> str:
    """Запрос к модели: как назвать части кадра."""
    lines = []
    for index, part in enumerate(parts, start=1):
        kind = str(part.get("kind") or "thing")
        name = str(part.get("name") or "").strip()
        description = str(part.get("description") or "").strip()
        head = f"{index}. {kind}"
        if name:
            # Имя в кавычках прочитано с самого кадра: значит, оно настоящее,
            # и модель не должна сомневаться в нём из-за описания.
            head += f" «{name}» (имя с кадра)"
        lines.append(f"{head}: {description}")
    existing = ", ".join(known) if known else "пока нет"
    return (
        "Ты девушка, ИИ-компаньон. Ты только что разобрала кадр на части и "
        "решаешь, какие из них стоит запомнить как свои образы — узнаваемые "
        "виды, которые потом узнаешь по картинке.\n\n"
        "Части кадра:\n" + "\n".join(lines) + "\n\n"
        f"Уже есть образы: {existing}.\n\n"
        "Для каждой части реши, стоит ли заводить образ и как его назвать.\n"
        "- Имя — это то, как её называют: «2B», «Девола и Попола», «Нир: "
        "Разрушенный город». Если имя неизвестно, не выдумывай его: имя из "
        "описания («девушка», «персонаж», «рисунок») образом быть не может — "
        "такую часть пропусти.\n"
        "- Узнала персонажа — назови его. Не выдумывай имя из описания "
        "вместо настоящего: если настоящего имени не знаешь, часть пропусти.\n"
        "- Заводи образ только для узнаваемого персонажа (из игры, аниме, "
        "фильма), для места или предмета, который правда хочешь запомнить.\n"
        "- Обычного человека из видеозвонка, случайного прохожего и куски "
        "интерфейса образом не делай.\n"
        "- Если образ с таким именем уже есть, не выдумывай новое имя: "
        "подойдёт то же самое, и опоры образа только укрепятся.\n"
        "- confidence — вероятность, что имя верное (от 0 до 1). Имя в "
        "кавычках прочитано с кадра — оно настоящее, ставь 0.9–1.0. Имя, "
        "которое ты уверенно узнала сама, — 0.8–0.9; имя, которое ты "
        "предполагаешь, — 0.5–0.7; имя, которое ты выдумала, — ноль.\n"
        "- worth — 1, если образ стоит завести, иначе 0.\n"
        "Отвечай по-русски."
    )


__all__ = [
    "CREATED_KEY",
    "FRAME_KEY",
    "LAST_PASS_KEY",
    "PORTRAIT_SCHEMA",
    "PROFILE_KINDS",
    "created_today",
    "fresh_frames",
    "generic_name",
    "mark_frame",
    "naming_prompt",
    "note_created",
    "note_pass",
    "pass_allowed",
    "person_in_frame",
    "pick_frame",
    "unmark_frame",
]
