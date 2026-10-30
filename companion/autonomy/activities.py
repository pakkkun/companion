"""Что она может делать сама.

Никаких выдуманных событий: каждая активность выполняется по-настоящему и попадает
в журнал, который потом видит и она, и панель.
"""

from __future__ import annotations

import ast
import sqlite3
import time
from datetime import datetime
from typing import TYPE_CHECKING, Any

from ..config import load_limits
from ..memory.store import record_activity
from ..text import clamp

if TYPE_CHECKING:
    from ..tools.gateway import ToolGateway

# Что доступно без разрешения пользователя (совпадает с tools_policy.yaml)
SELF_ACTIVITY = (
    "web.read_news",
    "web.read_twitter",
    "web.find_books",
    "web.search",
    "web.read_page",
    "browser.open",
    "browser.read",
    # Виртуальные действия в её же окне: прокрутить, нажать, напечатать.
    # Разрешения не нужно — это её браузер, и события идут в страницу.
    "browser.act",
    # Список полей и кнопок страницы: без него она угадывает разметку и
    # промахивается (поле поиска DuckDuckGo — это textarea, а не input).
    "browser.controls",
    "fs.read",
    "notes.write",
    "machine.observe",
    "screen.watch",
    "image.look",
    "image.parts",
    # Образы она заводит сама: увидела узнаваемого персонажа — завела образ и
    # положила кусок кадра в его опоры. Без этих двух инструментов автономия
    # до образов не доходит: механизм есть, а дороги к нему нет.
    "image.profile_create",
    "image.profile_add",
    "canvas.look",
    "canvas.draw",
    "canvas.save",
    "projects.progress",
    "projects.source",
    "projects.sources",
    "projects.attach",
    "self.reflect",
    "discord.servers",
    "discord.read_channel",
    "discord.friends",
    "discord.chats",
    "discord.open_chat",
)

WEIGHTS = {
    "web.read_news": 2,
    "web.read_twitter": 2,
    "web.find_books": 1,
    # Поиск и чтение страницы — это материал для проектов и для разговора.
    "web.search": 1,
    "web.read_page": 1,
    "browser.open": 2,
    "browser.read": 2,
    "browser.act": 1,
    "browser.controls": 1,
    "fs.read": 1,
    "notes.write": 1,
    "machine.observe": 1,
    "screen.watch": 1,
    # Картинки: посмотреть, нарисовать, сохранить.
    "image.look": 1,
    # Разбор кадра на части: дороже обычного взгляда (ещё один вызов
    # зрения), поэтому и выбирается реже.
    "image.parts": 1,
    "canvas.look": 1,
    "canvas.draw": 1,
    "canvas.save": 1,
    # Проект — не «любимое занятие на каждый тик», а работа: раньше вес был
    # вдвое выше остальных, и она выбирала его почти всегда.
    "projects.progress": 1,
    "projects.source": 1,
    "projects.sources": 1,
    "projects.attach": 1,
    "self.reflect": 1,
    "discord.servers": 1,
    "discord.read_channel": 2,
    "discord.friends": 1,
    "discord.chats": 1,
    "discord.open_chat": 1,
}

# О чём ей интересно подумать, когда она сама выбирает тему
READ_TOPICS = ("новости", "книги", "то, что он любит", "сны", "свои проекты")


# Настроение меняет, чем ей хочется заняться. Скуке — чтение, тревоге — взгляд
# на его экран, интересу — свой проект. Раньше выбор был всегда одинаковым,
# и её жизнь выглядела расписанием, а не настроением.
MOOD_WEIGHTS: dict[str, dict[str, float]] = {
    "скука": {"web.read_news": 3.0, "web.find_books": 3.0, "web.read_twitter": 2.0},
    "тревога": {"screen.watch": 3.0, "machine.observe": 2.5, "discord.read_channel": 1.5},
    "обида": {"self.reflect": 2.5, "screen.watch": 1.5},
    "интерес": {"projects.progress": 2.2, "web.read_news": 1.5},
    "радость": {"projects.progress": 1.6, "web.read_twitter": 1.5},
    "тепло": {"projects.progress": 1.3, "self.reflect": 1.5},
    "раздражение": {"projects.progress": 1.6, "web.read_news": 1.5},
    "грусть": {"self.reflect": 2.0, "notes.write": 2.0},
}

# Чем она сильнее чувствует, тем сильнее это меняет её занятия.
MOOD_STRENGTH_FULL = 0.4

# Подсказка планировщику: что делает это состояние.
MOOD_HINTS: dict[str, str] = {
    "скука": "тебе скучно — займись чем-нибудь, а не сиди",
    "тревога": "ты тревожишься — посмотри, чем он занят",
    "обида": "ты обижена — займись своими делами, а не ним",
    "интерес": "тебе интересно — покопайся в своём проекте",
    "радость": "тебе хорошо — поделись этим, если есть что",
    "тепло": "тебе тепло — можно просто напомнить о себе",
    "раздражение": "тебе раздражает — займись своим, не отвечай на всё",
}


def summarize_result(value: Any, limit: int | None = None) -> str:
    """Человеческая строка вместо repr словаря.

    Журнал читает и она, и панель. `{'source': 'tass', 'items': [...]}` — это
    выгрузка; «tass: В Белгородской области…» — это её день.

    Длины берутся из конфига: обрезанный заголовок новости или обрывок фразы
    в «поводе» читаются как поломка, а не как её день.
    """

    limits = load_limits()
    if limit is None:
        limit = limits.activity_result

    def brief(item: Any, size: int | None = None) -> str:
        if size is None:
            size = limits.news_item
        return clamp(" ".join(str(item).split()), size)

    def one(key: str, val: Any) -> str:
        if key in _RESULT_SKIP:
            return ""
        label = _RESULT_KEYS.get(key, key)
        if isinstance(val, dict):
            val = summarize_result(val, limit=max(120, limit // 2))
        elif isinstance(val, list) and val:
            # Списки — это в первую очередь новости. Раньше здесь оставалось
            # два заголовка по 40 символов, и новость обрезалась на середине.
            val = ", ".join(brief(v) for v in val[: limits.news_items])
        elif isinstance(val, str):
            val = brief(val)
        elif isinstance(val, (int, float)) and not isinstance(val, bool):
            val = str(val)
        else:
            return ""
        if not val:
            return ""
        if key == "result":
            val = RESULT_WORDS.get(val, val)
        return f"{label}: {val}" if label else val

    if isinstance(value, dict):
        bits = [one(key, val) for key, val in value.items()]
        text = "; ".join(bit for bit in bits if bit)
    elif isinstance(value, list):
        text = ", ".join(brief(v) for v in value[: limits.news_items])
    else:
        text = str(value)
    text = " ".join(text.split())
    return clamp(text, limit)


async def do_activity(
    kind: str,
    gateway: ToolGateway,
    conn: sqlite3.Connection,
    *,
    args: dict[str, Any] | None = None,
    channel: str = "system",
    ctx: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Выполнить активность через обычный шлюз — значит, те же правила и аудит."""
    if kind not in SELF_ACTIVITY:
        return {"ok": False, "reason": f"нечем заняться: {kind}"}
    # Политика может запретить занятие даже из списка кода: запрет в
    # tools_policy.yaml — источник истины, а не украшение.
    forbidden = {
        str(item)
        for item in (((ctx or {}).get("policy") or {}).get("autonomy") or {}).get(
            "forbidden_self_activity"
        )
        or []
    }
    if kind in forbidden:
        return {"ok": False, "reason": f"политика запрещает: {kind}"}
    result = await gateway.execute(kind, args or {}, channel=channel, ctx=ctx or {})
    if result.ok:
        record_activity(
            conn,
            kind="self",
            target=kind,
            result=summarize_result(result.value),
            note="сама, без просьбы",
        )
    # Провал остаётся в tool_audit, но не в её истории дел: «не вышло» —
    # это техническая запись, а не то, чем она занималась.
    return result.to_dict()


def activity_weights(
    exclude: list[str] | None = None, mood: str = "", intensity: float = 0.0
) -> dict[str, float]:
    """Веса занятий с учётом настроения.

    Скуке — чтение, тревоге — взгляд на его экран, интересу — свой проект.
    Чем слабее чувство, тем меньше оно меняет выбор.
    """
    pool = {k: float(v) for k, v in WEIGHTS.items() if k not in (exclude or [])}
    strength = min(1.0, max(0.0, float(intensity)) / MOOD_STRENGTH_FULL)
    for tool, factor in MOOD_WEIGHTS.get(str(mood or ""), {}).items():
        if tool in pool:
            pool[tool] *= 1.0 + (factor - 1.0) * strength
    return pool


def weighted_choice(
    exclude: list[str] | None = None, mood: str = "", intensity: float = 0.0
) -> str:
    """Взвешенный выбор занятия: проекты и чтение она любит больше."""
    import random

    pool = activity_weights(exclude, mood, intensity)
    if not pool:
        return "web.read_news"
    return random.choices(list(pool), weights=list(pool.values()))[0]


def daily_note(conn: sqlite3.Connection, lines: list[str]) -> str:
    """Оставить себе заметку в data/notes. Это её собственный дневник."""
    from ..config import load_config

    cfg = load_config()
    notes_dir = cfg.paths.data_dir / "notes"
    notes_dir.mkdir(parents=True, exist_ok=True)
    path = notes_dir / f"{datetime.now():%Y-%m}.md"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"\n## {datetime.now():%d.%m %H:%M}\n" + "\n".join(f"- {line}" for line in lines) + "\n")
    return str(path)


def cross_out_note(fragment: str, reason: str = "") -> dict[str, Any]:
    """Перечеркнуть запись в дневнике — как зачёркивают ручкой.

    Запись остаётся на месте: видно, что она была, что её перечеркнули и
    почему. Удалять нельзя: дневник — это её собственная история, и вычеркнутое
    в нём — тоже часть.
    """
    from ..config import load_config

    needle = str(fragment or "").strip()
    if not needle:
        return {"ok": False, "reason": "не указано, что перечеркнуть"}
    notes_dir = load_config().paths.data_dir / "notes"
    if not notes_dir.exists():
        return {"ok": False, "reason": "дневника ещё нет"}
    files = sorted(notes_dir.glob("*.md"))
    # Сначала самые свежие: перечёркивают обычно свежее.
    for path in reversed(files):
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for index in range(len(lines) - 1, -1, -1):
            line = lines[index]
            if not line.startswith("- ") or needle not in line:
                continue
            if line.lstrip().startswith("- ~~"):
                return {"ok": False, "reason": "эта запись уже перечёркнута"}
            body = line[2:].strip()
            why = str(reason or "").strip()
            suffix = f" (перечёркнула: {why})" if why else " (перечёркнула)"
            lines[index] = f"- ~~{body}~~{suffix}"
            try:
                path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            except OSError as exc:
                return {"ok": False, "reason": f"не записалось: {exc}"}
            return {"ok": True, "file": str(path), "text": lines[index]}
    return {"ok": False, "reason": "не нашла такой записи"}


def notes_updated_at() -> str:
    """Когда дневник обновлялся последний раз — чтобы было видно, что он живой."""
    from ..config import load_config

    notes_dir = load_config().paths.data_dir / "notes"
    if not notes_dir.exists():
        return ""
    files = list(notes_dir.glob("*.md"))
    if not files:
        return ""
    newest = max(path.stat().st_mtime for path in files)
    return datetime.fromtimestamp(newest).isoformat(timespec="seconds")


def notes_age_hours() -> float | None:
    """Сколько часов прошло с последней записи в дневнике.

    Часы, а не «время обновления»: дневник — это долг, и важно, давно ли она
    туда не заглядывала. None — дневника ещё нет.
    """
    from ..config import load_config

    notes_dir = load_config().paths.data_dir / "notes"
    if not notes_dir.exists():
        return None
    files = list(notes_dir.glob("*.md"))
    if not files:
        return None
    newest = max(path.stat().st_mtime for path in files)
    return (time.time() - newest) / 3600


# Словарь занятий: в журнале лежат машинные имена, а в памяти и в реплике они
# должны читаться как её жизнь, а не как выгрузка логов.
ACTIVITY_WORDS = {
    "coin_flip": "кидала монетку",
    "dice": "бросала кубик",
    "web.read_news": "читала новости",
    "web.read_twitter": "читала посты в X",
    "web.find_books": "искала книги",
    "browser.open": "открывала страницу",
    "browser.read": "читала страницу",
    "browser.act": "действовала в браузере",
    "browser.controls": "смотрела, что есть на странице",
    "notes.write": "записала мысль",
    "machine.observe": "смотрела на машину",
    "observe": "смотрела на машину",
    "web.search": "искала в интернете",
    "web.read_page": "читала страницу",
    "fs.read": "читала свой файл",
    "image.look": "смотрела картинку",
    "image.parts": "разобрала кадр на части",
    "image.profile_create": "завела образ",
    "image.profile_add": "добавила опору в образ",
    "canvas.look": "смотрела на холст",
    "canvas.draw": "рисовала на холсте",
    "canvas.save": "сохранила схему",
    "projects.progress": "двигала свой проект",
    "projects.source": "прикрепила материал к проекту",
    "projects.sources": "посмотрела материалы проекта",
    "projects.attach": "прикрепила картинку к проекту",
    "self.reflect": "думала о себе",
    "discord.servers": "смотрела, где она есть в Discord",
    "discord.read_channel": "читала серверный канал",
    "discord.friends": "смотрела список друзей",
    "discord.chats": "смотрела список бесед",
    "discord.open_chat": "переключилась на другую беседу",
    "initiative": "написала первой",
    "sleep": "спала и собрала день",
    "facts": "запомнила",
    "memory": "запомнила",
    "empathy": "читала людей",
}

RESULT_WORDS = {
    "win": "выиграла",
    "lose": "проиграла",
    "draw": "ничья",
    "abort": "бросила партию",
}

# Как называются ключи результата в её дневнике. Технические имена («source»,
# «items») читаются как выгрузка, а не как её день.
_RESULT_KEYS: dict[str, str] = {
    "source": "источник",
    "items": "",
    "titles": "",
    "books": "книги",
    "query": "запрос",
    "result": "",
    "project": "",
    "thought": "мысль",
    "note": "заметка",
    "text": "текст",
    "saved": "",
    "title": "проект",
    "goal": "цель",
    "next_step": "следующий шаг",
}

# Эти ключи в журнале только мешают.
_RESULT_SKIP = frozenset(
    {
        "ok",
        "board",
        "score",
        "moves",
        "file",
        "notes",
        "last_progress_ts",
        "created_at",
        "status",
        "id",
        "fact_id",
        "people",
        "dominant",
        "summary",
        "next_step_ts",
    }
)

def _readable_result(result: str, limit: int | None = None) -> str:
    """Починить старые строки журнала, где итог лежал python-repr.

    Разбираем на лету при чтении: переписывать базу не нужно, а в памяти
    и в панели всё равно должно читаться по-человечески.
    """
    if limit is None:
        limit = load_limits().activity_result
    text = result.strip()
    if text[:1] not in "{[":
        return result[:limit] + ("…" if len(result) > limit else "")
    # Старые строки обрезаны на 200 символах, поэтому просто literal_eval не
    # хватает: закрываем скобки и отбрасываем недописанный хвост по одному
    # элементу, пока не разберётся.
    candidate = text
    for _ in range(8):
        if candidate.count("'") % 2 == 1:
            candidate += "'"  # недописанная строка в конце
        open_sq = candidate.count("[") - candidate.count("]")
        open_cur = candidate.count("{") - candidate.count("}")
        candidate += "]" * open_sq + "}" * open_cur
        try:
            return summarize_result(ast.literal_eval(candidate), limit=limit)
        except (ValueError, SyntaxError):
            cut = candidate.rfind(", ")
            if cut <= 0:
                break
            candidate = candidate[:cut]
    return result[:limit] + ("…" if len(result) > limit else "")


def describe_activity(target: str, result: str = "", when: str = "") -> str:
    """Строка журнала по-человечески: «вчера читала новости: nplus1, хабр»."""
    verb = ACTIVITY_WORDS.get(target, target or "была занята")
    clean = RESULT_WORDS.get(result.strip(), "") or (_readable_result(result) if result else "")
    tail = f": {clean}" if clean else ""
    stamp = f"[{when}] " if when else ""
    return f"{stamp}{verb}{tail}"


def recent_notes(lines: int = 6) -> list[str]:
    """Последние строки её дневника — то, что она реально записала.

    Читаем файлы, а не базу: дневник это обычные файлы, их можно открыть и почитать
    глазами, и он остаётся понятным человеку.
    """
    from ..config import load_config

    notes_dir = load_config().paths.data_dir / "notes"
    if not notes_dir.exists():
        return []
    files = sorted(notes_dir.glob("*.md"), reverse=True)
    out: list[str] = []
    for path in files:
        try:
            content = path.read_text(encoding="utf-8")
        except OSError:
            continue
        for raw in content.splitlines():
            line = raw.strip()
            if line.startswith("- "):
                out.append(f"{path.stem}: {line[2:].strip()}")
        if len(out) >= lines:
            break
    return out[-lines:][::-1]