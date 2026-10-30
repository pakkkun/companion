"""Внимание к нему: она смотрит на его компьютер и решает, что с этим делать.

Замысел: раз она живёт, информация приходит к ней сама — не только из
диалога. Раз в тик она смотрит на срез машины и, если заметила новое,
решает: запомнить, сказать ему, сделать что-то или промолчать.

Правила жёсткие, иначе получается болтливый шпион: видно только то, что
разрешено политикой наблюдений; помнить можно не больше N фактов в сутки;
сказать — только через те же ограничения, что и обычная инициатива; молчать
всегда можно, и это самый частый исход.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
from datetime import datetime
from typing import TYPE_CHECKING, Any

from ..db.db import fetch_all_async
from ..machine import sensors
from ..machine.watch import WATCH_KIND
from ..text import clamp
from .presence import AWAY_SECONDS

if TYPE_CHECKING:
    from ..config import AppConfig
    from ..llm.router import Router

log = logging.getLogger(__name__)

# Вид наблюдения в таблице machine_observations: панель показывает их в «Машине».
OBSERVATION_KIND = "machine"
# Ключи в kv: «что было в прошлый раз» и курсор «до чего она уже посмотрела».
STATE_KEY = "autonomy:notice:state"
SEEN_KEY = "autonomy:notice:seen"
# Возвращение: несколько секунд активности после отсутствия.
BACK_SECONDS = 120.0
# Сколько наблюдений она держит перед глазами за раз.
PENDING_LIMIT = 6
# Старые наблюдения она не комментирует: «он вернулся» три часа назад — не новость.
FRESH_SECONDS = 2 * 3600
# Экранное наблюдение стареет быстрее: то, что было на экране пятнадцать минут
# назад, уже не повод говорить. Иначе она пересказывает старый кадр как свежий.
SCREEN_FRESH_SECONDS = 15 * 60
# Насколько длинным может быть факт о нём.
FACT_LIMIT = 200
# Насколько длинным может быть наблюдение. Лимит с запасом: описание кадра
# редко длиннее четырёхсот знаков, а жёсткий срез по двести рвал имена —
# «Болотный лорд» на конце списка участников превращался в «Болотный лор»,
# и она потом называла это как факт. Режем по границе слова (см. clamp).
OBSERVATION_LIMIT = 600


def _age_seconds(ts: str) -> float:
    """Сколько секунд прошло с момента наблюдения."""
    from ..core.clock import seconds_since

    return float(seconds_since(ts) or 0.0)


def _when(age: float | None) -> str:
    """Человеческое «когда это было»."""
    seconds = float(age or 0.0)
    if seconds < 90:
        return "только что"
    if seconds < 3600:
        return f"{int(seconds // 60)} мин назад"
    return f"{int(seconds // 3600)} ч назад"

REACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "reaction": {
            "type": "string",
            "description": "запомнить | сказать | сделать | промолчать",
        },
        "fact": {
            "type": "string",
            "description": "факт о нём, коротко, если reaction=запомнить",
        },
        "message": {
            "type": "string",
            "description": "реплика ему, 1-2 предложения, если reaction=сказать",
        },
        "action": {
            "type": "string",
            "description": "играть | читать | искать | работать | думать, если reaction=сделать",
        },
        "detail": {
            "type": "string",
            "description": "что именно, если reaction=сделать",
        },
        "mood": {"type": "string", "description": "как она сейчас, одной меткой"},
    },
    "required": ["reaction"],
}

# Разделители в заголовке окна: «документ - программа», «документ — программа».
_TITLE_SPLIT = re.compile(r"\s+[—–-]\s+")


def app_name(title: str) -> str:
    """Имя программы из заголовка окна.

    Заголовок выглядит как «main.py - Visual Studio Code»: программа — последний
    кусок. Документ — не программа, и в память ему не место.
    """
    if not title:
        return ""
    parts = [part.strip() for part in _TITLE_SPLIT.split(title) if part.strip()]
    if not parts:
        return ""
    return parts[-1][:60]


class Noticer:
    """Она замечает его действия и решает, что с ними делать."""

    def __init__(self, config: AppConfig, conn: sqlite3.Connection, router: Router) -> None:
        self.config = config
        self.conn = conn
        self.router = router

    # --- срез ---------------------------------------------------------------

    def _policy(self) -> dict[str, Any]:
        return self.config.tool_policy.get("machine_observation") or {}

    def sample(self) -> list[str]:
        """Посмотреть на компьютер и записать, что изменилось.

        Записывается только новое: иначе таблица наблюдений заполнится
        одинаковыми строками «он за компьютером» и перестанет что-то значить.
        """
        data = sensors.snapshot(self._policy())
        previous = self._state()
        notes: list[str] = []

        app = app_name(str(data.get("active_window") or ""))
        if app and app != str(previous.get("app") or ""):
            notes.append(f"он открыл {app}")

        idle = float(data.get("idle_seconds") or 0.0)
        was_away = bool(previous.get("away"))
        away = idle >= AWAY_SECONDS
        if away and not was_away:
            notes.append("он отошёл от компьютера")
        elif was_away and not away and idle <= BACK_SECONDS:
            notes.append("он вернулся за компьютер")

        now_processes = {
            str(item.get("name") or "") for item in (data.get("watched_processes") or [])
        }
        old_processes = {str(name) for name in (previous.get("processes") or [])}
        for name in sorted(now_processes - old_processes):
            if name:
                notes.append(f"он запустил {name}")

        self._save_state(
            {"app": app, "away": away, "processes": sorted(now_processes)}
        )
        for text in notes:
            self._record(text)
        return notes

    def _record(self, text: str, kind: str = OBSERVATION_KIND) -> None:
        self.conn.execute(
            "INSERT INTO machine_observations(ts, kind, payload) "
            "VALUES (datetime('now'), ?, ?)",
            (kind, clamp(text, OBSERVATION_LIMIT)),
        )

    def record(self, text: str, kind: str = OBSERVATION_KIND) -> None:
        """Записать наблюдение снаружи (например, её собственный взгляд на экран)."""
        self._record(text, kind)

    def _state(self) -> dict[str, Any]:
        from ..db.db import get_kv

        try:
            return json.loads(get_kv(self.conn, STATE_KEY, "{}") or "{}")
        except json.JSONDecodeError:
            return {}

    def _save_state(self, data: dict[str, Any]) -> None:
        from ..db.db import set_kv

        set_kv(self.conn, STATE_KEY, json.dumps(data, ensure_ascii=False))

    # --- что она заметила ---------------------------------------------------

    def _seen(self) -> int:
        from ..db.db import get_kv

        try:
            return int(get_kv(self.conn, SEEN_KEY, "0") or 0)
        except (TypeError, ValueError):
            return 0

    def mark_seen(self, upto: int) -> None:
        """Дальше этих наблюдений она не смотрит — иначе одно и то же заново."""
        from ..db.db import set_kv

        set_kv(self.conn, SEEN_KEY, str(int(upto)))

    def pending(self, limit: int = PENDING_LIMIT) -> list[dict[str, Any]]:
        """Наблюдения, которые она ещё не разобрала. Только свежие."""
        cursor = self._seen()
        rows = self.conn.execute(
            "SELECT id, ts, kind, payload FROM machine_observations "
            "WHERE kind IN (?, ?) AND id > ? ORDER BY id LIMIT ?",
            (OBSERVATION_KIND, WATCH_KIND, cursor, limit),
        ).fetchall()
        fresh: list[dict[str, Any]] = []
        for row in rows:
            kind = str(row["kind"] or OBSERVATION_KIND)
            limit = SCREEN_FRESH_SECONDS if kind == WATCH_KIND else FRESH_SECONDS
            age = _age_seconds(str(row["ts"] or ""))
            if age > limit:
                continue
            fresh.append(
                {
                    "id": int(row["id"]),
                    "text": str(row["payload"] or ""),
                    "kind": kind,
                    "age": age,
                }
            )
        return fresh

    def _is_fresh(self, ts: str) -> bool:
        """Наблюдение свежее, если оно не старше двух часов."""
        from ..core.clock import seconds_since

        age = seconds_since(ts)
        if age is None:
            return False
        return age <= FRESH_SECONDS

    def latest_id(self) -> int:
        row = self.conn.execute(
            "SELECT MAX(id) AS id FROM machine_observations WHERE kind = ?",
            (OBSERVATION_KIND,),
        ).fetchone()
        return int(row["id"] or 0) if row else 0

    def recent(self, limit: int = 3) -> list[str]:
        """Последние наблюдения — чтобы обычное решение принималось с учётом того, что она видела."""
        rows = self.conn.execute(
            "SELECT payload FROM machine_observations WHERE kind = ? ORDER BY id DESC LIMIT ?",
            (OBSERVATION_KIND, limit),
        ).fetchall()
        return [str(row["payload"] or "") for row in rows]

    # --- решение ------------------------------------------------------------

    async def decide(self, notes: list[dict[str, Any]]) -> dict[str, Any]:
        """Решить, что делать с увиденным. Молчание — тоже решение."""
        facts = [
            str(row["text"])
            for row in await fetch_all_async(
                self.conn,
                "SELECT text FROM facts WHERE subject = 'user' AND superseded_by IS NULL "
                "AND retracted = 0 ORDER BY id DESC LIMIT 8",
            )
        ]
        lines = "\n".join(
            f"- {_when(note.get('age'))}: {note['text']}" for note in notes
        )
        prompt = (
            "Ты девушка, ИИ-компаньон. Ты посмотрела на его компьютер и увидела "
            "(у каждого наблюдения — когда это было):\n"
            f"{lines}\n\n"
            f"Что ты уже знаешь о нём: {'; '.join(facts) or 'почти ничего'}\n"
            f"Сейчас {datetime.now():%H:%M}.\n\n"
            "Что тебе с этим делать? Выбери одно:\n"
            "- запомнить — это стоит помнить и дальше (fact: коротко о нём, своими словами)\n"
            "- сказать — хочешь прокомментировать (message: 1-2 предложения ему, без вопроса в конце)\n"
            "- сделать — хочешь что-то сделать в ответ (action: играть|читать|искать|работать|думать, "
            "detail: что именно)\n"
            "- промолчать — ничего особенного не произошло\n\n"
            "Правила, без которых ты будешь врать:\n"
            "- каждое наблюдение — отдельный момент. Не соединяй их в одну сцену: "
            "в игре он смотрел одно, в Discord — другое, и это не «одна картина»;\n"
            "- о том, что было минуту назад, говори в прошедшем времени. Свежим "
            "считается только самое последнее наблюдение, всё остальное — уже прошлое;\n"
            "- ты видишь окно, а не весь разговор. Кто с кем там говорит, по окну "
            "не узнать: не выдумывай участников и не пересказывай чужой спор;\n"
            "- имя, которое ты прочитала на экране, — это строка на экране, а не "
            "человек. «Igor Vihorkov» в игре может быть ником персонажа или "
            "союзника: не пиши «вы с Игорьком», если не знаешь, кто это;\n"
            "- опирайся только на то, что выше. Факт — только о нём, не о себе."
        )
        try:
            return await self.router.structured(
                "autonomy",
                [
                    {
                        "role": "system",
                        "content": "Отвечай по-русски, кратко, от женского лица.",
                    },
                    {"role": "user", "content": prompt},
                ],
                REACTION_SCHEMA,
                {"conversation": "notice"},
            )
        except Exception as exc:  # noqa: BLE001 - решение не обязано быть умным
            log.info("Реакция на наблюдение не удалась (%s): %s", type(exc).__name__, exc)
            return {"reaction": "промолчать"}

    # --- память --------------------------------------------------------------

    def facts_today(self) -> int:
        """Сколько фактов о нём она сегодня записала сама."""
        row = self.conn.execute(
            "SELECT COUNT(*) AS c FROM facts WHERE subject = 'user' "
            "AND ts >= datetime('now', '-1 day')"
        ).fetchone()
        return int(row["c"]) if row else 0

    def already_known(self, fact: str) -> bool:
        """Она не записывает одно и то же дважды."""
        needle = fact.strip().lower()
        if not needle:
            return False
        for row in self.conn.execute("SELECT text FROM facts WHERE subject = 'user'").fetchall():
            other = str(row["text"] or "").strip().lower()
            if other and (other == needle or needle in other or other in needle):
                return True
        return False

    def remember(self, text: str, source: str = "self") -> dict[str, Any]:
        """Запомнить факт о нём — по её собственному решению.

        source — откуда она это узнала: 'screen' (прочитала на экране) или
        'self' (решила по тому, что видела). Разница важна: прочитанное с
        экрана она потом пересказывает как «я видела», а не «он сказал».
        """
        from ..memory.store import add_fact, record_activity

        fact = (text or "").strip()[:FACT_LIMIT]
        if not fact:
            return {"ok": False, "reason": "пустой факт"}
        limit = int(self.config.autonomy.notice_facts_per_day)
        if self.facts_today() >= limit:
            return {"ok": False, "reason": "лимит фактов на сутки исчерпан"}
        if self.already_known(fact):
            return {"ok": False, "reason": "уже знаю"}
        # То, что она заметила на его компьютере, — деталь момента: в промпте
        # такая память не лежит, но находится по запросу.
        fact_id = add_fact(
            self.conn, fact, subject="user", importance=0.45, source=str(source or "self")
        )
        record_activity(
            self.conn,
            "notes",
            target="memory",
            result=fact[:200],
            note="запомнила сама",
        )
        return {"ok": True, "fact_id": fact_id, "text": fact}


__all__ = ["Noticer", "OBSERVATION_KIND", "app_name"]
