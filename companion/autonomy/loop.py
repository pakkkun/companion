"""Автономный цикл: что она делает, когда он молчит.

Тики редкие, бюджет ограничен, ночные часы уважаются. Решение принимает она сама
(маленькая модель возвращает план), но рамку задаёт код: что можно, когда нельзя,
в каком объёме и с каким интервалом.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import random
import sqlite3
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from ..db.db import (
    fetch_all_async,
    fetch_one_async,
    get_kv,
    get_kv_async,
    run_db,
    set_kv,
    set_kv_async,
)
from ..emotions.core import EmotionCore
from ..emotions.life import apply_life_event, save_state
from ..emotions.scars import remember_scar
from ..machine import sensors
from ..machine.watch import WATCH_KIND, ScreenWatcher
from ..memory.store import record_activity
from ..solo import SoloChat, last_thought, save_thought
from . import painting, portraits, projects
from .absence import (
    DELTAS,
    AbsenceContext,
    absence_step,
    judge_absence,
    read_absence,
    thought_text,
)
from .activities import (
    ACTIVITY_WORDS,
    MOOD_HINTS,
    READ_TOPICS,
    SELF_ACTIVITY,
    describe_activity,
    do_activity,
    notes_age_hours,
    summarize_result,
    weighted_choice,
)
from .noticing import Noticer
from .presence import presence
from .projects import list_projects
from .queries import build_query_variants, shorten
from .sleep import Phase, SleepController

if TYPE_CHECKING:
    from ..config import AppConfig
    from ..llm.router import Router
    from ..memory.dream import Dreamer
    from ..tools.gateway import ToolGateway
    from .initiative import Initiator

log = logging.getLogger(__name__)

# Сколько символов её плана показывать целиком: обрезанный план в панели
# выглядит как ошибка, а не как «там дальше ещё что-то».
PLAN_DETAIL_LIMIT = 400

# Когда она последний раз думала сама с собой.
SELF_THINK_KEY = "solo:last_self_think"
# Последний номер исхода, на котором пересматривались доказательства дрейфа.
PERSONALITY_DRIFT_KEY = "cognition:personality_drift_review"

# Как часто повторяются прочие поводы: двинула проект, нечем заняться.
LIFE_PROGRESS_COOLDOWN = 60.0
LIFE_EMPTY_COOLDOWN = 90.0
# Сколько её собственных записей должно оказаться мусором, чтобы ей стало
# стыдно, и как часто это повторяется.
LIFE_TIDY_SHAME_COUNT = 5
LIFE_TIDY_COOLDOWN = 720.0

DECISION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {
            "type": "string",
            "description": (
                "ничего | играть | читать | твиттер | искать | смотреть | вкладка | "
                "следить | следить_за_экраном | работать | думать | спать | сервер | "
                "серверы | друзья | чат | чаты | рисовать | холст | прокрутить | поля"
            ),
        },
        "detail": {
            "type": "string",
            "description": (
                "что именно, по-русски: если работала — что сделала; если "
                "рисуешь — какая картина; если смотришь холст — что интересует"
            ),
        },
        "mood": {"type": "string", "description": "как она сейчас, одной меткой"},
        "next_step": {
            "type": "string",
            "description": "если работаешь над проектом — что сделаешь в следующий раз",
        },
    },
    "required": ["action", "detail", "mood"],
}

ACTION_TO_TOOL = {
    "читать": "web.read_news",
    "твиттер": "web.read_twitter",
    "искать": "web.find_books",
    "смотреть": "browser.open",
    "вкладка": "browser.read",
    "следить": "machine.observe",
    "следить_за_экраном": "screen.watch",
    "работать": "projects.progress",
    "думать": "self.reflect",
    "серверы": "discord.servers",
    "сервер": "discord.read_channel",
    "друзья": "discord.friends",
    "чаты": "discord.chats",
    "чат": "discord.open_chat",
    # Рисование и разглядывание холста: раньше маршрута к ним не было, и
    # инструмент отвечал «нет ни одного штриха».
    "рисовать": "canvas.draw",
    "холст": "canvas.look",
    # Прокрутить страницу в её же окне: длинная страница читается по кускам.
    "прокрутить": "browser.act",
    # Посмотреть, что на странице можно нажать: поля, кнопки, ссылки.
    "поля": "browser.controls",
    "ничего": "",
    "спать": "",
}

# Действия с неизменными аргументами: сама она ничего не решает.
_STATIC_TOOL_ARGS: dict[str, dict[str, Any]] = {
    "web.read_news": {"limit": 5},
    "web.read_twitter": {"limit": 5},
    "browser.read": {"limit": 10},
    # Сама по себе она в своём окне просто листает: длинная страница
    # читается по кускам, и без прокрутки дальше не заглянуть.
    "browser.act": {"action": "scroll", "dy": 600},
    # Смотрит, что на странице: поля, кнопки, ссылки.
    "browser.controls": {"limit": 20},
    "discord.servers": {},
    "discord.friends": {},
    "discord.chats": {},
}

# Заметка по проекту: что она поняла из материала и что будет дальше.
PROJECT_NOTE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "note": {
            "type": "string",
            "description": "заметка в журнал проекта: материал и вывод из него",
        },
        "next_step": {
            "type": "string",
            "description": "что делать дальше по проекту",
        },
    },
    "required": ["note"],
}

# Новые формулировки запроса: нужны, когда ключевые слова темы исчерпаны.
SEARCH_QUERIES_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "queries": {
            "type": "array",
            "items": {"type": "string"},
            "description": "короткие поисковые запросы по теме проекта",
        },
    },
    "required": ["queries"],
}


class AutonomyLoop:
    """Фоновая задача сервиса. Живёт, пока жив сервис."""

    def __init__(
        self,
        config: AppConfig,
        conn: sqlite3.Connection,
        router: Router,
        gateway: ToolGateway,
        lifecycle: SleepController,
        dreamer: Dreamer | None = None,
        initiator: Initiator | None = None,
    ) -> None:
        self.config = config
        self.conn = conn
        self.router = router
        self.gateway = gateway
        self.lifecycle = lifecycle
        self.dreamer = dreamer
        self.initiator = initiator
        # Читать страницы она может тем же браузером, в котором пишет.
        self.reader: Any = None
        # Вкладки того же окна: открыть страницу и прочитать её.
        self.tabs: Any = None
        # Канал Discord: через него она ходит по серверам и читает их.
        self.discord: Any = None
        # Внимание к нему: смотрит на компьютер и решает, что с увиденным делать.
        self.noticer = Noticer(config, conn, router)
        # Взгляд на экран: снимок активного окна и короткий разбор кадра,
        # когда картинка изменилась. Модель зовётся редко — на каждый кадр
        # её бюджет не рассчитан.
        self.watcher = ScreenWatcher(config, router, conn)
        # Настоящие названия Discord — чтобы сверять с ними прочитанное.
        self.watcher.names_provider = self._discord_names
        # Одиночный чат: там она думает вслух, сама с собой.
        self.solo = SoloChat(config, conn, router)
        # Эмоции: состояние общее с диалогом, и у неё есть свои поводы —
        # проект стоит, он молчит, инструмент не сработал.
        self.emotions = EmotionCore(config.emotions)
        # Куда ей написать первой: по умолчанию — веб. Каналы, где он только что
        # был, могут подменить цель (например, Discord).
        self.initiative_target: Callable[[], tuple[str, str] | None] | None = None
        # Доставка реплики в канал: (chat_id, текст) -> доехало ли. Без неё
        # инициатива осталась бы в памяти, но никто бы её не увидел.
        self.deliver: Callable[[str, str], Awaitable[bool]] | None = None
        self._task: asyncio.Task | None = None
        # Режим слежения за экраном: своя задача, свой такт (секунды, а не минуты).
        self._watch_task: asyncio.Task | None = None
        # Когда она последний раз реагировала на увиденное: между реакциями
        # нужен зазор, иначе она завалит его сообщениями.
        self._last_react = 0.0
        self.last_action: dict[str, Any] = {}
        # Последний срез: он сейчас за компьютером или отошёл. От этого зависит,
        # спит ли она и пишет ли первой.
        self.presence: dict[str, Any] = {"around": True, "idle_seconds": 0.0}
        # План отдельно от сделанного: план — это «собиралась», а не «делала».
        self.last_plan: dict[str, Any] = {}
        self._load_last_action()
        self.allowed = self._allowed_from_policy()
        # Проекты из конфига: заготовок в коде больше нет, темы — её. Но если
        # человек описал проект в конфиге, это его слово.
        if self.config.autonomy.seed_projects:
            created = projects.seed_projects(conn, self.config.autonomy.seed_projects)
            if created:
                log.info("Автономия: заведено проектов из конфига — %d", created)

    def _tool_ctx(self) -> dict[str, Any]:
        """Что инструменты видят из мира.

        Политика — обязательно: без неё инструмент, спрашивающий разрешения
        (например, слежение за экраном), отвечает «запрещено политикой»,
        хотя она разрешена.
        """
        return {
            "router": self.router,
            "reader": self.reader,
            "tabs": self.tabs,
            "discord": self.discord,
            "gateway": getattr(self, "gateway", None),
            "policy": self.config.tool_policy,
            # Память: инструмент может записать новое знание в её опыт.
            "conn": getattr(self, "conn", None),
        }

    def _allowed_from_policy(self) -> set[str]:
        """Пересечение кода и политики.

        Политика может только сузить список (fail-closed): если ключ удалён из
        tools_policy.yaml — автономия работает по списку кода, а не наоборот.
        Явный запрет из forbidden_self_activity отменяет занятие в любом случае:
        список в политике — источник истины, а не украшение.
        """
        autonomy_cfg = self.config.tool_policy.get("autonomy") or {}
        policy = autonomy_cfg.get("allowed_self_activity")
        forbidden = {
            str(item) for item in (autonomy_cfg.get("forbidden_self_activity") or []) if item
        }
        code_set = set(SELF_ACTIVITY) - forbidden
        if policy is None:
            # Ключа нет вовсе: работаем по списку кода.
            return code_set
        narrowed = code_set & {str(item) for item in policy}
        missing = code_set - narrowed
        if missing:
            log.warning("Политика запрещает часть занятий: %s", ", ".join(sorted(missing)))
        # Пусто после сужения — значит, нельзя ничего: возвращать список кода
        # значило бы отменить запрет.
        return narrowed

    # --- запуск --------------------------------------------------------------

    def start(self) -> None:
        if not self.config.autonomy.enabled or self._task is not None:
            return
        self._task = asyncio.create_task(self.run(), name="autonomy")
        log.info("Автономия включена: тик каждые %s c", self.config.autonomy.tick_seconds)
        if bool(getattr(self.config.vision, "live_enabled", True)):
            self._watch_task = asyncio.create_task(self._watch_loop(), name="vision-watch")

    async def stop(self) -> None:
        for task in (self._task, self._watch_task):
            if not task:
                continue
            task.cancel()
            # Отменённая задача может завершиться любой ошибкой — её здесь
            # ждём только ради корректного закрытия, поэтому глушим всё.
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        self._task = None
        self._watch_task = None

    async def run(self) -> None:
        interval = max(30, int(self.config.autonomy.tick_seconds))
        while True:
            try:
                await asyncio.sleep(interval)
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - фоновая задача не должна умирать
                log.warning("Тик автономии упал: %s", exc)

    async def _watch_loop(self) -> None:
        """Режим слежения: снимок экрана каждые несколько секунд.

        Тик автономии для этого слишком медленный: там минуты, а тут секунды.
        Описание кадра — отдельный вызов модели со своей квотой.
        """
        base = max(5, int(getattr(self.config.vision, "live_interval_seconds", 10)))
        while True:
            try:
                # После отказа апстрима темп падает: долбить бесплатный пул
                # нельзя, иначе квота кончится совсем.
                interval = max(base, int(self.watcher.backoff_seconds))
                await asyncio.sleep(interval)
                await self._live_watch()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - фоновая задача не должна умирать
                log.info("Режим слежения упал: %s", exc)

    async def _discord_names(self) -> list[str]:
        """Настоящие названия Discord: серверы, каналы, беседы.

        Прочитанное с экрана сверяется с ними: выдуманный «#сверо» сразу
        виден как выдумка.
        """
        if self.discord is None:
            return []
        names: list[str] = []
        try:
            servers = await self.discord.list_servers()
            for server in servers.get("servers") or []:
                names.append(str(server.get("server") or ""))
                for channel in server.get("channels") or []:
                    names.append(str(channel.get("channel") or ""))
            chats = await self.discord.list_chats()
            for chat in chats.get("chats") or []:
                names.append(str(chat.get("name") or ""))
        except Exception as exc:  # noqa: BLE001 - список имён не критичен
            log.debug("Список Discord не получился: %s", exc)
        return [name for name in names if name]

    async def _live_watch(self) -> None:
        """Один шаг слежения: снимок, описание, запись наблюдения."""
        if not self.watcher.mode_on():
            return
        if not self.presence.get("around"):
            # Его нет рядом: экран всё равно стоит, а звать модель незачем.
            return
        look = await self.watcher.look_live()
        if not look.get("ok"):
            return
        text = str(look.get("text") or "").strip()
        if not text and look.get("noticed"):
            # Отказ модели уже значит «там что-то есть». Не выдумываем
            # деталей, но и не делаем вид, что кадр был пустым.
            text = "что-то откровенное, но детали не разглядела"
            look["text"] = text
        if not text:
            return
        if look.get("vague"):
            text = f"неточно: {text}"
        note = f"увидела в окне «{look.get('window') or ''}»: {text}"
        self.noticer.record(note, kind=WATCH_KIND)
        log.info("Слежение: %s", note[:140])
        self._log_vision_attempts(look)
        self._remember_look(look)
        await self._react_to_look()

    def _log_vision_attempts(self, look: dict[str, Any]) -> None:
        """Кто смотрел кадр и сколько это заняло: честная телеметрия зрения.

        Без неё в логе видно только «увидела в окне» — а по нему не понять,
        что кадр читали три модели или что основная ответила за полминуты.
        """
        attempts = look.get("attempts") or []
        if not attempts:
            return
        summary = ", ".join(
            f"{item.get('alias') or '?'} {item.get('status') or '?'} "
            f"{item.get('seconds') or 0} с"
            for item in attempts
        )
        log.info("Слежение: зрение — %s", summary)

    def _remember_look(self, look: dict[str, Any]) -> None:
        """Увиденное — в базу знаний: чтобы через неделю она помнила, что он играл.

        Одна запись на окно, обновляется на месте: кадры идут каждые пол-
        минуты, и если бы каждый становился записью, база забилась бы
        описаниями кадров вместо знаний.
        """
        from ..memory.knowledge import ensure_category, find_by_title, write_record

        window = str(look.get("window") or "").strip()
        text = str(look.get("text") or "").strip()
        if not text:
            return
        vague = bool(look.get("vague"))
        if vague:
            text = f"неточно: {text}"
        try:
            category = ensure_category(self.conn, "На его экране")
            existing = find_by_title(self.conn, window or "что было на экране")
            saved = write_record(
                self.conn,
                title=window or "что было на экране",
                text=text,
                category_id=int(category["id"]) if category else None,
                source="слежение",
                confidence=0.3 if vague else 0.5,
                record_id=int(existing["id"]) if existing else None,
            )
            if saved.get("ok") and saved.get("id"):
                self._keep_look_frame(int(saved["id"]), look, text)
        except Exception as exc:  # noqa: BLE001 - база знаний не должна ломать слежение
            log.debug("Не записала увиденное в базу знаний: %s", exc)

    def _keep_look_frame(self, record_id: int, look: dict[str, Any], text: str) -> None:
        """Положить кадр рядом с записью: образ помнится не только словами.

        Файл у записи один, поэтому пол-минутное слежение не превращается в
        сотню снимков одного окна: новый кадр заменяет старый.
        """
        vision = getattr(getattr(self, "config", None), "vision", None)
        if vision is not None and not bool(getattr(vision, "live_keep_frame", True)):
            return
        frame = str(look.get("image") or "").strip()
        if not frame:
            return
        from ..channels.attachments import read_saved_image
        from ..memory.images import remember_record_frame

        snapshot = read_saved_image(frame)
        if snapshot is None:
            return
        remember_record_frame(self.conn, int(record_id), data=snapshot[0], description=text)

    async def _react_to_look(self) -> None:
        """Отреагировать на увиденное сразу, а не на ближайшем тике.

        Тик автономии — раз в три минуты, а в режиме слежения она ждать не
        обязана. Но и заваливать его сообщениями нельзя: между реакциями
        проходит минимум live_react_seconds, а сверху работает часовой бюджет.
        """
        gap = float(getattr(self.config.vision, "live_react_seconds", 120) or 0)
        if gap <= 0:
            return
        now = time.monotonic()
        if (now - self._last_react) < gap:
            return
        self._last_react = now
        try:
            await self._notice(around=True)
        except Exception as exc:  # noqa: BLE001 - реакция не должна ронять слежение
            log.info("Слежение: реакция не получилась: %s", exc)

    # --- бюджет --------------------------------------------------------------

    def _hour_key(self) -> str:
        return datetime.now().strftime("%Y-%m-%d %H")

    def spent_this_hour(self) -> int:
        """Сколько своих дел она уже сделала за последний час — иначе бюджет не удержать."""
        row = self.conn.execute(
            "SELECT COUNT(*) AS c FROM activities WHERE kind='self' AND ts >= datetime('now','-1 hour')"
        ).fetchone()
        return int(row["c"]) if row else 0

    def budget_left(self) -> int:
        return max(0, int(self.config.autonomy.hourly_call_budget) - self.spent_this_hour())

    # --- решение -------------------------------------------------------------

    async def decide(self) -> dict[str, Any]:
        """Маленькая модель решает, чем заняться. План — обычный JSON по схеме."""
        recent = [
            row["target"]
            for row in await fetch_all_async(
                self.conn,
                "SELECT target FROM activities WHERE kind='self' ORDER BY id DESC LIMIT 8",
            )
        ]
        mood, intensity = self._mood()
        prompt = (
            "Ты девушка, ИИ-компаньон на компьютере. Пользователь молчит, и ты сама решаешь, "
            "чем заняться, чтобы не сидеть без дела. Выбери одно действие и напиши одной "
            "фразой, чем именно. Если совсем не хочется — действие 'ничего'.\n"
            f"Ты недавно делала: {', '.join(recent) if recent else 'ничего'}"
        )
        if bool(getattr(self.config.autonomy, "canvas_draw_enabled", True)):
            # Холст — её, и без напоминания модель о нём забывает: в списке
            # действий его нет среди привычных, а значит, картины не будет.
            prompt += (
                "\nУ тебя есть свой холст: иногда можно нарисовать картину "
                "(действие «рисовать») и посмотреть на неё (действие «холст»)."
            )
        if "browser.act" in self.allowed:
            # Своё окно она листает сама: длинная страница иначе читается
            # только до первого экрана.
            prompt += (
                "\nУ тебя открыта страница в твоём браузере: иногда можно "
                "прокрутить её дальше (действие «прокрутить») и посмотреть, "
                "что на странице можно нажать (действие «поля»)."
            )
        hint = MOOD_HINTS.get(mood, "")
        if hint and intensity >= 0.2:
            prompt += f"\nСейчас тебе {mood}: {hint}."
        seen = self.noticer.recent()
        if seen:
            prompt += f"\nТы недавно видела: {'; '.join(seen)}"
        projects_line = self._projects_line()
        if projects_line:
            prompt += f"\nТвои проекты:\n{projects_line}"
            prompt += (
                "\nЭто не список того, что надо начать: в журнале видно, где ты "
                "остановилась. Если берёшься за проект — продолжай с последней "
                "записи или следующего шага. В detail напиши, что именно сделала "
                "(прошедшее время), а в next_step — что делать дальше. Намерение "
                "делом не считается и проект не двигает."
            )
        duty = self.duty()
        if duty:
            prompt += f"\nТебя тянет: {duty['why']}. Возьмись за это, если можешь."
        try:
            data = await self.router.structured(
                "autonomy",
                [
                    {"role": "system", "content": "Отвечай по-русски, кратко, от женского лица."},
                    {"role": "user", "content": prompt},
                ],
                DECISION_SCHEMA,
                {"conversation": "autonomy"},
            )
            return data
        except Exception as exc:  # noqa: BLE001 - решение не обязано быть умным
            log.info("Решение автономии через модель не удалось (%s): %s", type(exc).__name__, exc)
            tool = weighted_choice(list(self.allowed), mood=mood, intensity=intensity)
            return {"action": _tool_to_action(tool), "detail": "", "mood": mood or "скука"}

    # --- долги ---------------------------------------------------------------

    def duty(self) -> dict[str, Any] | None:
        """Что её тянет, пока она свободна.

        Долг — это не настроение, а незакрытое дело: проект, который стоит,
        или дневник, в который она давно не писала. Пока долг есть, желание
        почитать новости его не отменяет: иначе проекты стоят месяцами,
        а дневник остаётся пустым.
        """
        options: list[dict[str, Any]] = []

        pull = max(0.1, float(self.config.autonomy.project_pull_hours))
        # Проекты, к которым она только что подступалась, долгом не считаются:
        # иначе один и тот же проект тянет её каждый тик.
        target = projects.choose_project(
            self.conn,
            cooldown_minutes=float(self.config.autonomy.project_work_cooldown_minutes),
        )
        if target:
            idle = _hours_since_utc(target.get("last_progress_ts"))
            # Проект, которого ни разу не касались, тоже стоит — и стоит вечно.
            if idle is None:
                idle = 999.0
            if idle >= pull:
                title = str(target.get("title") or "свой проект")
                step = str(target.get("next_step") or "").strip()
                detail = (
                    f"вернулась к «{title}» — он стоял {int(idle)} ч"
                    if idle < 999
                    else f"вернулась к «{title}» — он ещё не тронут"
                )
                if step:
                    detail += f"; следующий шаг: {step}"
                options.append(
                    {
                        "action": "работать",
                        "tool": "projects.progress",
                        "project_id": int(target.get("id") or 0),
                        "detail": detail,
                        "why": (
                            f"проект «{title}» стоит уже {int(idle)} ч"
                            if idle < 999
                            else f"проект «{title}» ещё не тронут"
                        ),
                        "overdue": idle / pull,
                    }
                )

        diary_pull = max(0.1, float(self.config.autonomy.diary_pull_hours))
        age = notes_age_hours()
        if age is None:
            # Дневника ещё нет: это тоже долг, но не самый срочный.
            options.append(
                {
                    "action": "думать",
                    "tool": "self.reflect",
                    "detail": "записываю первую мысль в дневник",
                    "why": "в дневнике пока пусто",
                    "overdue": 1.0,
                }
            )
        elif age >= diary_pull:
            options.append(
                {
                    "action": "думать",
                    "tool": "self.reflect",
                    "detail": f"записываю мысль в дневник — не писала {int(age)} ч",
                    "why": f"в дневник не писала уже {int(age)} ч",
                    "overdue": age / diary_pull,
                }
            )

        if not options:
            return None
        return max(options, key=lambda item: item["overdue"])

    # --- работа над проектом --------------------------------------------------
    #
    # Раньше проект «двигался» одной записью, и запись была отчётом о
    # прочитанном, которого не было. Теперь порядок жёсткий: сначала
    # материал, потом заметка об этом материале. Прочитать нечего — значит,
    # записи не будет: проект продолжает стоять, и это честно.

    async def _work_on_project(self, project: dict[str, Any]) -> dict[str, Any]:
        """Сессия работы: прочитать, потом записать."""
        project_id = int(project.get("id") or 0)
        if not project_id:
            return {"ok": False, "reason": "нет проекта"}
        material = await self._read_material(project)
        if not material.get("ok"):
            log.info(
                "Автономия: по проекту %s читать нечего — %s",
                project_id,
                material.get("reason"),
            )
            projects.mark_worked(self.conn, project_id)
            return {
                "ok": False,
                "reason": str(material.get("reason") or "нечего читать"),
                "project_id": project_id,
            }
        note_data = await self._write_project_note(project, material)
        note = str(note_data.get("note") or "").strip()
        next_step = str(note_data.get("next_step") or "").strip()
        if not note:
            projects.mark_worked(self.conn, project_id)
            return {
                "ok": False,
                "reason": "не смогла сформулировать заметку",
                "project_id": project_id,
            }
        result = await self.gateway.execute(
            "projects.progress",
            {
                "project_id": project_id,
                "note": note,
                "next_step": next_step,
            },
            channel="system",
            ctx=self._tool_ctx(),
        )
        projects.mark_worked(self.conn, project_id)
        value = result.value if isinstance(result.value, dict) else {}
        if not result.ok or not value.get("ok"):
            return {
                "ok": False,
                "reason": str(value.get("reason") or result.reason or "не принято"),
                "project_id": project_id,
                "note": note,
            }
        record_activity(
            self.conn,
            kind="self",
            target="projects.progress",
            result=f"по проекту «{project.get('title')}»: {note[:120]}",
            note="сама, без просьбы",
        )
        return {
            "ok": True,
            "project_id": project_id,
            "note": note,
            "material": material.get("label"),
        }

    async def _read_material(self, project: dict[str, Any]) -> dict[str, Any]:
        """Прочитать что-нибудь для проекта: источник проекта или поиск по теме."""
        project_id = int(project.get("id") or 0)
        ctx = {
            **self._tool_ctx(),
            "project_id": project_id,
            "project_detail": str(project.get("title") or ""),
        }
        source = projects.next_source(self.conn, project_id)
        if source:
            kind = str(source.get("kind") or "")
            value = str(source.get("value") or "").strip()
            if kind == "text" and value:
                # Текст, прикреплённый к проекту, — это материал: его не
                # надо нигде искать, его надо прочитать. Отмечаем прочитанное,
                # иначе запись о разборе не засчитается.
                projects.record_evidence(
                    self.conn,
                    project_id,
                    "projects.material",
                    str(source.get("note") or "")[:300],
                    value,
                )
                projects.mark_source_used(self.conn, project_id, value)
                return {
                    "ok": True,
                    "tool": "text",
                    "label": value[:120],
                    "text": value,
                }
            if kind == "url" and value:
                read = await self._call_tool(
                    "web.read_page",
                    {"url": value, "limit": self.config.autonomy.search_read_limit},
                    ctx,
                )
                material = _material_of(read)
                if material.get("ok"):
                    projects.mark_source_used(self.conn, project_id, value)
                    return material
                return material
            if kind == "file" and value:
                read = await self._call_tool("fs.read", {"path": value}, ctx)
                material = _material_of(read)
                if material.get("ok"):
                    projects.mark_source_used(self.conn, project_id, value)
                    return material
                return material
            if kind == "query" and value:
                found = await self._search_and_read(project, [value], ctx, rephrase=False)
                if found.get("ok"):
                    projects.mark_source_used(self.conn, project_id, value)
                    return found
                # Прикреплённый запрос не сработал: он больше не должен
                # тянуть проект за собой — иначе тот же запрос будет
                # уходить в поисковик снова и снова.
                projects.mark_source_used(self.conn, project_id, value)
        # Источников нет: ищем по теме проекта. Запрос короткий и из
        # значащих слов — длинная фраза поисковик не ищет.
        variants = self._query_variants(project)
        if not variants:
            return {"ok": False, "reason": "нечего читать: у проекта нет темы"}
        return await self._search_and_read(project, variants, ctx)

    def _query_variants(self, project: dict[str, Any]) -> list[str]:
        """Короткие запросы по теме проекта: от темы к деталям."""
        cfg = self.config.autonomy
        return build_query_variants(
            project,
            stopwords=cfg.search_query_stopwords,
            terms=cfg.search_query_terms,
            max_chars=cfg.search_query_max_chars,
            variants=cfg.search_query_variants,
        )

    async def _search_and_read(
        self,
        project: dict[str, Any],
        queries: list[str],
        ctx: dict[str, Any],
        *,
        rephrase: bool = True,
    ) -> dict[str, Any]:
        """Найти и прочитать страницу по теме: без повторов запросов и ссылок.

        Запрос, который уже отработал, повторяться не будет — иначе выдача
        будет той же самой. Адрес, который она уже читала, тоже: по выдаче
        она идёт дальше, а не топчется на первом результате.
        """
        project_id = int(project.get("id") or 0)
        used_before = projects.used_search_queries(self.conn, project_id)
        material = await self._try_queries(project, queries, ctx)
        if material.get("ok"):
            return material
        fresh_words = [
            str(query or "").strip() for query in queries if str(query or "").strip()
        ]
        if rephrase and fresh_words and all(query in used_before for query in fresh_words):
            # Ключевые слова исчерпаны: тему надо назвать иначе.
            fresh = await self._rephrased_queries(project, sorted(used_before))
            if fresh:
                return await self._try_queries(project, fresh, ctx)
        return material

    async def _try_queries(
        self, project: dict[str, Any], queries: list[str], ctx: dict[str, Any]
    ) -> dict[str, Any]:
        """Перебрать запросы и прочитать первую подходящую страницу."""
        project_id = int(project.get("id") or 0)
        cfg = self.config.autonomy
        used_queries = projects.used_search_queries(self.conn, project_id)
        read = projects.read_urls(self.conn, project_id)
        attempts = projects.url_attempts(self.conn, project_id)
        tried: list[str] = []
        for query in queries:
            text = str(query or "").strip()
            if not text or text in tried:
                continue
            tried.append(text)
            if text in used_queries:
                # Этот запрос уже отработал: повторять его — снова получить
                # ту же выдачу и застрять на ней.
                continue
            found = await self._call_tool(
                "web.search",
                {"query": text, "limit": cfg.search_results_limit},
                ctx,
            )
            if not found.get("ok"):
                log.info(
                    "Автономия: поиск не ответил (%s): %s", text, found.get("reason")
                )
                # Запрос не отработал — его надо повторить, когда браузер
                # оживёт, но попытку видно. Дальше не идём: если поисковик
                # не отвечает, остальные запросы тоже не ответят.
                projects.remember_search(
                    self.conn, project_id, text, "", search_ok=False, read_ok=False
                )
                break
            items = found.get("value", {}).get("items") or []
            opened = False
            for item in items:
                url = str(item.get("url") or "") if isinstance(item, dict) else ""
                if not url.startswith("http"):
                    continue
                if url in read:
                    # Этот адрес она уже читала: ищем дальше по выдаче.
                    continue
                if attempts.get(url, 0) >= cfg.search_url_attempts:
                    continue
                opened = True
                page = await self._call_tool(
                    "web.read_page", {"url": url, "limit": cfg.search_read_limit}, ctx
                )
                material = _material_of(page)
                attempts[url] = attempts.get(url, 0) + 1
                projects.remember_search(
                    self.conn,
                    project_id,
                    text,
                    url,
                    search_ok=True,
                    read_ok=bool(material.get("ok")),
                )
                if material.get("ok"):
                    return {**material, "query": text}
            if not opened:
                # Выдача есть, а взять из неё нечего: запрос запомнен,
                # чтобы не повторяться.
                projects.remember_search(
                    self.conn, project_id, text, "", search_ok=True, read_ok=False
                )
        return {
            "ok": False,
            "reason": (
                f"новых источников нет: перебрала {len(tried)} запросов, "
                "всё уже прочитано"
            ),
        }

    async def _rephrased_queries(
        self, project: dict[str, Any], used: list[str]
    ) -> list[str]:
        """Попросить модель назвать тему иначе: ключевые слова исчерпаны."""
        cfg = self.config.autonomy
        count = max(0, int(cfg.search_rephrases))
        if not count:
            return []
        title = str(project.get("title") or "").strip()
        goal = str(project.get("goal") or "").strip()
        known = ", ".join(used[-8:]) if used else "—"
        prompt = (
            f"Проект: «{title}». Цель: {goal}\n"
            f"Она уже искала по запросам: {known}.\n"
            f"Назови ещё {count} коротких поисковых запроса (по 2-4 слова) "
            "по этой теме, чтобы найти материал, который она ещё не читала. "
            "Только сами запросы, каждый с новой строки, без пояснений."
        )
        try:
            data = await self.router.structured(
                "autonomy",
                [
                    {
                        "role": "system",
                        "content": "Отвечай по-русски, только запросы.",
                    },
                    {"role": "user", "content": prompt},
                ],
                SEARCH_QUERIES_SCHEMA,
                {"conversation": "autonomy"},
            )
        except Exception as exc:  # noqa: BLE001 - без модели просто новых слов нет
            log.info(
                "Автономия: новые формулировки запроса не придумались (%s): %s",
                type(exc).__name__,
                exc,
            )
            return []
        raw = data.get("queries") if isinstance(data, dict) else None
        result: list[str] = []
        for item in list(raw or []):
            text = shorten(str(item or ""), cfg.search_query_max_chars)
            if text and text not in result:
                result.append(text)
        return result[:count]

    async def _call_tool(
        self, name: str, args: dict[str, Any], ctx: dict[str, Any]
    ) -> dict[str, Any]:
        """Вызвать инструмент через шлюз: те же правила, аудит и отметка о чтении."""
        result = await self.gateway.execute(name, args, channel="system", ctx=ctx)
        value = result.value if isinstance(result.value, dict) else {}
        if result.ok and value.get("ok"):
            record_activity(
                self.conn,
                kind="self",
                target=name,
                result=summarize_result(value),
                note="сама, без просьбы",
            )
            return {"ok": True, "value": value}
        return {
            "ok": False,
            "reason": str(value.get("reason") or result.reason or "не получилось"),
            "value": value,
        }

    async def _write_project_note(
        self, project: dict[str, Any], material: dict[str, Any]
    ) -> dict[str, Any]:
        """Написать заметку по прочитанному: материал и вывод из него."""
        limit = max(200, int(self.config.autonomy.project_session_material_chars))
        text = str(material.get("text") or "")[:limit]
        label = str(material.get("label") or "")
        goal = str(project.get("goal") or "").strip()
        title = str(project.get("title") or "").strip()
        prompt = (
            f"Ты работаешь над своим проектом «{title}». Цель: {goal}\n\n"
            f"Ты только что прочитала материал.\nЗаголовок: {label}\n"
            f"Материал:\n{text}\n\n"
            "Напиши одну заметку в журнал проекта. В ней должны быть: что за "
            "материал (название, автор или адрес), что в нём сказано по теме "
            "проекта и что ты из этого поняла. Пиши по-русски, от женского "
            "лица, в прошедшем времени. Не пиши «взяла текст», «сравнила "
            "приёмы», «записала в заметки» — это отчёт о действии, а не "
            "работа. Если из материала по теме ничего не следует — напиши это "
            "прямо, и это будет честная заметка."
        )
        try:
            data = await self.router.structured(
                "autonomy",
                [
                    {"role": "system", "content": "Отвечай по-русски, кратко, от женского лица."},
                    {"role": "user", "content": prompt},
                ],
                PROJECT_NOTE_SCHEMA,
                {"conversation": "autonomy"},
            )
        except Exception as exc:  # noqa: BLE001 - без модели просто нет заметки
            log.info(
                "Автономия: заметку по проекту написать не удалось (%s): %s",
                type(exc).__name__,
                exc,
            )
            return {}
        note = str((data or {}).get("note") or "").strip()
        if not note:
            return {}
        if not _grounded(note, material, self.config):
            # Заметка без единого общего слова с материалом — это отчёт о
            # чтении, а не запись о разборе. Такую не принимаем.
            log.info("Автономия: заметка по проекту без привязки к материалу")
            return {}
        return {
            "note": note,
            "next_step": str((data or {}).get("next_step") or "").strip(),
        }

    # --- её собственная жизнь ------------------------------------------------

    def _mood(self) -> tuple[str, float]:
        """Её состояние: метка и сила. Оно выбирает, чем ей хочется заняться."""
        state = self.emotions.load(self.conn)
        return state.label, state.intensity

    def _feel(
        self,
        kind: str,
        *,
        detail: str = "",
        cooldown_minutes: float = 0.0,
        scale: float = 1.0,
    ) -> None:
        """Событие её жизни сдвигает настроение — но не чаще, чем можно.

        Частота здесь важна: тревога из-за тишины не должна накапливаться
        каждый тик, а раздражение из-за одной неудачи — тем более.
        """
        key = f"emotions:last_{kind}"
        if cooldown_minutes > 0:
            last = get_kv(self.conn, key, "")
            if last:
                try:
                    if time.time() - float(last) < cooldown_minutes * 60:
                        return
                except ValueError:
                    pass
        state = self.emotions.load(self.conn)
        before = (state.label, round(state.intensity, 3))
        state = apply_life_event(
            self.emotions,
            self.conn,
            state,
            kind,
            detail=detail,
            scale=scale,
        )
        if (state.label, round(state.intensity, 3)) == before:
            return
        set_kv(self.conn, key, str(time.time()))
        save_state(self.emotions, self.conn, state, context=detail or kind)
        log.info("Автономия: %s -> %s (%.2f)", kind, state.label, state.intensity)

    async def _feel_silence(self, *, around: bool | None = None) -> None:
        """Тишина: факты — ей, чувство — тоже ей.

        Раньше тревога включалась на третьем часу и была одинаковой на третьи
        сутки. Теперь каждый шаг тишины — новая точка, где она сама решает,
        что это значит: ночью он спит, а если сказал, что уехал, тревожиться
        не о чем.
        """
        if self.lifecycle.state.phase == Phase.ASLEEP.value:
            return
        ctx = read_absence(
            self.conn,
            plan_window_hours=float(self.config.autonomy.absence_plan_window_hours),
            night_from=int(self.config.autonomy.absence_night_from),
            night_to=int(self.config.autonomy.absence_night_to),
            around=around,
        )
        number = absence_step(
            ctx.hours,
            first=float(self.config.autonomy.absence_first_hours),
            step=float(self.config.autonomy.absence_step_hours),
            max_step=int(self.config.autonomy.absence_max_steps),
        )
        if not number:
            return
        # Ключ привязан к началу тишины: следующее отсутствие — новые шаги,
        # а не «этот шаг уже прожит в прошлый раз».
        key = f"autonomy:absence:{int(ctx.since)}:{number}"
        if await get_kv_async(self.conn, key, ""):
            return
        verdict = await judge_absence(self.router, ctx, name=self.config.persona.name)
        await set_kv_async(self.conn, key, str(time.time()))
        self._live_absence(ctx, verdict)

    def _live_absence(self, ctx: AbsenceContext, verdict: dict[str, object]) -> None:
        """Применить её чувство и записать мысль в одиночный чат."""
        feel = str(verdict.get("feel") or "").strip().lower()
        why = " ".join(str(verdict.get("why") or "").split())
        try:
            strength = max(0.0, min(1.0, float(verdict.get("intensity") or 0.0)))
        except (TypeError, ValueError):
            strength = 0.0
        if feel in DELTAS and strength > 0:
            state = self.emotions.load(self.conn)
            before = (state.label, round(state.intensity, 3))
            state = self.emotions.apply_event(
                state,
                DELTAS[feel],
                feel,
                max(0.1, strength),
                why or f"он молчит {int(ctx.hours)} ч",
                time.time(),
            )
            if (state.label, round(state.intensity, 3)) != before:
                save_state(self.emotions, self.conn, state, context=why or feel)
                log.info(
                    "Отсутствие: %s -> %s (%.2f)", feel, state.label, state.intensity
                )
        save_thought(
            self.conn,
            thought_text(ctx, verdict),
            topic="тишина",
            source="absence",
        )
        if feel == "тревога":
            # Тишина оставляет шрам: его молчание она потом замечает острее.
            remember_scar(
                self.conn, "молчание", "тревога", 0.4, f"молчал {int(ctx.hours)} ч"
            )

    def _projects_line(self) -> str:
        """Её проекты — чтобы решение принималось с учётом того, что она бросила.

        Показываем не только название и цель, но и последние строки журнала и
        следующий шаг: без них она каждый раз начинает с чистого листа и
        говорит «надо начать» о том, что уже давно идёт.
        """
        tail_limit = max(0, int(self.config.autonomy.project_journal_lines))
        lines: list[str] = []
        for project in list_projects(self.conn, only_active=True):
            idle = _hours_since_utc(project.get("last_progress_ts"))
            when = f"не трогали {int(idle)} ч" if idle is not None else "ещё не трогала"
            lines.append(f"- «{project.get('title')}»: {project.get('goal')} ({when})")
            step = str(project.get("next_step") or "").strip()
            if step:
                lines.append(f"  следующий шаг: {step}")
            tail = projects.journal_tail(project, tail_limit)
            if tail:
                lines.append("  последнее сделанное: " + " / ".join(tail))
        return "\n".join(lines)

    async def _maybe_personality_drift(self) -> dict[str, Any]:
        """Пересмотреть дрейф только на новых исходах, без ручного CLI."""
        try:
            from ..cognition.outcomes import stats as journal_stats

            outcomes = int(journal_stats(self.conn)["outcomes"])
            previous = int(float(await get_kv_async(self.conn, PERSONALITY_DRIFT_KEY, "0")))
            if outcomes - previous < 4:
                return {"checked": False, "reason": "пока мало новых исходов"}
            from ..cognition.core import CognitiveCore
            from ..cognition.personality_drift import (
                apply_canary,
                from_journal,
                latest,
                log_proposal,
                review_canary,
            )

            core = CognitiveCore(self.config.cognition)
            reviewed = review_canary(self.conn, core)
            baseline = float(self.config.cognition.personality_traits.get("curiosity", 0.6))
            current = core.load(self.conn).personality.trait("curiosity", baseline)
            proposal = from_journal(self.conn, current=current, baseline=baseline)
            logged = False
            if proposal is not None:
                existing = latest(self.conn)
                old_count = int(
                    ((existing or {}).get("evidence") or {}).get("decision_count") or -1
                )
                if proposal.evidence["decision_count"] != old_count:
                    log_proposal(self.conn, proposal)
                    logged = True
            applied: dict[str, Any] = {"applied": False}
            if self.config.cognition.personality_drift_apply_enabled:
                applied = apply_canary(
                    self.conn, core, baseline=baseline, enabled=True
                )
            await set_kv_async(self.conn, PERSONALITY_DRIFT_KEY, str(outcomes))
            return {
                "checked": True,
                "reviewed": reviewed,
                "proposed": logged,
                "applied": applied,
            }
        except Exception as exc:  # noqa: BLE001 - самоизменение не должно ломать тик
            log.info("Пересмотр дрейфа не удался (%s): %s", type(exc).__name__, exc)
            return {"checked": False, "reason": "ошибка пересмотра дрейфа"}

    async def tick(self, *, force: bool = False) -> dict[str, Any]:
        """Один шаг автономии. Возвращает, что произошло."""
        result: dict[str, Any] = {"acted": False, "reason": ""}

        await self._maybe_dream()
        # Он сейчас за компьютером или отошёл: пока он рядом, «ночь» не причина.
        self.presence = presence(
            self.config,
            away_seconds=float(self.config.autonomy.presence_away_seconds),
        )
        around = bool(self.presence.get("around"))
        # Его тишина — тоже событие: каждые несколько часов она пересматривает
        # своё чувство. Но не в сон, и не когда он только что ответил.
        await self._feel_silence(around=around)
        await self._sample_notice(around=around)
        wrote = await self._maybe_write_first(force=force, around=around)
        # Мысль про себя — отдельным шагом: она не мешает ни разговору,
        # ни инициативе, ни бюджету дел.
        thought = await self._maybe_think(force=force, around=around)
        drift = await self._maybe_personality_drift()

        lifecycle = {
            **self.lifecycle.tick(around=around),
            "wrote_first": wrote,
            "thought": thought.get("thought", False),
            "personality_drift": drift,
        }

        paused = self._tick_pause(lifecycle, force=force, around=around)
        if paused is not None:
            return paused

        noticed = await self._notice(around=around)
        log.info(
            "Внимание к нему: %s (%s)",
            noticed.get("kind", "промолчать"),
            noticed.get("reason", ""),
        )
        if noticed.get("acted") and noticed.get("kind") in {"сказать", "сделать"}:
            # Одно дело за тик: сказала — значит, не занимается ничем другим.
            return {**lifecycle, "acted": True, "reason": noticed.get("reason", ""), "noticed": noticed}

        # База знаний: разбирает она сама, когда ей нечем заняться.
        await self._tidy_knowledge()

        # Свои образы: увидела узнаваемого персонажа — завела образ. Отдельным
        # шагом, а не одним из занятий: он дорогой (зрение плюс имя от модели)
        # и должен случаться редко, а не на каждом тике.
        portrait = await self._maybe_portrait()
        if portrait.get("acted"):
            result.update(
                {
                    **lifecycle,
                    "acted": True,
                    "tool": "image.profile_create",
                    "reason": str(portrait.get("reason") or "завела образ"),
                    "result": portrait,
                }
            )
            return result

        plan = await self.decide()
        action, detail, next_step, tool, plan = self._plan_action(plan)
        duty = self.duty()
        action, detail, tool, plan = self._apply_duty(plan, action, detail, tool, duty)
        if not tool:
            result.update(
                {**lifecycle, "acted": False, "reason": "решила ничего не делать", "plan": plan}
            )
            # Ничем не заняться — это тоже состояние: скука.
            self._feel("пусто", cooldown_minutes=LIFE_EMPTY_COOLDOWN)
            # План — это план. В «чем занялась сама» он не попадает.
            self.last_plan = {
                "ts": datetime.now().isoformat(timespec="seconds"),
                "action": action,
                "detail": detail,
                "next_step": next_step,
            }
            return result

        args = self._args_for(
            tool,
            detail,
            project_id=int(duty.get("project_id") or 0)
            if duty and tool == duty["tool"]
            else 0,
            next_step=next_step,
        )
        return await self._tick_act(
            tool=tool,
            args=args,
            plan=plan,
            action=action,
            detail=detail,
            lifecycle=lifecycle,
            result=result,
        )

    def _tick_pause(
        self,
        lifecycle: dict[str, Any],
        *,
        force: bool,
        around: bool,
    ) -> dict[str, Any] | None:
        """Сейчас работать нельзя: разговор, сон, бюджет или его отсутствие.

        None — тик продолжается.
        """
        phase = lifecycle["phase"]
        if phase == Phase.AWAKE.value:
            return {**lifecycle, "acted": False, "reason": "идёт разговор"}
        if phase == Phase.ASLEEP.value and not force:
            return {**lifecycle, "acted": False, "reason": lifecycle["sleep_reason"] or "спит"}
        if self.budget_left() <= 0 and not force:
            return {**lifecycle, "acted": False, "reason": "бюджет часа исчерпан"}
        if not around and not force:
            # Его нет рядом: она отдыхает. Думать — да, но только когда дневник
            # давно не тронут: остальное можно сделать, когда он вернётся.
            duty = self.duty()
            if not duty or duty.get("tool") != "self.reflect":
                return {**lifecycle, "acted": False, "reason": "он отошёл, она отдыхает"}
        return None

    def _plan_action(
        self,
        plan: dict[str, Any],
    ) -> tuple[str, str, str, str, dict[str, Any]]:
        """Что она надумала: действие, деталь, следующий шаг и инструмент.

        Модель отвечает словами, а инструмент выбирается по ним: незнакомое
        действие означает «ничего».
        """
        action = str(plan.get("action", "ничего")).lower().strip()
        detail = str(plan.get("detail", ""))[:PLAN_DETAIL_LIMIT]
        next_step = str(plan.get("next_step", ""))[:300]
        tool = ACTION_TO_TOOL.get(action, "")
        if not tool and action:
            # Модель может ответить «почитать что-нибудь» или «выпить чай».
            # Первое — это действие, второе — нет: умеем мы не всё.
            for known, known_tool in ACTION_TO_TOOL.items():
                if known and known in action and known_tool:
                    tool = known_tool
                    break
        if tool and tool not in self.allowed:
            tool = ""
            plan = {**plan, "action": "ничего", "detail": f"{action} запрещено политикой"}
        return action, detail, next_step, tool, plan

    def _apply_duty(
        self,
        plan: dict[str, Any],
        action: str,
        detail: str,
        tool: str,
        duty: dict[str, Any] | None,
    ) -> tuple[str, str, str, dict[str, Any]]:
        """Долг сильнее «почитать новости»: пока есть незакрытое дело, она им занята.

        Но если она прямо решила ничего не делать — это её право, долг его
        не отменяет.
        """
        if (
            duty
            and duty["tool"] in self.allowed
            and tool != duty["tool"]
            and action != "ничего"
        ):
            log.info("Автономия: тянет долг — %s", duty["why"])
            action = duty["action"]
            tool = duty["tool"]
            detail = duty["detail"]
            plan = {**plan, "action": action, "detail": detail, "mood": "решимость"}
        return action, detail, tool, plan

    async def _tick_act(
        self,
        *,
        tool: str,
        args: dict[str, Any],
        plan: dict[str, Any],
        action: str,
        detail: str,
        lifecycle: dict[str, Any],
        result: dict[str, Any],
    ) -> dict[str, Any]:
        """Выполнить выбранное действие и описать, что из этого вышло."""
        if tool == "canvas.draw":
            # Рисование: штрихи придумывает модель, а на холст их кладёт
            # программа. Без плана инструмент отвечал «нет ни одного штриха».
            session = await self._draw_picture(detail, mood=str(plan.get("mood") or ""))
            result.update(
                {
                    **lifecycle,
                    "acted": bool(session.get("ok")),
                    "tool": tool,
                    "plan": plan,
                    "result": session,
                    "reason": str(session.get("reason") or ""),
                }
            )
            if session.get("ok"):
                self._feel("прогресс", detail=detail[:80], cooldown_minutes=LIFE_PROGRESS_COOLDOWN)
            else:
                log.info("Автономия: картина не вышла — %s", session.get("reason"))
            self.last_plan = {}
            return result
        if tool == "projects.progress" and not int(args.get("project_id") or 0):
            log.info("Автономия: по проектам пауза — не берусь")
            result.update(
                {
                    **lifecycle,
                    "acted": False,
                    "reason": "по проектам пауза: только что трогала",
                    "plan": plan,
                }
            )
            return result
        if tool == "projects.progress":
            # Проект — это работа, а не отметка о работе: сначала читает
            # материал, потом пишет заметку об этом материале.
            target = next(
                (
                    item
                    for item in list_projects(self.conn, only_active=True)
                    if int(item.get("id") or 0) == int(args.get("project_id") or 0)
                ),
                None,
            )
            if target is None:
                result.update(
                    {
                        **lifecycle,
                        "acted": False,
                        "reason": "проект не найден",
                        "plan": plan,
                    }
                )
                return result
            session = await self._work_on_project(target)
            result.update(
                {
                    **lifecycle,
                    "acted": bool(session.get("ok")),
                    "tool": tool,
                    "plan": plan,
                    "result": session,
                    "reason": str(session.get("reason") or ""),
                }
            )
            if session.get("ok"):
                self._feel(
                    "прогресс",
                    detail=str(session.get("note") or "")[:80],
                    cooldown_minutes=LIFE_PROGRESS_COOLDOWN,
                )
            else:
                log.info("Автономия: проект не сдвинулся — %s", session.get("reason"))
            self.last_plan = {}
            return result
        tool_result = await do_activity(
            tool,
            self.gateway,
            self.conn,
            args=args,
            ctx=self._tool_ctx(),
        )
        result.update(
            {
                **lifecycle,
                "acted": True,
                "tool": tool,
                "plan": plan,
                "result": tool_result,
            }
        )
        self._remember_action(tool_result)
        # Её дела — тоже повод для чувства: двинула проект — хорошо,
        # инструмент не сработал — раздражает.
        if tool_result.get("ok"):
            if tool == "projects.progress":
                self._feel("прогресс", detail=detail[:80], cooldown_minutes=LIFE_PROGRESS_COOLDOWN)
                # Проект сдвинулся — незакрытая тема о нём закрыта.
                state = self.emotions.load(self.conn)
                if state.rumination:
                    state = self.emotions.release_rumination(
                        state, reason="проект сдвинулся", now=time.time()
                    )
                    save_state(
                        self.emotions, self.conn, state, context="проект сдвинулся"
                    )
        else:
            # Провал инструмента — факт для журнала, но не событие её жизни.
            # Раньше таймаут или 429 становились «раздражением» и оставались
            # в истории чувств, хотя к ней и к нему отношения не имеют.
            log.info("Автономия: провал %s — без эмоции", tool)
        self.last_plan = {}
        log.info("Автономия: %s (%s) -> %s", action, tool, str(tool_result)[:80])
        return result

    async def _tidy_knowledge(self) -> None:
        """Разобрать базу знаний — когда ей нечем заняться.

        Ночью это делает сон, а в досуге — она сама: раз в несколько часов
        база проверяется на актуальность и раскладывается по вкладкам.
        """
        from ..memory.knowledge import list_records, organize

        try:
            if not await run_db(list_records, self.conn, limit=1):
                return
            last = float(await get_kv_async(self.conn, "knowledge:last_tidy", "0") or 0)
            if time.time() - last < float(self.config.knowledge.tidy_every_minutes) * 60:
                return
            await set_kv_async(self.conn, "knowledge:last_tidy", str(time.time()))
            # Картинки, которые появились до CLIP, остаются без отпечатка.
            # Досчитываем понемногу здесь: это фоновая работа, а не ответ.
            from ..memory.images import embed_missing_images, remember_missing_palettes

            embedded = embed_missing_images(self.conn, limit=10)
            if embedded:
                log.info("Отпечатки старых картинок досчитаны: %d", embedded)
            # Палитра — второй признак образа (локация, стиль, предмет).
            paletted = remember_missing_palettes(self.conn, limit=10)
            if paletted:
                log.info("Палитры старых картинок досчитаны: %d", paletted)
            report = await organize(self.conn, self.router)
            if report.get("ok") and any(
                report.get(key) for key in ("updated", "moved", "deleted")
            ):
                log.info(
                    "База знаний прибрана: обновлено %d, перенесено %d, снято %d",
                    report.get("updated", 0),
                    report.get("moved", 0),
                    report.get("deleted", 0),
                )
                # Много собственных записей оказалось мусором — это стыд: она
                # писала, а вышло не то, что она думала.
                wrong = int(report.get("updated", 0) or 0) + int(report.get("deleted", 0) or 0)
                if wrong >= LIFE_TIDY_SHAME_COUNT:
                    self._feel(
                        "стыд",
                        detail=f"в базе знаний мусор: {wrong} записей",
                        cooldown_minutes=LIFE_TIDY_COOLDOWN,
                    )
        except Exception as exc:  # noqa: BLE001 - уборка не должна ломать тик
            log.info("Базу знаний прибрать не вышло: %s", exc)

    # --- свои образы ---------------------------------------------------------

    async def _maybe_portrait(self) -> dict[str, Any]:
        """Завести образ по тому, что она увидела.

        Сценарий: свежий кадр -> разбор на части (зрение) -> модель называет
        части -> образ заводится, а кусок ложится в его опоры. Если образ с
        таким именем уже есть, она его не заводит заново, а только укрепляет
        опорами.

        Отдельным шагом, а не одним из занятий: разбор кадра стоит зрения, а
        имя от модели — догадки. Поэтому здесь и лимит на сутки, и порог
        уверенности, и слова, которые именем быть не могут.
        """
        cfg = self.config.autonomy
        if not bool(getattr(cfg, "portrait_enabled", True)):
            return {"acted": False, "reason": "образы выключены"}
        for tool in ("image.parts", "image.profile_create", "image.profile_add"):
            if tool not in self.allowed:
                return {"acted": False, "reason": f"политика не даёт {tool}"}
        cooldown = float(getattr(cfg, "portrait_cooldown_minutes", 30.0) or 0)
        if not portraits.pass_allowed(self.conn, cooldown):
            return {"acted": False, "reason": "недавно разбирала кадр"}
        hints = tuple(str(word).strip() for word in (getattr(cfg, "portrait_person_hints", ()) or ()))
        frame = portraits.pick_frame(
            self.conn,
            minutes=int(getattr(cfg, "portrait_look_minutes", 20) or 20),
            hints=hints,
        )
        if frame is None:
            return {"acted": False, "reason": "свежих кадров с персонажами нет"}
        # Отметки ставятся до работы: иначе неудачный разбор повторялся бы
        # на каждом тике и съедал бы зрение.
        portraits.note_pass(self.conn)
        portraits.mark_frame(self.conn, int(frame.get("id") or 0))
        ctx = self._tool_ctx()
        split = await do_activity(
            "image.parts",
            self.gateway,
            self.conn,
            args={
                "url": str(frame.get("path") or ""),
                "question": "кто и что здесь изображено: персонажи, место, предметы",
            },
            ctx=ctx,
        )
        value = split.get("value") or {}
        if not split.get("ok") or not value.get("ok"):
            # Кадр не виноват в отказе апстрима: возвращаем его в очередь,
            # иначе он потерялся бы навсегда, а персонаж остался бы без образа.
            portraits.unmark_frame(self.conn, int(frame.get("id") or 0))
            return {
                "acted": False,
                "reason": str(value.get("reason") or split.get("reason") or "разобрать кадр не вышло"),
            }
        candidates = [
            part
            for part in (value.get("parts") or [])
            if isinstance(part, dict)
            and str(part.get("kind") or "") in portraits.PROFILE_KINDS
            and int(part.get("image_id") or 0)
        ]
        if not candidates:
            return {"acted": False, "reason": "в кадре нет ничего, из чего образ"}
        # Частей может быть много, а модель зовут один раз: лишние части
        # она бы всё равно не назвала, а лимит держит в конфиге.
        parts_max = int(getattr(cfg, "portrait_parts_max", 4) or 4)
        candidates = candidates[:parts_max]
        named = await self._name_portraits(candidates)
        if not named:
            return {"acted": False, "reason": "модель не назвала ни одной части"}
        created, strengthened = await self._save_portraits(named, candidates)
        if not created and not strengthened:
            return {"acted": False, "reason": "образов не вышло"}
        parts_text = ", ".join(created + strengthened)
        log.info("Автономия: образы — %s", parts_text)
        return {
            "acted": True,
            "created": created,
            "strengthened": strengthened,
            "reason": f"завела образы: {parts_text}",
        }

    async def _name_portraits(
        self, candidates: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Как модель назовёт части кадра."""
        from ..memory.profiles import list_profiles

        known = [
            str(profile.get("display_name") or profile.get("name") or "").strip()
            for profile in list_profiles(self.conn)
        ]
        known = [name for name in known if name]
        prompt = portraits.naming_prompt(candidates, known=known)
        try:
            data = await self.router.structured(
                "autonomy",
                [
                    {"role": "system", "content": "Отвечай по-русски, кратко, от женского лица."},
                    {"role": "user", "content": prompt},
                ],
                portraits.PORTRAIT_SCHEMA,
                {"conversation": "autonomy"},
            )
        except Exception as exc:  # noqa: BLE001 - без модели образа не будет
            log.info("Имена для образов не получились (%s): %s", type(exc).__name__, exc)
            return []
        named: list[dict[str, Any]] = []
        for raw in data.get("portraits") or []:
            if not isinstance(raw, dict):
                continue
            try:
                index = int(raw.get("index") or 0)
            except (TypeError, ValueError):
                continue
            if index < 1 or index > len(candidates):
                continue
            named.append({**raw, "index": index, "part": candidates[index - 1]})
        return named

    async def _save_portraits(
        self, named: list[dict[str, Any]], candidates: list[dict[str, Any]]
    ) -> tuple[list[str], list[str]]:
        """Завести образы и положить в них куски кадра."""
        cfg = self.config.autonomy
        min_confidence = float(getattr(cfg, "portrait_min_confidence", 0.7) or 0.0)
        stopwords = tuple(
            str(word) for word in (getattr(cfg, "portrait_name_stopwords", ()) or ())
        )
        limit = int(getattr(cfg, "portrait_creates_per_day", 2) or 0)
        ctx = self._tool_ctx()
        created: list[str] = []
        strengthened: list[str] = []
        for item in named:
            await self._save_one_portrait(
                item, ctx, min_confidence, stopwords, limit, created, strengthened
            )
        return created, strengthened

    async def _save_one_portrait(
        self,
        item: dict[str, Any],
        ctx: dict[str, Any],
        min_confidence: float,
        stopwords: tuple[str, ...],
        limit: int,
        created: list[str],
        strengthened: list[str],
    ) -> None:
        """Один образ: проверить, завести и положить в него кусок кадра."""
        if not int(item.get("worth") or 0):
            return
        try:
            confidence = float(item.get("confidence") or 0.0)
        except (TypeError, ValueError):
            confidence = 0.0
        if confidence < min_confidence:
            return
        name = str(item.get("name") or "").strip()
        if portraits.generic_name(name, stopwords):
            return
        kind = str(item.get("kind") or "").strip()
        if kind not in portraits.PROFILE_KINDS:
            kind = str((item.get("part") or {}).get("kind") or "person")
        note = str(item.get("note") or "").strip()[:400]
        part = item.get("part") or {}
        image_id = int(part.get("image_id") or 0)
        if not image_id:
            return
        existing_id = self._profile_id_by_name(name)
        if not existing_id and portraits.created_today(self.conn) >= limit:
            # Дневной лимит новых образов исчерпан. Уже заведённый образ
            # укреплять можно: это не новая запись, а его опоры.
            log.info("Автономия: дневной лимит образов исчерпан — «%s» ждёт", name)
            return
        profile = await do_activity(
            "image.profile_create",
            self.gateway,
            self.conn,
            args={"name": name, "kind": kind, "note": note},
            ctx=ctx,
        )
        value = profile.get("value") or {}
        profile_id = int(value.get("id") or 0)
        if not profile_id:
            # Образ с таким именем уже есть или имя не прошло: если
            # профиль найден, его опоры просто укрепляются.
            profile_id = self._profile_id_by_name(name)
        if not profile_id:
            return
        added = await do_activity(
            "image.profile_add",
            self.gateway,
            self.conn,
            args={"profile": str(profile_id), "image_id": image_id},
            ctx=ctx,
        )
        added_value = added.get("value") or {}
        if not added.get("ok") or not added_value.get("ok"):
            log.info(
                "Автономия: кусок не лёг в образ «%s» — %s",
                name,
                added_value.get("reason") or added.get("reason"),
            )
            return
        if value.get("ok"):
            portraits.note_created(self.conn)
            created.append(name)
        else:
            strengthened.append(name)

    def _profile_id_by_name(self, name: str) -> int:
        """Найти образ по имени: так укрепляется уже заведённый."""
        from ..memory.profiles import list_profiles

        clean = str(name or "").strip().casefold()
        if not clean:
            return 0
        for profile in list_profiles(self.conn):
            title = str(profile.get("name") or "").strip().casefold()
            shown = str(profile.get("display_name") or "").strip().casefold()
            if clean in (title, shown):
                return int(profile.get("id") or 0)
        return 0

    # --- рисование ------------------------------------------------------------

    async def _draw_picture(self, idea: str, *, mood: str = "") -> dict[str, Any]:
        """Нарисовать картину: план от модели, штрихи — на холст.

        После рисования картина сохраняется в память (чтобы она не жила
        только в перезаписываемом файле холста) и, если это разрешено,
        рассматривается: картина, которую никто не видел, — это набор
        координат.
        """
        cfg = self.config.autonomy
        if not bool(getattr(cfg, "canvas_draw_enabled", True)):
            return {"ok": False, "reason": "рисование выключено"}
        width, height = self.config.canvas_size
        plan = await painting.plan_picture(
            self.router,
            width=width,
            height=height,
            max_strokes=int(getattr(cfg, "canvas_strokes_max", 60) or 60),
            idea=idea,
            mood=mood,
        )
        if not plan.get("ok"):
            return {"ok": False, "reason": str(plan.get("reason") or "плана картины нет")}
        ctx = self._tool_ctx()
        drawn = await do_activity(
            "canvas.draw",
            self.gateway,
            self.conn,
            args={
                "strokes": plan["strokes"],
                "clear": 1 if bool(getattr(cfg, "canvas_clear_before_draw", True)) else 0,
            },
            ctx=ctx,
        )
        drawn_value = drawn.get("value") or {}
        if not drawn.get("ok") or not drawn_value.get("ok"):
            return {
                "ok": False,
                "reason": str(drawn_value.get("reason") or drawn.get("reason") or "не нарисовалось"),
            }
        saved = await do_activity(
            "canvas.save",
            self.gateway,
            self.conn,
            args={"project_id": 0, "name": str(plan.get("title") or "картина")},
            ctx=ctx,
        )
        review: dict[str, Any] = {}
        if bool(getattr(cfg, "canvas_review_after_draw", True)):
            review = await do_activity(
                "canvas.look",
                self.gateway,
                self.conn,
                args={"question": "Что получилось на холсте? Опиши коротко и честно."},
                ctx=ctx,
            )
        saved_value = saved.get("value") or {}
        return {
            "ok": True,
            "title": str(plan.get("title") or "картина"),
            "strokes": len(plan["strokes"]),
            "path": str(saved_value.get("path") or ""),
            "review": str((review.get("value") or {}).get("description") or ""),
        }

    def _load_last_action(self) -> None:
        """После перезапуска панель всё равно должна знать, чем она занималась.

        Берём из журнала: там только то, что действительно было.
        """
        row = self.conn.execute(
            "SELECT ts, target, result FROM activities WHERE kind='self' ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if row is None:
            return
        self.last_action = {
            "ts": str(row["ts"]),
            "action": ACTIVITY_WORDS.get(row["target"], row["target"]),
            "detail": describe_activity(row["target"], row["result"]),
            "target": row["target"],
        }

    def _remember_action(self, tool_result: dict[str, Any]) -> None:
        """Запомнить только то, что действительно произошло.

        Слово «чем занялась» требует факта. Поэтому берём строку из журнала
        активностей, а не план модели: иначе в панели появляется чай, который
        никто не заваривал.
        """
        if not tool_result.get("ok"):
            return
        row = self.conn.execute(
            "SELECT ts, target, result FROM activities WHERE kind='self' ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if row is None:
            return
        self.last_action = {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "action": ACTIVITY_WORDS.get(row["target"], row["target"]),
            "detail": describe_activity(row["target"], row["result"]),
            "target": row["target"],
        }

    async def _maybe_think(self, *, force: bool = False, around: bool = True) -> dict[str, Any]:
        """Помыслить про себя: записать мысль в одиночный чат.

        Это не ответ и не сообщение ему: просто её собственная мысль. Поэтому
        она идёт отдельным шагом, не мешает разговору и не требует повода.

        Частота ограничена: мысль на каждый тик превращалась бы в поток
        одинаковых записей. Но запрета «его нет рядом» больше нет: её
        внутренняя жизнь не должна зависеть от того, сидит ли он за
        компьютером. Наоборот — когда его нет, ей есть о чём подумать.
        """
        if not self.config.solo.enabled:
            return {"thought": False, "reason": "одиночный чат выключен"}
        gap = float(self.config.solo.self_think_minutes) * 60.0
        last = await get_kv_async(self.conn, SELF_THINK_KEY, "")
        if last and not force:
            try:
                since = time.time() - float(last)
            except ValueError:
                since = gap
            if since < gap:
                return {"thought": False, "reason": "недавно думала"}

        topic, context = self._think_topic()
        try:
            result = await self.solo.think(topic=topic, context=context, source="own")
        except Exception as exc:  # noqa: BLE001 - мысль не должна ронять тик
            log.info("Автономия: мысль не сложилась (%s): %s", type(exc).__name__, exc)
            return {"thought": False, "reason": "модель не ответила"}
        if not result.get("ok"):
            return {"thought": False, "reason": str(result.get("reason") or "не получилось")}
        # Мысль возвращается в обучение: её собственные выводы становятся
        # её понятиями (source="self"), а не фактами от человека.
        try:
            from ..cognition.concepts import ConceptLearner
            from ..cognition.inner_speech import digest_thought
            from ..cognition.verification import VerificationLoop

            if not result.get("learnable", True):
                # Журнал сохраняет даже слабую попытку, но эхо не должно стать
                # новым опытом и породить следующее эхо уже как её «знание».
                result["learning"] = {
                    "taught": [],
                    "learned": False,
                    "hypotheses": [],
                    "skipped": "thought_quality",
                }
            else:
                learner = ConceptLearner(self.conn)
                learned = digest_thought(
                    self.conn, learner, str(result.get("thought") or "")
                )
                # Определение, придуманное во внутренней речи, сразу становится
                # проверяемой гипотезой, а не знанием, которое ждёт следующего хода.
                verification = VerificationLoop(self.conn)
                hypotheses = verification.register(
                    learner,
                    evidence=list(result.get("basis") or []),
                    thought_id=int(result.get("id") or 0),
                )
                if not learned["taught"]:
                    statement = verification.register_statement(
                        subject=str(topic or result.get("topic") or "без темы"),
                        statement=str(result.get("thought") or ""),
                        confidence=float(result.get("confidence") or 0.5),
                        evidence=list(result.get("basis") or []),
                        inquiry=str(result.get("question") or ""),
                        thought_id=int(result.get("id") or 0),
                    )
                    if statement is not None:
                        hypotheses.append(statement)
                result["learning"] = {**learned, "hypotheses": hypotheses}
        except Exception as exc:  # noqa: BLE001 - мысль не должна ломать тик
            log.debug("автономия: не переварила мысль: %s", exc)
        self._mark_inner_reflection(result)
        await set_kv_async(self.conn, SELF_THINK_KEY, str(time.time()))
        log.info("Автономия: подумала про себя — %s", str(result.get("thought", ""))[:120])
        return {"thought": True, **result}

    def _mark_inner_reflection(self, result: dict[str, Any]) -> None:
        """Не дать одной отклонённой догадке стать бесконечным циклом."""
        active_topic = getattr(self, "_active_inner_topic", None)
        if (
            active_topic is None
            or active_topic.source != "verification"
            or not result.get("learnable", True)
        ):
            return
        try:
            from ..cognition.verification import VerificationLoop

            VerificationLoop(self.conn).mark_reflected(active_topic.reference)
        except Exception as exc:  # noqa: BLE001 - отметка не должна ломать тик
            log.debug("автономия: не отметила переосмысление: %s", exc)

    def _think_topic(self) -> tuple[str, str]:
        """О чём ей думать и что она об этом знает.

        Тема пустая: выбирает она сама. А вот знание о её мире — её проекты,
        её заметки, её дела и её прошлая мысль. Раньше здесь был только его
        компьютер, и каждая мысль выходила «о нём».
        """
        from ..autonomy.projects import list_projects
        from ..memory.knowledge import list_records

        self._active_inner_topic = None
        parts: list[str] = []
        # Сначала её мир: проекты, заметки, дела. То, что он делает, — фон в
        # конце: пока оно было первым, каждая мысль сводилась к нему.
        projects = list_projects(self.conn, only_active=True)[:5]
        if projects:
            parts.append(
                "Твои проекты: "
                + "; ".join(
                    f"«{item['title']}» ({item.get('goal') or 'цель не названа'})"
                    for item in projects
                )
            )
        try:
            records = list_records(self.conn, limit=6)
        except Exception:  # noqa: BLE001 - база знаний не должна ломать мысль
            records = []
        if records:
            parts.append(
                "Что ты подметила и записала: " + "; ".join(str(item["title"]) for item in records)
            )
        activity = describe_activity(
            str(self.last_action.get("target") or ""), str(self.last_action.get("detail") or "")
        )
        if activity:
            parts.append(f"Чем ты занималась последней: {activity}")
        try:
            machine = sensors.snapshot(
                self.config.tool_policy.get("machine_observation")
            ).get("summary")
        except Exception:  # noqa: BLE001 - сенсор не должен ломать мысль
            machine = ""
        if machine:
            parts.append(f"На его компьютере: {machine}")
        last = last_thought(self.conn)
        if last:
            parts.append(f"Ты уже думала: {str(last.get('text') or '')[:200]}")
        # Её собственная тема: то, что её тянет узнать, понятие без смысла
        # или недавнее действие с плохим исходом. Ничего не навязываем:
        # если такой темы нет, думать не о чем.
        try:
            from ..cognition.concepts import ConceptLearner
            from ..cognition.core import CognitiveCore
            from ..cognition.inner_speech import choose_topic

            learner = ConceptLearner(self.conn)
            inner = choose_topic(
                self.conn,
                core=CognitiveCore(self.config.cognition),
                learner=learner,
            )
            if inner is not None:
                self._active_inner_topic = inner
                parts.insert(0, inner.context)
                return inner.topic, "; ".join(parts)
            learned = learner.summary()
            if learned:
                parts.append(learned)
        except Exception as exc:  # noqa: BLE001 - её опыт не должен ломать мысль
            log.debug("автономия: не выбрала тему из опыта: %s", exc)
        return "", "; ".join(parts)

    async def _maybe_write_first(self, *, force: bool = False, around: bool = True) -> dict[str, Any]:
        """Попытка написать первой по делу. Правила живут в инициативе.

        Ограничений по частоте у инициативы нет, поэтому единственный предел —
        бюджет часа: он общий со всеми её делами, и инициатива его тратит.
        """
        if self.initiator is None:
            return {"wrote": False}
        if not force and self.budget_left() <= 0:
            return {"wrote": False, "reason": "бюджет часа исчерпан"}
        channel, chat_id = self._initiative_target()
        try:
            result = await self.initiator.write(channel=channel, chat_id=chat_id, around=around)
        except Exception as exc:  # noqa: BLE001 - тик не должен падать из-за реплики
            log.warning("Инициатива упала: %s", exc)
            return {"wrote": False, "reason": "ошибка инициативы"}
        await self._deliver_initiative(result, channel, chat_id)
        return result

    def _initiative_target(self) -> tuple[str, str]:
        """Куда ей писать первой: по умолчанию веб, но канал может подменить."""
        if self.initiative_target is not None:
            try:
                target = self.initiative_target()
            except Exception as exc:  # noqa: BLE001 - канал не должен ломать тик
                log.warning("Не удалось выбрать канал для инициативы: %s", exc)
                target = None
            if target:
                return target
        return "web", "local"

    async def _deliver_initiative(
        self, result: dict[str, Any], channel: str, chat_id: str
    ) -> None:
        """Реплика записана в память — но «написала первой» значит, что её увидели.

        В Discord её нужно ещё и отправить.
        """
        if result.get("wrote") and channel == "discord" and self.deliver is not None:
            delivered = await self.deliver(chat_id, str(result.get("text") or ""))
            result["delivered"] = delivered
            if not delivered:
                log.info("Инициативная реплика в Discord не доставлена")

    # --- внимание к нему -----------------------------------------------------

    async def _sample_notice(self, around: bool = True) -> list[str]:
        """Взгляд на его компьютер: что изменилось с прошлого раза."""
        if not self.config.autonomy.notice_enabled:
            return []
        try:
            notes = self.noticer.sample()
        except Exception as exc:  # noqa: BLE001 - сенсоры не должны ронять тик
            log.warning("Не удалось посмотреть на компьютер: %s", exc)
            notes = []
        # Взгляд на экран: только если картинка изменилась. Модель зовётся
        # редко, поэтому лишний кадр ей не показываем. А если он отошёл —
        # смотреть не на что: экран и так стоит.
        if not around:
            return notes
        try:
            look = await self.watcher.look()
        except Exception as exc:  # noqa: BLE001 - взгляд не должен ронять тик
            log.info("Взгляд на экран не получился: %s", exc)
            look = {"ok": False}
        if look.get("ok"):
            note = f"увидела в окне «{look.get('window') or ''}»: {look.get('text')}"
            self.noticer.record(note, kind=WATCH_KIND)
            notes = [*notes, note]
            log.info("Она посмотрела на экран: %s", note[:140])
            self._log_vision_attempts(look)
        return notes

    async def _notice(self, around: bool = True) -> dict[str, Any]:
        """Она увидела что-то новое и решает: запомнить, сказать, сделать или молчать."""
        if not self.config.autonomy.notice_enabled:
            return {"acted": False, "reason": "выключено"}
        notes = self.noticer.pending()
        if not notes:
            return {"acted": False, "reason": "нечего нового"}

        decision = await self.noticer.decide(notes)
        reaction = str(decision.get("reaction") or "промолчать").strip().lower()
        # Увиденное разобрано: дальше она на это не смотрит, даже если решила молчать.
        self.noticer.mark_seen(self.noticer.latest_id())
        seen = "; ".join(note["text"] for note in notes)

        if reaction == "запомнить":
            return self._notice_remember(decision, notes, seen)
        if reaction == "сказать":
            return await self._notice_speak(decision, seen, around=around)
        if reaction == "сделать":
            return await self._notice_act(decision, seen)
        return {"acted": False, "kind": "промолчать", "reason": "промолчала"}

    def _notice_remember(
        self, decision: dict[str, Any], notes: list[dict[str, Any]], seen: str
    ) -> dict[str, Any]:
        """Запомнить увиденное."""
        # Откуда она это узнала: прочитала на экране или решила сама.
        # Разница всплывёт в разговоре: «я видела» вместо «он сказал».
        source = (
            "screen" if any(note.get("kind") == WATCH_KIND for note in notes) else "self"
        )
        saved = self.noticer.remember(str(decision.get("fact") or ""), source=source)
        if not saved.get("ok"):
            return {
                "acted": False,
                "kind": "запомнить",
                "reason": str(saved.get("reason") or "не запомнила"),
            }
        log.info("Она запомнила: %s (%s)", saved["text"], seen)
        return {
            "acted": True,
            "kind": "запомнить",
            "reason": saved["text"],
            "fact_id": saved["fact_id"],
        }

    async def _notice_speak(
        self, decision: dict[str, Any], seen: str, *, around: bool
    ) -> dict[str, Any]:
        """Сказать ему про увиденное."""
        text = str(decision.get("message") or "").strip()
        if not text:
            return {"acted": False, "kind": "сказать", "reason": "нечего сказать"}
        if not around:
            # Его нет рядом: говорить в пустоту — не «жизнь». Увиденное
            # разобрано и без этого.
            return {"acted": False, "kind": "промолчать", "reason": "он отошёл"}
        if self.initiator is None:
            return {"acted": False, "kind": "сказать", "reason": "нечем писать"}
        channel, chat_id = self._initiative_target()
        result = await self.initiator.speak(
            f"увидела: {seen}", text, channel=channel, chat_id=chat_id, around=around
        )
        if not result.get("wrote"):
            return {
                "acted": False,
                "kind": "сказать",
                "reason": str(result.get("reason") or "не написала"),
            }
        await self._deliver_initiative(result, channel, chat_id)
        log.info("Она сказала про увиденное: %s", seen)
        return {
            "acted": True,
            "kind": "сказать",
            "reason": seen,
            "text": result.get("text", ""),
        }

    async def _notice_act(self, decision: dict[str, Any], seen: str) -> dict[str, Any]:
        """Сделать что-то по увиденному."""
        action = str(decision.get("action") or "").strip().lower()
        detail = str(decision.get("detail") or "")[:PLAN_DETAIL_LIMIT]
        tool = ACTION_TO_TOOL.get(action, "")
        if not tool or tool not in self.allowed:
            return {"acted": False, "kind": "сделать", "reason": "не поняла, что делать"}
        args = self._args_for(tool, detail)
        if tool == "projects.progress":
            # Даже по инициативе проект двигается через сессию:
            # сначала материал, потом заметка.
            target = next(
                (
                    item
                    for item in list_projects(self.conn, only_active=True)
                    if int(item.get("id") or 0) == int(args.get("project_id") or 0)
                ),
                None,
            )
            if target is None:
                return {
                    "acted": False,
                    "kind": "сделать",
                    "reason": "проект не найден",
                }
            session = await self._work_on_project(target)
            return {
                "acted": bool(session.get("ok")),
                "kind": "сделать",
                "reason": str(session.get("reason") or seen),
                "tool": tool,
                "result": session,
            }
        tool_result = await do_activity(
            tool,
            self.gateway,
            self.conn,
            args=args,
            ctx=self._tool_ctx(),
        )
        self._remember_action(tool_result)
        return {
            "acted": bool(tool_result.get("ok")),
            "kind": "сделать",
            "reason": seen,
            "tool": tool,
            "result": tool_result,
        }

    async def _maybe_dream(self) -> None:
        """Раз в сутки, в своё время, она собирает день в сводку."""
        if self.dreamer is None:
            return
        try:
            target = datetime.strptime(
                str(self.config.memory.daily_summary_at), "%H:%M"
            ).time()
        except ValueError:
            return
        now = datetime.now().time()
        if now < target:
            return
        already = await fetch_one_async(
            self.conn, "SELECT 1 FROM episodes WHERE day = ?", (datetime.now().date().isoformat(),)
        )
        if already:
            return
        await self.dreamer.run_once()

    def _args_for(
        self, tool: str, detail: str, project_id: int = 0, next_step: str = ""
    ) -> dict[str, Any]:
        """Аргументы для выбранного действия. Тема интереса — из её планов, не из выдумок."""
        static = _STATIC_TOOL_ARGS.get(tool)
        if static is not None:
            return dict(static)
        if tool == "web.find_books":
            return {"query": detail.strip() or random.choice(READ_TOPICS), "limit": 3}
        if tool == "browser.open":
            # Адрес из её плана — если она его назвала. Иначе она открывает
            # одну из своих страниц (список в конфиге).
            address = detail.strip()
            return {"url": address} if address.startswith(("http://", "https://")) else {}
        if tool == "discord.open_chat":
            # Имя беседы — из её плана, если она его назвала.
            return {"chat": detail.strip()}
        if tool == "discord.read_channel":
            # Название канала — из её плана, если она его назвала.
            return {"channel": detail.strip(), "limit": 15}
        if tool == "screen.watch":
            # Следить за экраном она может и сама: «следить_за_экраном» —
            # её собственное желание посмотреть, чем он занят.
            stopped = "выкл" in detail.lower() or "стоп" in detail.lower()
            return {"state": "выключить" if stopped else "включить"}
        if tool == "canvas.look":
            # Вопрос — из её плана: что именно она хочет разглядеть на холсте.
            return {"question": detail.strip() or "Что сейчас на холсте?"}
        if tool == "image.parts":
            return self._args_image_parts()
        if tool == "projects.progress":
            return self._args_project_progress(detail, project_id, next_step)
        return {}

    def _args_image_parts(self) -> dict[str, Any]:
        """Разбирать можно только то, что она видела: самый свежий кадр из памяти."""
        frames = portraits.fresh_frames(
            self.conn,
            minutes=int(getattr(self.config.autonomy, "portrait_look_minutes", 20) or 20),
        )
        if not frames:
            return {}
        return {
            "url": str(frames[0].get("path") or ""),
            "question": "кто и что здесь изображено: персонажи, место, предметы",
        }

    def _args_project_progress(
        self, detail: str, project_id: int, next_step: str
    ) -> dict[str, Any]:
        """Проект для работы: тот, что назвал долг, или выбранный ею самой."""
        # Если долг назвал конкретный проект, работаем именно с ним:
        # иначе заметка расскажет об одном, а шаг будет сделан в другом.
        target = None
        if project_id:
            target = next(
                (
                    item
                    for item in list_projects(self.conn, only_active=True)
                    if int(item.get("id") or 0) == project_id
                ),
                None,
            )
        if target is None:
            # Без долга она выбирает сама — но не тот проект, к которому
            # только что подступалась: иначе получается круг.
            target = projects.choose_project(
                self.conn,
                cooldown_minutes=float(self.config.autonomy.project_work_cooldown_minutes),
            )
        if target is None:
            # Все проекты недавно тронуты: это не работа, а отметка о
            # присутствии. Пусть займётся чем-то другим.
            return {}
        note = detail.strip() or f"поработала над «{(target or {}).get('title', 'своим')}»"
        return {
            "project_id": (target or {}).get("id", 0),
            "note": note,
            "next_step": next_step.strip(),
        }


def _material_of(read: dict[str, Any]) -> dict[str, Any]:
    """Разобрать результат чтения на заголовок и текст материала."""
    if not isinstance(read, dict) or not read.get("ok"):
        return {
            "ok": False,
            "reason": str((read or {}).get("reason") or "не прочиталось"),
        }
    value = read.get("value") if isinstance(read.get("value"), dict) else {}
    title = str(value.get("title") or value.get("url") or "").strip()
    text = str(value.get("text") or "").strip()
    parts: list[str] = []
    for item in list(value.get("items") or []):
        if isinstance(item, str):
            parts.append(item)
        elif isinstance(item, dict):
            head = str(item.get("title") or "").strip()
            body = str(item.get("text") or "").strip()
            parts.append(f"{head}\n{body}".strip())
    if not text and parts:
        text = "\n".join(parts)
    if not text.strip():
        return {"ok": False, "reason": "страница оказалась пустой"}
    if not title:
        title = (parts[0].splitlines() or [""])[0][:120]
    return {"ok": True, "label": title[:200], "text": text}


def _grounded(note: str, material: dict[str, Any], config: Any) -> bool:
    """Заметка привязана к материалу: есть ли общее значащее слово.

    Без этой проверки модель писала «прочитала и сравнила» — отчёт о
    действии, в котором нет ни слова о том, что именно она читала.
    """
    need = int(getattr(config.autonomy, "project_note_ground_words", 1))
    min_len = int(getattr(config.autonomy, "project_note_ground_min_len", 6))
    source = f"{material.get('label') or ''} {material.get('text') or ''}"
    return projects.grounded(note, source, need=need, min_len=min_len)


def _tool_to_action(tool: str) -> str:
    for action, name in ACTION_TO_TOOL.items():
        if name == tool:
            return action
    return "ничего"


def _hours_since_utc(value: Any) -> float | None:
    """Сколько часов назад была отметка времени, записанная в базе (в базе — UTC)."""
    if not value:
        return None
    try:
        when = datetime.strptime(str(value)[:19], "%Y-%m-%d %H:%M:%S").replace(
            tzinfo=UTC
        )
    except ValueError:
        return None
    return (datetime.now(UTC) - when).total_seconds() / 3600


__all__ = ["AutonomyLoop", "DECISION_SCHEMA"]