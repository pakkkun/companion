"""Веб-приложение: чат со стримом и панель всех показателей.

Панель показывает то, ради чего проект и делается: что она помнит (глобально и сейчас),
какие у неё эмоции и почему, чем она занималась, что видит на компьютере, какие
инструменты есть и что она просила подтвердить.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sqlite3
import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    Response,
    StreamingResponse,
)
from pydantic import BaseModel, Field

from ..autonomy.activities import notes_updated_at, recent_notes
from ..autonomy.initiative import Initiator
from ..autonomy.loop import AutonomyLoop
from ..autonomy.projects import list_projects
from ..autonomy.sleep import SleepController
from ..browser import PageReader, TabManager
from ..channels import attachments as attachment_files
from ..config import AppConfig, load_config, load_env
from ..core.bus import DialogueStream
from ..core.failures import is_technical_failure
from ..core.persona import persona_summary
from ..core.session import SessionRegistry
from ..db.db import connect, fetch_all_async, fetch_one_async, init_db, run_db, set_kv
from ..dialogue import Dialogue
from ..llm.probe import aliases_to_probe, run_probes
from ..llm.router import Router
from ..logging_setup import tail_lines
from ..machine import sensors
from ..memory import store
from ..memory.disk import disk_usage
from ..memory.dream import Dreamer
from ..service import (
    EXIT_RESTART,
    EXIT_STOP,
    exit_mode,
    request_exit,
    shutdown_all,
)
from ..solo import recent_thoughts
from ..tools.builtin import register_all
from ..tools.gateway import ToolGateway
from ..tools.registry import Registry
from ..version import __version__

# Время старта сервиса — для индикатора онлайн/офлайн и uptime на панели.
SERVICE_STARTED_AT = time.time()

log = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"

# Панель после обновления не должна остаться на старой версии из кэша браузера.
_NO_CACHE = {"Cache-Control": "no-cache, must-revalidate"}


def _panel_version() -> str:
    """Отпечаток файлов панели: меняется вместе с ними.
    Ссылка на скрипт с этим отпечатком заставляет браузер взять новую версию
    даже тогда, когда старая лежит в кэше.
    """
    stamp = 0
    names = ["index.html", "style.css"]
    names += sorted(path.name for path in STATIC_DIR.glob("*.js"))
    for name in names:
        try:
            stamp = max(stamp, int((STATIC_DIR / name).stat().st_mtime))
        except OSError:
            continue
    return str(stamp)


async def _panel_version_async() -> str:
    """Отпечаток панели: чтение файлов — вне цикла событий."""
    return await asyncio.to_thread(_panel_version)


class _PageCache:
    """Кэш HTML-страниц панели.

    Страницы открывают часто, а меняют редко: читать файл с диска на каждый
    запрос — лишняя работа. Кэш помнит текст и время изменения файла: файл
    перечитывается только тогда, когда он действительно изменился.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pages: dict[str, tuple[float, str]] = {}

    def read(self, path: Path) -> str:
        """Текст страницы. Читается с диска, только если файл изменился."""
        key = str(path)
        try:
            mtime = path.stat().st_mtime
        except OSError:
            mtime = 0.0
        with self._lock:
            cached = self._pages.get(key)
            if cached is not None and cached[0] == mtime:
                return cached[1]
        text = path.read_text(encoding="utf-8")
        with self._lock:
            self._pages[key] = (mtime, text)
        return text


# Кэш страниц один на сервис: файлы статики общие для всех запросов.
_PAGES = _PageCache()


async def _file_ready(path: Path) -> bool:
    """Есть ли такой файл. Проверка диска — тоже блокирующий вызов."""
    return await asyncio.to_thread(path.exists) and await asyncio.to_thread(path.is_file)


def _canvas_saved(cfg: AppConfig) -> str:
    """Штрихи последнего рисунка — в страницу, чтобы холст переживал перезагрузку.

    JSON вставляется внутрь <script>, поэтому «<» и «>» экранируются: иначе
    значение вида «#</script><script>…» закрыло бы тег и выполнился бы чужой
    код — в той же вкладке, где лежит сессия Discord.
    """
    path = cfg.root / "data" / "her" / "canvas.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return "null"
    if not isinstance(data, dict):
        return "null"
    return (
        json.dumps(data, ensure_ascii=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )


def _her_escape(text: str) -> str:
    """Текст в HTML: всё, что пришло из базы, — данные, а не разметка."""
    import html

    return html.escape(str(text or ""))


def _her_list(items: list[str], empty: str) -> str:
    if not items:
        return f'<p class="empty">{_her_escape(empty)}</p>'
    return "<ul>" + "".join(f"<li>{item}</li>" for item in items) + "</ul>"


def _her_activity(conn: sqlite3.Connection) -> str:
    """Чем она занималась последней — по журналу её собственных действий."""
    rows = store.list_activities(conn, limit=4, kind="self")
    items = [
        _her_escape(str(row["result"] or "")[:220])
        for row in rows
        if str(row["result"] or "").strip()
    ]
    return _her_list(items, "Пока ничего: она ещё не начинала.")


def _her_projects(conn: sqlite3.Connection) -> str:
    """Её проекты: что она ведёт сама."""
    items = [
        f"{_her_escape(str(project.get('title') or ''))} — "
        f"{_her_escape(str(project.get('goal') or ''))}"
        for project in list_projects(conn, only_active=True)
    ]
    return _her_list(items, "Проектов пока нет.")


def _her_knowledge(conn: sqlite3.Connection) -> str:
    """Свежие записи её базы знаний."""
    rows = conn.execute("SELECT title, ts FROM knowledge ORDER BY id DESC LIMIT 6").fetchall()
    items = [_her_escape(str(row["title"] or "")) for row in rows if str(row["title"] or "")]
    return _her_list(items, "Записей пока нет.")


# Путь к картинке в истории реплики: «… (файл: data/attachments/x.png)».
# Это не разметка, а служебная пометка, которую писала старая версия чата.
_IMAGE_FILE_RE = re.compile(r"\(файл:\s*([^)]+)\)")


def _image_paths(text: str | None) -> list[str]:
    """Пути картинок, приложенных к реплике."""
    return [match.strip() for match in _IMAGE_FILE_RE.findall(str(text or "")) if match.strip()]


def _watch_payload(cfg: AppConfig, autonomy: Any) -> dict[str, Any]:
    """Состояние виджета слежения за экраном.

    Виджет не должен обещать кнопку, которая ничего не сделает: если снимки
    запрещены политикой или режим выключен в конфиге, он честно говорит об
    этом и не притворяется, что слежение доступно.
    """
    watcher = getattr(autonomy, "watcher", None)
    if watcher is None:
        return {
            "available": False,
            "on": False,
            "until": 0.0,
            "window": "",
            "reason": "слежение не запущено",
        }
    try:
        mode = watcher.mode()
    except Exception as exc:  # noqa: BLE001 - статус не должен ронять панель
        log.warning("Слежение: не удалось прочитать режим: %s", exc)
        return {
            "available": False,
            "on": False,
            "until": 0.0,
            "window": "",
            "reason": "не удалось проверить режим слежения",
        }
    watch_enabled = bool(getattr(cfg.vision, "watch_enabled", True))
    live_enabled = bool(getattr(cfg.vision, "live_enabled", True))
    allowed = False
    try:
        allowed = bool(watcher.enabled())
    except Exception:  # noqa: BLE001 - статус не должен ронять панель
        allowed = False
    reason = ""
    if not watch_enabled:
        reason = "взгляд на экран выключен в конфиге"
    elif not live_enabled:
        reason = "режим слежения выключен в конфиге"
    elif not allowed:
        reason = "снимки экрана запрещены политикой"
    return {
        "available": bool(watch_enabled and live_enabled and allowed),
        "on": bool(mode.get("on")),
        "until": float(mode.get("until") or 0.0),
        "window": str(mode.get("window") or ""),
        "reason": reason,
    }


class PictureRequest(BaseModel):
    """Картинка, уже сохранённая веб-чатом.

    Путь проверяется заново: клиент не должен получить доступ к произвольному
    файлу на диске, даже если он прислал красивую строку в JSON.
    """

    path: str
    filename: str = ""
    note: str = ""
    mark: str = ""
    description: str = ""


class ChatRequest(BaseModel):
    text: str = ""
    channel: str = "web"
    chat_id: str = "local"
    pictures: list[PictureRequest] = Field(default_factory=list)


class WatchRequest(BaseModel):
    """Кнопка слежения за экраном."""

    on: bool = True
    minutes: float | None = None
    window: str = ""


class FactRequest(BaseModel):
    text: str
    subject: str = "user"
    importance: float = 0.6


class PinRequest(BaseModel):
    """Закрепить факт (или снять закрепление)."""

    pinned: bool = True


class FactEditRequest(BaseModel):
    """Править факт руками: текст, важность, закрепление.

    None — поле не трогать. Пустой текст сервер не примет: факт без текста
    в памяти не нужен.
    """

    text: str | None = None
    importance: float | None = None
    pinned: bool | None = None


class ImageImportanceRequest(BaseModel):
    """Изменить важность картинки или закрепить её."""

    importance: float | None = None
    pinned: bool | None = None


class ProjectPlanRequest(BaseModel):
    """Следующий шаг проекта: её план, а не отчёт о сделанном."""

    next_step: str = ""


def _clip_status() -> dict[str, Any]:
    """Состояние CLIP: держит ли он память прямо сейчас.

    Модель тяжёлая, и её выгружают при простое. Если картинки не узнаются,
    первым делом смотрят сюда: выгруженная модель молча не работает.
    """
    try:
        from ..memory import clip

        return {
            "available": clip.available(),
            "loaded": clip.loaded(),
            "idle_seconds": round(clip.idle_seconds()),
        }
    except Exception as exc:  # noqa: BLE001 - диагностика не должна падать
        return {"available": False, "loaded": False, "error": type(exc).__name__}


def _ocr_status() -> dict[str, Any]:
    """Состояние движка OCR: есть ли он на машине и поднят ли сейчас."""
    try:
        from ..machine import screen

        return screen.ocr_status()
    except Exception as exc:  # noqa: BLE001 - диагностика не должна падать
        return {"available": False, "started": False, "ready": False, "error": type(exc).__name__}


def _budget_spent(router: Router, cfg: AppConfig) -> dict[str, Any]:
    """Сколько попыток каждой роли ушло за час и за сутки.

    Считаются попытки, а не удачные ответы: неудачный запрос тоже съел квоту
    провайдера. Счётчики хранятся в БД, поэтому перезапуск их не обнуляет.
    """
    budgets = cfg.models.get("budgets") or {}
    per_hour = budgets.get("per_hour") or {}
    per_day = budgets.get("per_day") or {}
    out: dict[str, Any] = {}
    try:
        router.usage.reset_if_needed()
    except Exception:  # noqa: BLE001 - счётчики не должны ломать панель
        return out
    for role in sorted(set(per_hour) | set(per_day)):
        out[role] = {
            "hour": router.usage.hourly(role),
            "hour_limit": per_hour.get(role),
            "day": router.usage.daily(role),
            "day_limit": per_day.get(role),
        }
    return out


class ProfileRequest(BaseModel):
    key: str
    value: str


class CharacterProfileRequest(BaseModel):
    """Создать образ: имя (можно пустым), вид и заметка."""

    name: str = ""
    kind: str = "person"
    note: str = ""


class ProfileUpdateRequest(BaseModel):
    """Изменить образ: имя, вид или заметка. Пустое имя — безымянный."""

    name: str | None = None
    kind: str | None = None
    note: str | None = None


class ProfileReferencesRequest(BaseModel):
    """Задать набор опор образа целиком."""

    image_ids: list[int] = []


class ProfileReferenceRequest(BaseModel):
    """Добавить картинку в опоры образа."""

    image_id: int


class ProfileCheckRequest(BaseModel):
    """Проверить картинку: чей это образ."""

    image_id: int
    profile: str = ""


class DiscordSendRequest(BaseModel):
    """Проверка доставки: короткое сообщение прямо в Discord."""

    chat_id: str = ""
    text: str = "Проверка связи. Это Зера, я тут."


async def _start_discord(
    cfg: AppConfig,
    dialogue: Dialogue,
    gateway: ToolGateway,
    lifecycle: SleepController,
) -> Any:
    """Поднимает канал Discord, если он включён.

    Токен читается только из переменной окружения: в коде, конфиге и логах его
    нет. И он необязателен: канал живёт на окне браузера, а токен нужен только
    шлюзу и «печатает…».
    """
    channel_cfg = cfg.channel("discord")
    if not channel_cfg.enabled:
        return None
    token = ""
    if channel_cfg.use_token:
        token = os.environ.get(channel_cfg.token_env or "DISCORD_USER_TOKEN", "").strip()
    # Токен для чтения: Discord не считает чтение спамом, а с ним видно новое
    # во всех личных беседах сразу, а не только в открытой вкладке.
    read_token = ""
    if channel_cfg.use_token_for_reads:
        read_token = os.environ.get(
            channel_cfg.token_env or "DISCORD_USER_TOKEN", ""
        ).strip()
    browser = None
    if channel_cfg.browser.enabled:
        from ..channels.discord_browser import DiscordBrowser

        browser = DiscordBrowser(
            profile_dir=Path(channel_cfg.browser.profile_dir),
            executable_path=channel_cfg.browser.executable_path or None,
            headless=channel_cfg.browser.headless,
            typing_delay_ms=channel_cfg.browser.typing_delay_ms,
            typing_speed_factor=channel_cfg.browser.typing_speed_factor,
            typing_jitter=channel_cfg.browser.typing_jitter,
            word_pause_ms=channel_cfg.browser.word_pause_ms,
            message_pause_seconds=channel_cfg.browser.message_pause_seconds,
        )
    if not token and browser is None:
        log.info("Discord: канал включён, но токен не найден (%s)", channel_cfg.token_env)
        return None

    from ..channels.discord import DiscordCompanion

    bot = DiscordCompanion(
        cfg,
        dialogue,
        token,
        tools=gateway,
        lifecycle=lifecycle,
        allowed_user_ids=channel_cfg.allowed_user_ids,
        allowed_user_names=channel_cfg.allowed_user_names,
        self_name=channel_cfg.self_name,
        browser=browser,
        read_token=read_token,
    )
    await bot.start()
    return bot


def _discord_info(bot: Any) -> dict[str, Any]:
    """Что панели знать о Discord-канале: есть ли беседа и не заблокирован ли он."""
    if bot is None:
        return {"available": False, "chat_id": "", "channel_id": "", "restricted": False}
    return bot.status()


async def _discord_info_full(bot: Any) -> dict[str, Any]:
    """То же, но с состоянием окна браузера: видно, где он сейчас."""
    info = _discord_info(bot)
    if bot is not None and bot.browser is not None:
        info["browser"] = await bot.browser.describe()
    return info


def _models_view(cfg: AppConfig, router: Router) -> dict[str, Any]:
    """Кто в какой роли отвечает и кто отвечал последним.

    Панель показывает это рядом с репликой и в настройках: видно не «модель
    вообще», а конкретную модель, которая сказала конкретные слова.
    """
    roles: dict[str, Any] = {}
    for role, spec in cfg.role_models().items():
        roles[role] = {
            "primary": spec.get("primary"),
            "fallbacks": list(spec.get("fallbacks") or []),
            "last": router.alias_for(role),
        }
    return {"roles": roles, "recent": router.recent_calls(12)}


async def _probe_loop(conn: sqlite3.Connection, router: Router) -> None:
    """Прогонять пробы моделей дважды в сутки — интервал из models.yaml.

    Модель, провалившая пробу, отстраняется только до следующей проверки:
    вердикт живёт probe.ttl_days, после чего роутер снова пробует её на
    прежнем месте в цепочке. Так переименование модели или временный сбой
    не отнимают у неё место навсегда.
    """
    cfg = router.config
    probe_cfg = cfg.models.get("probe") or {}
    interval = max(3600.0, float(probe_cfg.get("interval_hours", 12) or 12) * 3600.0)
    aliases = aliases_to_probe(cfg)
    if not aliases:
        return
    # Первая проверка — не в ту же секунду, что старт: сервис только поднялся,
    # и человек скорее всего сразу к ней обращается.
    await asyncio.sleep(float(probe_cfg.get("first_delay_seconds", 180) or 180))
    while True:
        try:
            due = True
            row = await fetch_one_async(conn, "SELECT MAX(probed_at) AS ts FROM model_probe")
            last = str(row["ts"]) if row and row["ts"] else ""
            if last:
                try:
                    probed = datetime.fromisoformat(last.replace("Z", "+00:00"))
                    if probed.tzinfo is None:
                        probed = probed.replace(tzinfo=UTC)
                    due = (datetime.now(UTC) - probed).total_seconds() >= interval
                except ValueError:
                    due = True
            if due:
                log.info("Пробы моделей: проверяю %d моделей", len(aliases))
                await run_probes(cfg, conn, aliases, router=router)
                # Свежие вердикты — сразу в работу: иначе роутер держит старые
                # до перезапуска сервиса.
                router.load_probes(conn)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - пробы не должны ронять сервис
            log.warning("Пробы моделей не удались: %s", exc)
        await asyncio.sleep(600)



def _normalize_chat_id(channel: str, chat_id: str) -> str:
    """Один вид идентификатора беседы — иначе переписка выглядит пустой.

    Внутри канала Discord беседа называется «discord:<id>», а панель
    присылает голый id. Если это не привести к одному виду, панель
    покажет пустую беседу, хотя сообщения лежат в базе.
    """
    if channel != "discord" or not chat_id:
        return chat_id
    raw = chat_id.split(":", 1)[-1]
    return f"discord:{raw}"


async def _pictures_for_turn(items: list[PictureRequest]) -> dict[str, Any] | None:
    """Собрать картинки из запроса: только файлы из разрешённых папок.

    В модель уходит первая картинка (её она видит глазами), а в историю —
    описания всех: иначе при загрузке нескольких файлов часть просто
    исчезнет из разговора.
    """
    pictures: list[dict[str, Any]] = []
    for item in items:
        saved = await asyncio.to_thread(attachment_files.read_saved_image, item.path)
        if saved is None:
            log.info("Веб-картинка пропущена: путь вне разрешённых папок")
            continue
        data, kind = saved
        label = item.filename or Path(item.path).name or "картинка"
        note = item.note.strip()
        mark = item.mark.strip()
        if not note:
            note = f"[картинка {label}: не разглядела] (файл: {item.path})"
        if not mark:
            mark = f"[картинка {label}]"
        pictures.append(
            {
                "note": note,
                "mark": mark,
                "data": data,
                "path": item.path,
                "label": label,
                "mime": kind,
                "description": item.description.strip(),
            }
        )
    return attachment_files.as_picture(pictures)


def _human_uptime(seconds: float) -> str:
    """Uptime в человеческом виде: «2 ч 15 мин»."""
    total = int(seconds)
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    parts = []
    if hours:
        parts.append(f"{hours} ч")
    if minutes:
        parts.append(f"{minutes} мин")
    if not parts or secs:
        parts.append(f"{secs} сек")
    return " ".join(parts)


def _backfill_memory_at_start(cfg: AppConfig, conn: sqlite3.Connection) -> None:
    """Досчитать то, чего ещё нет: палитры картинок и смысловой индекс.

    Считается быстро и без CLIP, поэтому досчёт идёт сразу, а не ждёт
    фоновой уборки.
    """
    try:
        from ..memory.images import remember_missing_palettes

        counted = remember_missing_palettes(
            conn, limit=cfg.memory.image_palette_backfill_limit
        )
        if counted:
            log.info("Палитры старых картинок досчитаны при старте: %d", counted)
    except Exception as exc:  # noqa: BLE001 - гамма не должна мешать старту
        log.info("Палитры при старте не досчитались: %s", exc)

    try:
        from ..memory.semantics import ensure_index

        report = ensure_index(conn)
        if report.get("indexed"):
            log.info(
                "Смысловой индекс памяти: досчитано %d записей", report["indexed"]
            )
    except Exception as exc:  # noqa: BLE001 - индекс не должен мешать старту
        log.info("Смысловой индекс при старте не построился: %s", exc)


def _build_services(cfg: AppConfig, conn: sqlite3.Connection) -> dict[str, Any]:
    """Собрать сервисы и связать их между собой.

    Роутер, шлюз, диалог и автономия должны знать друг друга: без общей базы
    и общих счётчиков квоты они живут отдельно.
    """
    router = Router(cfg)
    router.load_probes(conn)
    # Счётчики расхода квоты живут в БД: перезапуск сервиса не должен
    # выглядеть так, будто лимиты из models.yaml не тронуты.
    router.bind_usage(conn)

    registry = register_all(Registry())
    gateway = ToolGateway(
        registry,
        cfg.tool_policy,
        conn,
        audit_enabled=cfg.tools.audit_enabled,
        root=cfg.root,
    )

    dialogue = Dialogue(cfg, conn, router)
    dialogue.registry = registry
    dialogue.gateway = gateway

    lifecycle = SleepController(cfg, conn)
    dreamer = Dreamer(cfg, conn, router)
    initiator = Initiator(cfg, conn, router)
    autonomy = AutonomyLoop(cfg, conn, router, gateway, lifecycle, dreamer, initiator)
    return {
        "router": router,
        "gateway": gateway,
        "dialogue": dialogue,
        "lifecycle": lifecycle,
        "autonomy": autonomy,
        "dreamer": dreamer,
        "initiator": initiator,
    }


async def _open_her_page(cfg: AppConfig, tabs: TabManager) -> None:
    """Открыть её страницу в рабочей вкладке браузера.

    Страница отдаётся сервером, а он в этот момент ещё не принимает
    соединений, поэтому вкладку открываем отдельной задачей, позже.
    """
    await asyncio.sleep(5)
    try:
        await tabs.open_in_scratch(f"http://{cfg.service.host}:{cfg.service.port}/her")
    except Exception as exc:  # noqa: BLE001 - вкладка не критична
        log.info("Не открылась страница Зеры: %s", exc)


async def _attach_discord(
    cfg: AppConfig,
    state: dict[str, Any],
    services: dict[str, Any],
) -> Any:
    """Поднять Discord и связать его с автономией и диалогом.

    Если он только что был в Discord, она пишет первой туда же, а её
    инициативная реплика должна реально уйти в беседу, а не остаться
    в памяти: «написала первой» — это когда реплику увидели.
    """
    dialogue = services["dialogue"]
    gateway = services["gateway"]
    lifecycle = services["lifecycle"]
    autonomy = services["autonomy"]
    discord_bot = await _start_discord(cfg, dialogue, gateway, lifecycle)
    if discord_bot is None:
        return None
    # Если он только что был в Discord, она пишет первой туда же.
    autonomy.initiative_target = discord_bot.initiative_target
    # И её инициативная реплика должна реально уйти в Discord, а не остаться
    # в памяти: «написала первой» — это когда реплику увидели.
    autonomy.deliver = discord_bot.deliver
    # Она должна знать, что с её каналом: «Discord пока не даёт писать».
    dialogue.channel_note = discord_bot.channel_note
    # Читать страницы она может тем же браузером, в котором пишет:
    # отдельный браузер ради новостей не нужен.
    tabs = TabManager(discord_bot.browser.context if discord_bot.browser else None)
    # Рабочая вкладка — одна на всё время, и создаётся сейчас, при
    # старте: новая вкладка в Chromium становится активной, и окно
    # выводится на экран. Созданная заранее вкладка остаётся тихой.
    scratch_page = await tabs.scratch_page()
    if scratch_page is not None:
        task = asyncio.create_task(_open_her_page(cfg, tabs))
        state["background"].add(task)
        task.add_done_callback(state["background"].discard)
    reader = PageReader(
        discord_bot.browser.context if discord_bot.browser else None,
        scratch_page=scratch_page,
    )
    autonomy.reader = reader
    dialogue.reader = reader
    # И вкладки те же: она открывает страницы и переключается по ним
    # сама, без отдельного инструмента под каждый сайт.
    autonomy.tabs = tabs
    dialogue.tabs = tabs
    # И ходить по серверам Discord она может тем же окном: читать
    # каналы и писать в них.
    autonomy.discord = discord_bot
    dialogue.discord = discord_bot
    return discord_bot


async def _startup(cfg: AppConfig, state: dict[str, Any]) -> asyncio.Task[None]:
    """Поднять всё живое: база, сервисы, Discord и пробы моделей."""
    conn = connect(cfg.paths.db_file)
    init_db(conn)
    _backfill_memory_at_start(cfg, conn)
    services = _build_services(cfg, conn)
    state.update(conn=conn, **services, background=set())
    services["autonomy"].start()
    # Пробы моделей дважды в сутки: если модель перестала отвечать, она
    # выпадает из ротации до следующей проверки, а вернулась — встаёт на
    # своё же место. Без этого мёртвая модель стоит первой неделями.
    probe_task = asyncio.create_task(
        _probe_loop(conn, services["router"]), name="model-probes"
    )
    log.info(
        "Веб готов: личность=%s, инструментов=%d, автономия=%s",
        services["dialogue"].persona.name,
        len(services["gateway"].registry.all()),
        "вкл" if cfg.autonomy.enabled else "выкл",
    )
    discord_bot = await _attach_discord(cfg, state, services)
    state["discord"] = discord_bot
    return probe_task


async def _shutdown(
    cfg: AppConfig, state: dict[str, Any], probe_task: asyncio.Task[None]
) -> None:
    """Гасим всё живое по очереди: Discord, автономия, OCR, CLIP и только потом базу.

    У каждой части свой предел времени — зависший браузер не должен помешать
    закрыть базу.
    """
    probe_task.cancel()
    # Дождаться отмены: иначе задача остаётся висеть на закрытом
    # соединении и в лог уходит «Task was destroyed».
    with suppress(asyncio.CancelledError):
        await probe_task
    stopped = await shutdown_all(
        state,
        total_timeout_s=cfg.service.shutdown_timeout_seconds,
        step_timeout_s=cfg.service.shutdown_step_timeout_seconds,
    )
    log.info("Сервис остановлен: %s", ", ".join(stopped) or "ничего не было")


def create_app(config: AppConfig | None = None) -> FastAPI:
    cfg = config or load_config()
    # Правила приватности зрения: в личные окна (почта, диск, Discord) она не
    # смотрит, а на кадре они закрываются чёрным. Ставим при старте, чтобы
    # правило работало во всех путях к снимку сразу.
    from ..machine import privacy

    privacy.apply_policy(cfg.tool_policy)
    state: dict[str, Any] = {
        "conn": None,
        "dialogue": None,
        "router": None,
        "gateway": None,
        # Конфиг: по нему считаются пороги ярусов памяти для панели.
        "config": cfg,
        # Ходы, которые идут прямо сейчас: держим на них ссылку, чтобы сборщик
        # мусора не убил реплику на середине.
        "background": set(),
        # Время старта и pid — для индикатора онлайн/офлайн на панели.
        "started_at": SERVICE_STARTED_AT,
        "pid": os.getpid(),
    }

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        probe_task = await _startup(cfg, state)
        try:
            yield
        finally:
            await _shutdown(cfg, state, probe_task)

    app = FastAPI(title="Companion", version=__version__, lifespan=lifespan)
    # Состояние сервиса — снаружи приложения: иначе его не видно ни из
    # диагностики, ни из тестов (а диагностика — это как раз то, что мы
    # чиним).
    app.state.companion_state = state

    _register_attachment_routes(app, cfg, state)
    _register_chat_routes(app, cfg, state)
    _register_watch_routes(app, cfg, state)
    _register_discord_routes(app, cfg, state)
    _register_state_routes(app, cfg, state)
    _register_memory_routes(app, cfg, state)
    _register_knowledge_import_routes(app, cfg, state)
    _register_fact_routes(app, cfg, state)
    _register_image_routes(app, cfg, state)
    _register_profile_routes(app, cfg, state)
    _register_profile_reference_routes(app, cfg, state)
    _register_emotion_routes(app, cfg, state)
    _register_activity_routes(app, cfg, state)
    _register_project_routes(app, cfg, state)
    _register_machine_routes(app, cfg, state)
    _register_solo_routes(app, cfg, state)
    _register_tools_routes(app, cfg, state)
    _register_settings_routes(app, cfg, state)
    _register_evidence_routes(app, cfg, state)
    _register_log_routes(app, cfg, state)
    _register_health_routes(app, cfg, state)
    _register_service_routes(app, cfg, state)
    _register_static_routes(app, cfg, state)

    return app


def _register_attachment_routes(
    app: FastAPI, cfg: AppConfig, state: dict[str, Any]
) -> None:
    """Картинки веб-чата: принять файл и отдать его обратно."""

    @app.post("/api/attachments")
    async def api_upload_attachment(request: Request, filename: str = "image.png") -> dict[str, Any]:
        """Принять картинку из веб-чата и сразу описать её.

        Файл приходит сырым телом запроса, без multipart: так не нужна
        дополнительная зависимость, а браузер всё равно отдаёт File как Blob.
        """
        dialogue: Dialogue = state["dialogue"]
        length = int(request.headers.get("content-length") or 0)
        if length > attachment_files.MAX_IMAGE_BYTES + 4096:
            raise HTTPException(status_code=413, detail="картинка слишком большая")
        data = await request.body()
        if not data:
            raise HTTPException(status_code=400, detail="пустой файл")
        if len(data) > attachment_files.MAX_IMAGE_BYTES:
            raise HTTPException(status_code=413, detail="картинка слишком большая")
        kind = attachment_files.sniff_image_kind(data)
        if not kind:
            raise HTTPException(status_code=400, detail="это не картинка")
        saved = await asyncio.to_thread(attachment_files.save_upload, data, filename)
        if not saved:
            raise HTTPException(status_code=500, detail="картинка не сохранилась")
        label = Path(saved).name
        description = await attachment_files.describe_image(dialogue.router, data)
        if description:
            note = f"[картинка {label}: {description}] (файл: {saved})"
        else:
            note = f"[картинка {label}: не разглядела] (файл: {saved})"
        return {
            "ok": True,
            "path": saved,
            "filename": label,
            "mime": kind,
            "description": description,
            "note": note,
            "mark": f"[картинка {label}]",
        }

    @app.get("/api/attachment")
    async def api_attachment(path: str) -> FileResponse:
        """Отдать картинку из её папок. Только картинки и только оттуда."""
        target = Path(path)
        if not target.is_absolute():
            target = cfg.root / target
        try:
            resolved = target.resolve()
            roots = [
                (cfg.paths.data_dir / "attachments").resolve(),
                (cfg.paths.data_dir / "screenshots").resolve(),
            ]
        except OSError as exc:
            raise HTTPException(status_code=404, detail="картинка недоступна") from exc
        if not any(root == resolved or root in resolved.parents for root in roots):
            raise HTTPException(status_code=404, detail="картинка недоступна")
        if resolved.suffix.lower() not in attachment_files.IMAGE_SUFFIXES:
            raise HTTPException(status_code=404, detail="картинка недоступна")
        if not await _file_ready(resolved):
            raise HTTPException(status_code=404, detail="картинка недоступна")
        return FileResponse(resolved, headers=_NO_CACHE)


def _register_chat_routes(
    app: FastAPI, cfg: AppConfig, state: dict[str, Any]
) -> None:
    """Чат: реплика уходит потоком событий."""

    @app.post("/api/chat")
    async def chat(request: ChatRequest) -> StreamingResponse:
        """Диалог в виде потока событий: пауза, состояние, контекст, текст, финал."""
        dialogue: Dialogue = state["dialogue"]
        lifecycle: SleepController = state["lifecycle"]
        chat_id = _normalize_chat_id(request.channel, request.chat_id)
        picture = await _pictures_for_turn(request.pictures)
        # любая реплика будит её, после разговора она снова «свободна»
        lifecycle.on_message(text=request.text)

        # Поток создаём заранее и отдаём клиенту сразу. Если ждать конца хода,
        # чтобы начать его показывать, панель молчит всё время ответа: человек
        # видит пустой пузырь и думает, что она не отвечает.
        stream = DialogueStream()

        async def run_dialogue() -> None:
            try:
                await dialogue.handle(
                    request.channel, chat_id, request.text, stream=stream, picture=picture
                )
            finally:
                lifecycle.mark_idle()
                # Реплика, адресованная Discord, должна дойти и до Discord, а не только
                # до панели: панель — окно в тот же разговор, а не отдельная беседа.
                # И это не зависит от клиента: если он отвалился, ход всё равно уходит.
                bot = state.get("discord")
                if bot is not None and request.channel == "discord" and stream.final_text:
                    await bot.deliver(chat_id, stream.final_text)

        task = asyncio.create_task(run_dialogue(), name="dialog")
        # Ссылку держим сами: иначе задача может исчезнуть из сборщика мусора
        # и реплика пропадёт на середине.
        background: set[asyncio.Task[None]] = state["background"]
        background.add(task)
        task.add_done_callback(background.discard)

        async def event_source() -> AsyncIterator[str]:
            async for event in _iter_events(stream):
                yield f"data: {json.dumps(event.to_dict(), ensure_ascii=False)}\n\n"

        return StreamingResponse(
            event_source(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )


def _register_watch_routes(
    app: FastAPI, cfg: AppConfig, state: dict[str, Any]
) -> None:
    """Слежение за экраном: виджет и кнопка."""

    @app.get("/api/watch")
    async def api_watch() -> dict[str, Any]:
        """Виджет в углу: следит ли она сейчас за экраном и до какого времени."""
        return _watch_payload(cfg, state.get("autonomy"))

    @app.post("/api/watch")
    async def api_set_watch(request: WatchRequest) -> dict[str, Any]:
        """Включить или выключить слежение кнопкой.

        Это ручное действие владельца, поэтому оно не требует отдельного
        словесного подтверждения. Ограничение по времени остаётся: забытый
        режим не должен смотреть в экран до утра.
        """
        autonomy = state.get("autonomy")
        watcher = getattr(autonomy, "watcher", None)
        if watcher is None:
            raise HTTPException(status_code=400, detail="слежение не запущено")
        if request.on and not bool(getattr(cfg.vision, "live_enabled", True)):
            return {"ok": False, "reason": "режим слежения выключен в конфиге"}
        if request.on and not watcher.enabled():
            return {"ok": False, "reason": "снимки экрана запрещены политикой"}
        result = watcher.set_mode(request.on, request.minutes, request.window)
        return {**result, "status": _watch_payload(cfg, autonomy)}


def _register_discord_routes(
    app: FastAPI, cfg: AppConfig, state: dict[str, Any]
) -> None:
    """Канал Discord из панели: окно браузера и проверка доставки."""

    @app.post("/api/discord/browser")
    async def api_open_discord_browser() -> dict[str, Any]:
        """Открыть окно браузера с Discord: там он входит и решает проверку."""
        bot = state.get("discord")
        if bot is None or bot.browser is None:
            raise HTTPException(status_code=400, detail="браузер Discord не включён")
        if bot.browser.status().get("running"):
            return {"running": True, "message": "окно уже открыто"}
        try:
            await bot.browser.start()
        except Exception as exc:  # гамма не должна мешать старту
            raise HTTPException(status_code=500, detail=f"не открылось: {exc}") from exc
        return {"running": True, "message": "окно открыто"}

    @app.post("/api/discord/send")
    async def api_discord_send(request: DiscordSendRequest) -> dict[str, Any]:
        """Проверить доставку: отправить короткое сообщение в беседу Discord.

        Модель тут не нужна — проверяем именно канал: дошло сообщение или нет.
        Это ручная проверка, поэтому ожидание ограничения её не держит.
        """
        bot = state.get("discord")
        if bot is None:
            raise HTTPException(status_code=400, detail="канал Discord не поднят")
        chat_id = request.chat_id or bot.active_chat_id()
        if not chat_id:
            raise HTTPException(status_code=400, detail="ещё нет беседы в Discord")
        delivered = await bot.deliver(chat_id, request.text, force=True)
        return {"delivered": delivered, "chat_id": chat_id}

    @app.get("/api/discord/screenshot")
    async def api_discord_screenshot() -> Response:
        """Снимок окна Discord: видно, что она видит и куда смотрит."""
        bot = state.get("discord")
        if bot is None or bot.browser is None:
            raise HTTPException(status_code=400, detail="браузер Discord не включён")
        image = await bot.browser.screenshot()
        if not image:
            raise HTTPException(status_code=503, detail="окно не отвечает")
        return Response(content=image, media_type="image/png")


def _register_state_routes(
    app: FastAPI, cfg: AppConfig, state: dict[str, Any]
) -> None:
    """Живое состояние сервиса и контекст, который она увидит."""

    @app.get("/api/context")
    async def api_context(channel: str = "web", chat_id: str = "local") -> dict[str, Any]:
        """Живой контекст: что она увидит в промпте прямо сейчас.

        Панель показывает не тот блок, который был в прошлом ходе, а свежий:
        «он не появлялся три часа» — это счётчик, он меняется сам по себе, и
        показывать ему надо живое значение, а не последнее отправленное.
        """
        dialogue: Dialogue = state["dialogue"]
        conn: sqlite3.Connection = state["conn"]
        chat_id = _normalize_chat_id(channel, chat_id)
        state_emotion = await run_db(dialogue.emotions.load, conn)
        bundle = await run_db(
            dialogue.build_context, channel, chat_id, state_emotion, ""
        )
        return {
            "channel": channel,
            "chat_id": chat_id,
            "text": bundle.as_text(),
            "absence": bundle.absence,
            "emotion": state_emotion.as_dict(),
        }

    @app.get("/api/state")
    async def api_state() -> dict[str, Any]:
        conn: sqlite3.Connection = state["conn"]
        dialogue: Dialogue = state["dialogue"]
        router: Router = state["router"]
        gateway: ToolGateway = state["gateway"]
        lifecycle: SleepController = state["lifecycle"]
        registry: SessionRegistry = dialogue.sessions
        emotion = await run_db(dialogue.emotions.load, conn)

        chain = []
        try:
            chain = [
                {"alias": s.alias, "id": s.id, "transport": s.transport, "privacy": s.privacy}
                for s in router.chain("dialog", personal=True)
            ]
        except Exception:  # noqa: BLE001 - цепочка моделей не должна ронять панель
            chain = []

        return {
            "version": __version__,
            "persona": persona_summary(dialogue.persona),
            "emotion": {
                **emotion.as_dict(),
                "describe": emotion.describe(),
                "labels": list(dialogue.emotions.config.decay_tau_minutes.keys())[:12],
            },
            "counters": await run_db(store.counts, conn),
            "disk": await asyncio.to_thread(
                disk_usage,
                cfg.paths.data_dir,
                limit_gb=cfg.paths.disk_limit_gb,
            ),
            "sessions": [s.to_dict() for s in registry.all()],
            "models": {
                "chain": chain,
                **_models_view(cfg, router),
                "probes": {k: {"ok": v.ok, "at": v.probed_at} for k, v in router.probes.items()},
            },
            "tools": {
                "count": len(gateway.registry.all()),
            },
            "channels": {name: ch.enabled for name, ch in cfg.channels.items()},
            "discord": await _discord_info_full(state.get("discord")),
            "watch": _watch_payload(cfg, state.get("autonomy")),
            "lifecycle": lifecycle.state.as_dict(),
            "privacy_strict": not bool(
                (cfg.models.get("privacy") or {}).get("allow_non_zero_retention", False)
            ),
            "now": datetime.now().isoformat(timespec="seconds"),
        }


def _register_memory_routes(
    app: FastAPI, cfg: AppConfig, state: dict[str, Any]
) -> None:
    """Память: факты, база знаний и картинки."""

    @app.get("/api/memory")
    async def api_memory(q: str = "") -> dict[str, Any]:
        conn: sqlite3.Connection = state["conn"]
        search = await run_db(store.list_facts, conn, limit=200)
        from ..memory.images import list_images
        from ..memory.retrieve import retrieve

        found = (
            [fragment.to_dict() for fragment in await run_db(retrieve, conn, q, limit=15)]
            if q
            else []
        )
        # Ярус виден сразу: видно, что она помнит всегда, что лежит на
        # полке и что попадёт под нож при уборке.
        tiers = state["config"].memory.tiers()
        for fact in search:
            fact["tier"] = tiers.tier(float(fact.get("importance") or 0.0))
        return {
            "query": q,
            "counts": await run_db(store.counts, conn),
            "facts": search,
            "profile": await run_db(store.list_profile, conn),
            "images": await run_db(list_images, conn, q, limit=40),
            "found": found,
            "recent": [
                dict(row)
                for row in await run_db(store.recent_messages_anywhere, conn, limit=20)
            ],
        }

    @app.get("/api/knowledge")
    async def api_knowledge(
        q: str = "", category: str = "", limit: int = 50, offset: int = 0,
        source: str = "", min_confidence: float | None = None,
    ) -> dict[str, Any]:
        """База знаний: вкладки-дерево и записи.

        Факты живут в памяти, знания — здесь: то, что она подметила сама.
        Поддерживает пагинацию (limit/offset), фильтр по источнику (source:
        «слежение» или «своё») и минимальной важности (min_confidence).
        """
        from ..memory.knowledge import (
            find_category,
            list_categories,
            list_records,
            search_records,
        )

        conn: sqlite3.Connection = state["conn"]
        categories = await run_db(list_categories, conn)
        if category:
            found = await run_db(find_category, conn, category)
            records = (
                await run_db(
                    list_records,
                    conn,
                    category_id=int(found["id"]),
                    limit=int(limit),
                    offset=int(offset),
                )
                if found
                else []
            )
            total = len(records)
        elif q:
            records = await run_db(
                search_records, conn, q, limit=int(limit), offset=int(offset)
            )
            total = len(records)
        else:
            records = await run_db(
                list_records,
                conn,
                limit=int(limit),
                offset=int(offset),
                source=source,
                min_confidence=min_confidence,
            )
            count = await fetch_one_async(conn, "SELECT COUNT(*) AS c FROM knowledge")
            total = int(count["c"] if count else 0)
        return {
            "query": q,
            "category": category,
            "categories": categories,
            "records": records,
            "total": total,
            "limit": int(limit),
            "offset": int(offset),
        }

    @app.get("/api/knowledge/{record_id}")
    async def api_knowledge_record(record_id: int) -> dict[str, Any]:
        """Одна запись знаний со всеми прикреплёнными изображениями.

        Для детального просмотра: полный текст, вкладка, все картинки записи.
        """
        from ..memory.knowledge import list_records

        conn: sqlite3.Connection = state["conn"]
        records = await run_db(list_records, conn, limit=200)
        record = next((r for r in records if int(r["id"]) == int(record_id)), None)
        if record is None:
            return {"ok": False, "error": "нет такой записи"}
        return {"ok": True, "record": record}

    @app.delete("/api/knowledge/{record_id}")
    async def api_delete_knowledge(record_id: int) -> dict[str, Any]:
        """Убрать знание из базы: владелец видит, что запись неверна или лишняя.

        Удаление настоящее, а не «перекрытие», как у фактов: знание — это её
        заметка, и если её нет в базе, она не всплывёт ни в размышлениях, ни
        в ответе.
        """
        from ..memory.knowledge import delete_record

        conn: sqlite3.Connection = state["conn"]
        if not await run_db(delete_record, conn, record_id):
            return {"ok": False, "error": "нет такой записи"}
        return {"ok": True, "deleted": record_id}

    @app.get("/api/knowledge/export")
    async def api_knowledge_export() -> dict[str, Any]:
        """Экспорт базы знаний в JSON: все записи, вкладки и связи с картинками."""
        from ..memory.knowledge import list_categories, list_records

        conn: sqlite3.Connection = state["conn"]
        categories = await run_db(list_categories, conn)
        records = await run_db(list_records, conn, limit=10000)
        return {
            "ok": True,
            "categories": categories,
            "records": records,
            "exported_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }


def _register_knowledge_import_routes(
    app: FastAPI, cfg: AppConfig, state: dict[str, Any]
) -> None:
    """Импорт базы знаний: много записей, поэтому отдельный маршрут."""

    @app.post("/api/knowledge/import")
    async def api_knowledge_import(request: Request) -> dict[str, Any]:
        """Импорт базы знаний из JSON: записи и вкладки.

        Записи с таким же title+text обновляются, новые добавляются.
        Связи с картинками не импортируются (пути файлов могут не совпадать).
        """
        from ..memory.knowledge import ensure_category, write_record

        conn: sqlite3.Connection = state["conn"]
        body = await request.json()
        categories = body.get("categories") or []
        records = body.get("records") or []
        imported = 0
        updated = 0

        def _import_all() -> tuple[int, int]:
            """Импорт целиком в потоке БД: записей бывает много."""
            added = 0
            changed = 0
            for cat in categories:
                ensure_category(
                    conn, str(cat.get("name") or ""), parent=str(cat.get("parent") or "")
                )
            for rec in records:
                title = str(rec.get("title") or "").strip()
                text = str(rec.get("text") or "").strip()
                if not title and not text:
                    continue
                category = None
                cat_path = str(rec.get("category_path") or "")
                if cat_path:
                    cat = ensure_category(conn, cat_path)
                    category = int(cat["id"]) if cat else None
                result = write_record(
                    conn,
                    title=title,
                    text=text,
                    category_id=category,
                    source=str(rec.get("source") or ""),
                    confidence=float(rec.get("confidence") or 0.6),
                )
                if result.get("updated"):
                    changed += 1
                else:
                    added += 1
            return added, changed

        imported, updated = await run_db(_import_all)
        return {"ok": True, "imported": imported, "updated": updated}


def _register_fact_routes(
    app: FastAPI, cfg: AppConfig, state: dict[str, Any]
) -> None:
    """Факты: добавить, править, перекрыть, закрепить."""

    @app.post("/api/facts")
    async def api_add_fact(request: FactRequest) -> dict[str, Any]:
        conn: sqlite3.Connection = state["conn"]
        fact_id = await run_db(
            store.add_fact,
            conn,
            request.text,
            subject=request.subject,
            importance=request.importance,
        )
        return {"ok": True, "id": fact_id}

    @app.delete("/api/facts/{fact_id}")
    async def api_delete_fact(fact_id: int) -> dict[str, Any]:
        """Перекрыть факт: остаётся в базе, но в памяти его больше нет."""
        conn: sqlite3.Connection = state["conn"]
        row = await fetch_one_async(conn, "SELECT id FROM facts WHERE id = ?", (fact_id,))
        if row is None:
            return {"ok": False, "error": "нет такого факта"}
        if not await run_db(store.retract_fact, conn, fact_id):
            return {"ok": False, "error": "факт уже перекрыт"}
        return {"ok": True, "retracted": fact_id}

    @app.patch("/api/facts/{fact_id}")
    async def api_edit_fact(fact_id: int, request: FactEditRequest) -> dict[str, Any]:
        """Править факт руками: текст, важность, закрепление.

        Правка человека защищает факт от ночной уборки: после неё факт
        помечается источником «manual».
        """
        conn: sqlite3.Connection = state["conn"]
        result = await run_db(
            store.edit_fact,
            conn,
            fact_id,
            text=request.text,
            importance=request.importance,
            pinned=request.pinned,
        )
        if not result.get("ok"):
            return {"ok": False, "error": result.get("reason", "не получилось")}
        return {"ok": True, "changed": bool(result.get("changed")), "fact": result.get("fact", {})}

    @app.delete("/api/facts/{fact_id}/purge")
    async def api_purge_fact(fact_id: int) -> dict[str, Any]:
        """Удалить факт насовсем: из базы и из памяти."""
        conn: sqlite3.Connection = state["conn"]
        if not await run_db(store.purge_fact, conn, fact_id):
            return {"ok": False, "error": "нет такого факта"}
        return {"ok": True, "purged": fact_id}

    @app.post("/api/facts/{fact_id}/pin")
    async def api_pin_fact(fact_id: int, request: PinRequest) -> dict[str, Any]:
        """Закрепить факт: он всегда перед глазами, независимо от важности."""
        conn: sqlite3.Connection = state["conn"]
        if not await run_db(store.pin_fact, conn, fact_id, request.pinned):
            return {"ok": False, "error": "нет такого факта"}
        return {"ok": True, "pinned": fact_id, "value": request.pinned}


def _register_image_routes(
    app: FastAPI, cfg: AppConfig, state: dict[str, Any]
) -> None:
    """Картинки памяти: важность, забывание, список."""

    @app.post("/api/images/{image_id}/importance")
    async def api_image_importance(
        image_id: int, request: ImageImportanceRequest
    ) -> dict[str, Any]:
        """Важность картинки: она или человек могут передумать."""
        from ..memory.images import set_image_importance

        conn: sqlite3.Connection = state["conn"]
        row = await run_db(
            set_image_importance,
            conn,
            image_id,
            importance=request.importance,
            pinned=request.pinned,
        )
        if row is None:
            return {"ok": False, "error": "нет такой картинки"}
        return {
            "ok": True,
            "id": row["id"],
            "importance": row["importance"],
            "pinned": bool(row["pinned"]),
        }

    @app.delete("/api/images/{image_id}")
    async def api_forget_image(image_id: int) -> dict[str, Any]:
        """Забыть картинку: запись из памяти, файл — в мусорку."""
        from ..memory.images import forget_image

        conn: sqlite3.Connection = state["conn"]
        if not await run_db(forget_image, conn, image_id, str(cfg.memory.image_trash_dir)):
            return {"ok": False, "error": "нет такой картинки"}
        return {"ok": True, "forgotten": image_id}

    @app.get("/api/images")
    async def api_images(
        q: str = "", limit: int = 60, offset: int = 0,
        pinned: str = "", min_importance: float | None = None,
    ) -> dict[str, Any]:
        """Все картинки памяти: для отдельной вкладки «Изображения».

        Поддерживает поиск (q), пагинацию (limit/offset), фильтр по закреплению
        (pinned) и минимальной важности (min_importance).
        """
        from ..memory.images import list_images

        conn: sqlite3.Connection = state["conn"]
        # Фильтр по важности необязателен: без него показываем всё, а не роняем
        # страницу на float(None).
        images = await run_db(
            list_images,
            conn,
            q,
            limit=max(1, min(200, int(limit))),
            min_importance=min_importance or 0.0,
        )
        # Фильтр по pinned и пагуинация на стороне кода (list_images не
        # поддерживает offset/pinned, а картинок обычно немного).
        if pinned:
            wanted = pinned.strip().lower() in {"1", "true", "on", "yes", "да"}
            images = [img for img in images if bool(img.get("pinned")) == wanted]
        total = len(images)
        page = images[int(offset): int(offset) + int(limit)]
        return {"query": q, "images": page, "total": total,
                "limit": int(limit), "offset": int(offset)}


def _register_profile_routes(
    app: FastAPI, cfg: AppConfig, state: dict[str, Any]
) -> None:
    """Образы: завести, переименовать, задать опоры."""

    @app.post("/api/profile")
    async def api_set_profile(request: ProfileRequest) -> dict[str, Any]:
        conn: sqlite3.Connection = state["conn"]
        await run_db(store.set_profile, conn, request.key, request.value)
        return {"ok": True}

    @app.get("/api/profiles")
    async def api_profiles() -> dict[str, Any]:
        """Образы с их опорными картинками.

        Образ — это узнаваемый вид: персонаж, локация, стиль, предмет.
        CLIP отвечает «тот же ли это персонаж», но не «кто это»: имя образа
        задаёт человек — или приходит позже, если образ пока безымянный.
        """
        from ..memory.profiles import list_profiles

        conn: sqlite3.Connection = state["conn"]
        items = await run_db(list_profiles, conn)
        return {"ok": True, "items": items, "count": len(items)}

    @app.post("/api/profiles")
    async def api_create_profile(request: CharacterProfileRequest) -> dict[str, Any]:
        """Создать образ. Имя можно не указывать — образ будет безымянным."""
        from ..memory.profiles import create_profile

        conn: sqlite3.Connection = state["conn"]
        result = await run_db(create_profile, conn, request.name, request.note, request.kind)
        if not result.get("ok"):
            return {"ok": False, "error": result.get("reason", "не получилось")}
        return {"ok": True, **result}

    @app.patch("/api/profiles/{profile_id}")
    async def api_update_profile(
        profile_id: int, request: ProfileUpdateRequest
    ) -> dict[str, Any]:
        """Переименовать образ или сменить его вид."""
        from ..memory.profiles import update_profile

        conn: sqlite3.Connection = state["conn"]
        result = await run_db(
            update_profile,
            conn,
            profile_id,
            name=request.name,
            kind=request.kind,
            note=request.note,
        )
        if not result.get("ok"):
            return {"ok": False, "error": result.get("reason", "не получилось")}
        return {"ok": True, **result}

    @app.put("/api/profiles/{profile_id}/references")
    async def api_set_profile_references(
        profile_id: int, request: ProfileReferencesRequest
    ) -> dict[str, Any]:
        """Задать набор опор образа целиком: «переложить картинки»."""
        from ..memory.profiles import set_references

        conn: sqlite3.Connection = state["conn"]
        result = await run_db(set_references, conn, profile_id, list(request.image_ids or []))
        if not result.get("ok"):
            return {"ok": False, "error": result.get("reason", "не получилось")}
        return {"ok": True, **result}


def _register_profile_reference_routes(
    app: FastAPI, cfg: AppConfig, state: dict[str, Any]
) -> None:
    """Опоры образа: добавить картинку, убрать, проверить."""

    @app.delete("/api/profiles/{profile_id}")
    async def api_delete_profile(profile_id: int) -> dict[str, Any]:
        """Убрать образ вместе с его опорами. Сами картинки в памяти останутся."""
        from ..memory.profiles import delete_profile

        conn: sqlite3.Connection = state["conn"]
        if not await run_db(delete_profile, conn, profile_id):
            return {"ok": False, "error": "нет такого образа"}
        return {"ok": True, "deleted": profile_id}

    @app.post("/api/profiles/{profile_id}/references")
    async def api_add_profile_reference(
        profile_id: int, request: ProfileReferenceRequest
    ) -> dict[str, Any]:
        """Добавить картинку в опоры образа.

        Отпечаток считается сразу, если его ещё нет: без него образ ничего
        не узнает. CLIP поднимается в отдельном процессе и выгружается по
        простою, поэтому первая добавка может занять несколько секунд.
        """
        from ..memory.profiles import add_reference

        conn: sqlite3.Connection = state["conn"]
        result = await run_db(add_reference, conn, profile_id, request.image_id)
        if not result.get("ok"):
            return {"ok": False, "error": result.get("reason", "не получилось")}
        return {"ok": True, **result}

    @app.delete("/api/profiles/{profile_id}/references/{image_id}")
    async def api_remove_profile_reference(
        profile_id: int, image_id: int
    ) -> dict[str, Any]:
        """Убрать картинку из опор образа."""
        from ..memory.profiles import remove_reference

        conn: sqlite3.Connection = state["conn"]
        if not await run_db(remove_reference, conn, profile_id, image_id):
            return {"ok": False, "error": "этой картинки в образе нет"}
        return {"ok": True, "profile_id": profile_id, "image_id": image_id}

    @app.post("/api/profiles/check")
    async def api_check_profile(request: ProfileCheckRequest) -> dict[str, Any]:
        """Проверить картинку: чей это образ?

        Если образ не указан, проверяются все и отвечает ближайший.
        """
        from ..memory.profiles import check_image
        from ..tools.builtin import _resolve_profile

        conn: sqlite3.Connection = state["conn"]
        profile_id = None
        if request.profile:
            profile_id = await run_db(_resolve_profile, conn, request.profile)
            if profile_id is None:
                return {"ok": False, "error": f"образа «{request.profile}» нет"}
        return await run_db(check_image, conn, request.image_id, profile_id)


def _register_emotion_routes(
    app: FastAPI, cfg: AppConfig, state: dict[str, Any]
) -> None:
    """Эмоции: текущее состояние и история."""

    @app.get("/api/emotions")
    async def api_emotions() -> dict[str, Any]:
        conn: sqlite3.Connection = state["conn"]
        dialogue: Dialogue = state["dialogue"]
        history = [
            payload
            for row in await fetch_all_async(
                conn,
                "SELECT payload FROM machine_observations WHERE kind='emotion' ORDER BY id DESC LIMIT 120",
            )
            for payload in (json.loads(row["payload"]),)
            if not is_technical_failure(payload.get("context"))
        ]
        history.reverse()
        return {
            "current": (await run_db(dialogue.emotions.load, conn)).as_dict(),
            "baseline": cfg.emotions.baseline,
            "tau": cfg.emotions.decay_tau_minutes,
            "sigmoid": cfg.emotions.sigmoid,
            "mirroring": cfg.emotions.mirroring,
            "rumination_chance": cfg.emotions.rumination_chance,
            # Сколько тема «не отпускает» может держаться, если её не сняли.
            "rumination_ttl_minutes": getattr(
                cfg.emotions, "rumination_ttl_minutes", 720.0
            ),
            "history": history,
        }


def _register_activity_routes(
    app: FastAPI, cfg: AppConfig, state: dict[str, Any]
) -> None:
    """Чем она занимается, как спит и что писала первой."""

    @app.get("/api/activity")
    async def api_activity() -> dict[str, Any]:
        conn: sqlite3.Connection = state["conn"]
        return {
            "activities": await run_db(store.list_activities, conn, limit=60),
            "projects": await run_db(list_projects, conn),
        }

    @app.get("/api/lifecycle")
    async def api_lifecycle() -> dict[str, Any]:
        """Кто она сейчас: бодрствует, свободна, дремлет или спит — и чем занята."""
        lifecycle: SleepController = state["lifecycle"]
        autonomy: AutonomyLoop = state["autonomy"]
        dreamer: Dreamer = state["dreamer"]
        initiator: Initiator = state["initiator"]
        snapshot = await asyncio.to_thread(
            sensors.snapshot, cfg.tool_policy.get("machine_observation") or {}
        )
        idle = float(snapshot.get("idle_seconds") or 0.0)
        # Рядом ли он: пока он за компьютером, «ночь» не причина.
        around = idle < float(cfg.autonomy.presence_away_seconds)
        woke = lifecycle.on_user_return(idle)
        may_write, write_reason = initiator.may_write(lifecycle.state.phase, around=around)
        dialogue: Dialogue = state["dialogue"]
        mood = await run_db(dialogue.emotions.load, state["conn"])
        duty = autonomy.duty()
        return {
            "state": lifecycle.state.as_dict(),
            "last_action": autonomy.last_action,
            "last_plan": autonomy.last_plan,
            "duty": {"why": duty["why"], "action": duty["action"]} if duty else None,
            "mood": mood.label,
            # Что у неё в голове: состояние целиком, чтобы панель показала
            # и «не отпускает», а не только ярлык настроения.
            "emotion": mood.as_dict(),
            "rumination_ttl_minutes": getattr(
                cfg.emotions, "rumination_ttl_minutes", 720.0
            ),
            "budget_left": autonomy.budget_left(),
            "enabled": cfg.autonomy.enabled,
            "he_around": around,
            "idle_seconds": snapshot.get("idle_seconds"),
            "woke": woke,
            "episodes": dreamer.episodes(limit=14),
            "diary": recent_notes(lines=8),
            "diary_updated": notes_updated_at(),
            "initiative": {
                "enabled": cfg.autonomy.write_first,
                "may_write": may_write,
                "reason": write_reason,
                "recent": initiator.recent(limit=5),
                "count_today": initiator.count_today(),
                "budget_left": autonomy.budget_left(),
                "next_possible": initiator.next_possible(around=around),
            },
            "noticing": {
                "enabled": cfg.autonomy.notice_enabled,
                "recent": autonomy.noticer.recent(limit=5),
                "facts_today": autonomy.noticer.facts_today(),
                "facts_per_day": int(cfg.autonomy.notice_facts_per_day),
            },
        }

    @app.get("/api/chat/history")
    async def api_chat_history(
        channel: str = "web", chat_id: str = "local", limit: int = 50
    ) -> dict[str, Any]:
        """История диалога для панели: после перезагрузки чат не должен быть пустым."""
        conn: sqlite3.Connection = state["conn"]
        chat_id = _normalize_chat_id(channel, chat_id)
        # recent_messages уже отдаёт от старых к новым — в чате нужен тот же порядок.
        # Картинки отдаём отдельным списком: панель не должна выковыривать путь
        # из текста регуляркой и показывать служебную пометку как реплику.
        rows = []
        rows = await run_db(store.recent_messages, conn, channel, chat_id, limit=limit)
        for row in rows:
            item = dict(row)
            item["images"] = _image_paths(item.get("text"))
            rows.append(item)
        return {"messages": rows}

    @app.post("/api/write-first")
    async def api_write_first(channel: str = "web", chat_id: str = "local") -> dict[str, Any]:
        """Попросить её написать первой сейчас.

        Это его личная просьба: ни ночь, ни «уже было сегодня» её не держат.
        В Discord реплика не просто пишется в память — она реально уходит в беседу.
        """
        initiator: Initiator = state["initiator"]
        chat_id = _normalize_chat_id(channel, chat_id)
        result = await initiator.write(channel=channel, chat_id=chat_id, force=True)
        if result.get("wrote") and channel == "discord":
            bot = state.get("discord")
            if bot is not None:
                result["delivered"] = await bot.deliver(chat_id, str(result.get("text") or ""))
        return result

    @app.post("/api/tick")
    async def api_tick() -> dict[str, Any]:
        """Ручной тик автономии: «заняться делом сейчас»."""
        autonomy: AutonomyLoop = state["autonomy"]
        return await autonomy.tick(force=True)

    @app.post("/api/dream")
    async def api_dream() -> dict[str, Any]:
        """Собрать дневную сводку вручную."""
        dreamer: Dreamer = state["dreamer"]
        return await dreamer.run_once(force=True)


def _register_project_routes(
    app: FastAPI, cfg: AppConfig, state: dict[str, Any]
) -> None:
    """Её проекты: список, новый проект, следующий шаг."""

    @app.get("/api/projects")
    async def api_projects() -> dict[str, Any]:
        """Её проекты и след того, что она по ним делала."""
        conn: sqlite3.Connection = state["conn"]
        activities = await run_db(store.list_activities, conn, limit=120, kind="self")
        return {
            "projects": await run_db(list_projects, conn),
            "activities": activities,
            "explain": (
                "Проекты — это то, что она делает сама между разговорами: "
                "разбирается в теме, ведёт заметки, доводит до результата. "
                "Следующий шаг — её собственный план, а не отчёт."
            ),
        }

    @app.post("/api/projects")
    async def api_add_project(title: str, goal: str = "") -> dict[str, Any]:
        from ..autonomy.projects import create_project

        conn: sqlite3.Connection = state["conn"]
        return await run_db(create_project, conn, title, goal)

    @app.post("/api/projects/{project_id}/plan")
    async def api_project_plan(
        project_id: int, request: ProjectPlanRequest
    ) -> dict[str, Any]:
        from ..autonomy.projects import set_next_step

        conn: sqlite3.Connection = state["conn"]
        row = await run_db(set_next_step, conn, project_id, request.next_step)
        if row is None:
            return {"ok": False, "error": "нет такого проекта"}
        return {"ok": True, "project": row}


def _register_machine_routes(
    app: FastAPI, cfg: AppConfig, state: dict[str, Any]
) -> None:
    """Машина: что она видит вокруг."""

    @app.get("/api/machine")
    async def api_machine() -> dict[str, Any]:
        data = await asyncio.to_thread(sensors.snapshot, cfg.tool_policy.get("machine_observation") or {})
        conn: sqlite3.Connection = state["conn"]
        recent = [
            dict(row)
            for row in await fetch_all_async(
                conn,
                "SELECT ts, payload FROM machine_observations WHERE kind='machine' ORDER BY id DESC LIMIT 20",
            )
        ]
        return {"snapshot": data, "history": recent}


def _register_solo_routes(
    app: FastAPI, cfg: AppConfig, state: dict[str, Any]
) -> None:
    """Одиночный чат: мысли, которые она оставила себе."""

    @app.get("/api/solo")
    async def api_solo(limit: int = 0) -> dict[str, Any]:
        """Её одиночный чат: мысли, которые она оставила себе."""
        conn: sqlite3.Connection = state["conn"]
        count = limit or cfg.solo.panel_limit
        return {"thoughts": await run_db(recent_thoughts, conn, limit=max(1, int(count)))}

    @app.post("/api/solo/think")
    async def api_solo_think(topic: str = "", look: bool = False) -> dict[str, Any]:
        """Попросить её подумать: мысль появится в одиночном чате.

        look — пусть заодно посмотрит на экран и скажет, что там.
        """
        dialogue: Dialogue = state["dialogue"]
        if not cfg.solo.enabled:
            return {"ok": False, "reason": "одиночный чат выключен"}
        context = ""
        image = ""
        if look and cfg.solo.look_at_screen:
            seen = await dialogue.solo.look_at_screen()
            context = str(seen.get("description") or "")
            image = str(seen.get("image") or "")
            if not seen.get("ok"):
                log.info("Снимок экрана не получился: %s", seen.get("reason", ""))
        result = await dialogue.solo.think(
            topic=topic or "О чём он сейчас думает, чем занят и что ему нужно от тебя",
            context=context,
            source="own",
            image=image,
        )
        return result

    @app.get("/api/solo/image/{thought_id}")
    async def api_solo_image(thought_id: int) -> Any:
        """Снимок экрана из одиночного чата.

        Отдаём только файлы из папки со снимками: путь из базы не должен
        превращаться в способ прочитать что угодно на диске.
        """
        conn: sqlite3.Connection = state["conn"]
        row = await fetch_one_async(
            conn, "SELECT image FROM solo_thoughts WHERE id = ?", (int(thought_id),)
        )
        if row is None or not row["image"]:
            raise HTTPException(status_code=404, detail="у этой мысли нет снимка")
        path = Path(row["image"])
        if not path.is_absolute():
            path = cfg.root / path
        try:
            resolved = path.resolve()
            root = (cfg.paths.data_dir / "screenshots").resolve()
        except OSError as exc:
            raise HTTPException(status_code=404, detail="снимок недоступен") from exc
        if root not in resolved.parents or not await _file_ready(resolved):
            raise HTTPException(status_code=404, detail="снимок недоступен")
        return FileResponse(resolved, media_type="image/png")


def _register_tools_routes(
    app: FastAPI, cfg: AppConfig, state: dict[str, Any]
) -> None:
    """Инструменты: каталог, песочница и журнал."""

    @app.get("/api/tools")
    async def api_tools() -> dict[str, Any]:
        gateway: ToolGateway = state["gateway"]
        return {
            "catalog": gateway.registry.specs(),
            "sandbox_roots": gateway.sandbox_roots,
            "forbidden": gateway.forbidden,
            # Кнопок подтверждения нет: разрешение дают его слова.
            "verbal_rules": [
                {
                    "tool": name,
                    "words": list(words),
                    "words_all": [
                        list(group) for group in gateway.verbal_groups.get(name, ())
                    ],
                }
                for name, words in sorted(gateway.verbal_rules.items())
            ],
            "audit": gateway.audit_log(limit=40),
        }


def _register_settings_routes(
    app: FastAPI, cfg: AppConfig, state: dict[str, Any]
) -> None:
    """Настройки: общие, пороги CLIP и его выгрузка."""

    @app.get("/api/settings")
    async def api_settings() -> dict[str, Any]:
        return {
            "service": {
                "host": cfg.service.host,
                "port": cfg.service.port,
                "log_level": cfg.service.log_level,
            },
            "latency": cfg.latency.__dict__,
            "memory": {
                "retrieval_items": cfg.memory.retrieval_items,
                "fact_extract_every": cfg.memory.fact_extract_every,
                "daily_summary_at": cfg.memory.daily_summary_at,
            },
            "clip": {
                "similar_threshold": float(
                    getattr(cfg.memory, "image_similar_threshold", 0.9)
                ),
                "character_threshold": float(
                    getattr(cfg.memory, "image_character_threshold", 0.62)
                ),
            },
            "autonomy": {
                "enabled": cfg.autonomy.enabled,
                "tick_seconds": cfg.autonomy.tick_seconds,
                "presence_away_seconds": cfg.autonomy.presence_away_seconds,
            },
            "sleep": cfg.sleep.__dict__,
            "privacy": cfg.models.get("privacy"),
            "budgets": cfg.models.get("budgets"),
            "budget_spent": _budget_spent(state["router"], cfg),
            "models": _models_view(cfg, state["router"]),
        }

    @app.get("/api/settings/clip")
    async def api_settings_clip() -> dict[str, Any]:
        """Пороги CLIP и состояние модели: держит ли она память прямо сейчас."""
        from ..memory import clip
        from ..memory.images import get_character_threshold, get_similar_threshold

        conn: sqlite3.Connection = state["conn"]
        return {
            "similar_threshold": await run_db(get_similar_threshold, conn),
            "character_threshold": await run_db(get_character_threshold, conn),
            "loaded": clip.loaded(),
            "idle_seconds": round(clip.idle_seconds()),
            "idle_unload_minutes": float(cfg.clip.idle_unload_minutes),
            "available": clip.available(),
        }

    @app.post("/api/settings/clip")
    async def api_settings_clip_set(request: Request) -> dict[str, Any]:
        """Сохранить пороги CLIP (0..1) в базе или выгрузить модель.

        Принимает один порог или оба: similar_threshold — «тот же кадр»,
        character_threshold — «тот же образ». С unload — освободить память
        прямо сейчас, не дожидаясь простоя.
        """
        from ..memory import clip
        from ..memory.images import (
            get_character_threshold,
            get_similar_threshold,
            set_character_threshold,
            set_similar_threshold,
        )

        conn: sqlite3.Connection = state["conn"]
        try:
            body = await request.json()
        except (json.JSONDecodeError, ValueError):
            # Пустое или не-JSON тело — не повод ронять настройки.
            body = {}
        if not isinstance(body, dict):
            body = {}
        if "similar_threshold" in body:
            await run_db(set_similar_threshold, conn, float(body["similar_threshold"]))
        if "character_threshold" in body:
            await run_db(set_character_threshold, conn, float(body["character_threshold"]))
        unloaded = False
        if bool(body.get("unload")):
            unloaded = clip.unload()
        return {
            "ok": True,
            "similar_threshold": await run_db(get_similar_threshold, conn),
            "character_threshold": await run_db(get_character_threshold, conn),
            "unloaded": unloaded,
            "loaded": clip.loaded(),
        }


def _register_evidence_routes(
    app: FastAPI, cfg: AppConfig, state: dict[str, Any]
) -> None:
    """Свидетельства факта: его слова и наблюдения."""

    @app.get("/api/facts/{fact_id}/evidence")
    async def api_fact_evidence(fact_id: int) -> dict[str, Any]:
        """Свидетельства факта: его слова и наблюдения, на которых он стоит.

        Это честный ответ на вопрос «откуда она это взяла»: видно, что
        подтверждает факт, а что осталось на её словах.
        """
        conn: sqlite3.Connection = state["conn"]
        row = await fetch_one_async(
            conn,
            "SELECT id, ts, text, subject, importance, source, pinned FROM facts WHERE id = ?",
            (int(fact_id),),
        )
        if row is None:
            return {"ok": False, "error": "нет такого факта"}
        from ..memory.evidence import collect

        fact = dict(row)
        evidence = (await run_db(collect, conn, [fact])).get(int(fact_id))
        return {
            "ok": True,
            "fact": fact,
            "quotes": (evidence.quotes if evidence else []),
            "observations": (evidence.observations if evidence else []),
            "her_words": (evidence.her_words if evidence else []),
            "grounded": bool(evidence.grounded) if evidence else False,
        }


def _register_log_routes(
    app: FastAPI, cfg: AppConfig, state: dict[str, Any]
) -> None:
    """Хвост журнала: последние строки, а не весь файл."""

    @app.get("/api/logs")
    async def api_logs(lines: int = 60) -> dict[str, Any]:
        """Хвост лога: последние строки, без чтения файла целиком.

        Лог весит мегабайты, и читать его целиком на каждый запрос панели
        значит грузить в память всё подряд. Поэтому читаем только конец файла.
        """
        wanted = min(max(1, int(lines)), cfg.service.log_tail_max_lines)
        log_file = cfg.paths.logs_dir / "companion.log"
        if not await asyncio.to_thread(log_file.exists):
            return {"lines": []}
        tail = await asyncio.to_thread(tail_lines, log_file, wanted)
        return {"lines": tail}


def _register_health_routes(
    app: FastAPI, cfg: AppConfig, state: dict[str, Any]
) -> None:
    """Диагностика: что живо, что сломано и кто отвечает."""

    @app.get("/api/health")
    async def api_health() -> JSONResponse:
        """Диагностика сервиса: что живо, что сломано и что занимает очередь.

        Раньше здесь было четыре поля, и по ним нельзя было понять, почему
        она молчит: не отвечает ли база, не забит ли вход к моделям, жив ли
        OCR и держит ли CLIP память.
        """
        conn: sqlite3.Connection | None = state.get("conn")
        router: Router | None = state.get("router")
        counters: dict[str, Any] = {}
        db_ok = True
        if conn is not None:
            try:
                counters = await run_db(store.counts, conn)
            except Exception as exc:  # noqa: BLE001 - диагностика не должна падать
                db_ok = False
                log.warning("Счётчики в БД не прочитались: %s", exc)
        started = float(state.get("started_at") or SERVICE_STARTED_AT)
        from ..machine import direct_send, privacy

        privacy_settings = privacy.default_settings()
        direct_send_settings = direct_send.settings_from_policy(cfg.tool_policy)
        payload: dict[str, Any] = {
            "status": "starting" if conn is None else ("ok" if db_ok else "degraded"),
            "version": __version__,
            "time": datetime.now().isoformat(timespec="seconds"),
            "uptime_seconds": round(time.time() - started, 1),
            "counters": counters,
            "db": {"ok": db_ok},
            "queue": router.gate.stats() if router is not None else {},
            "clip": _clip_status(),
            "ocr": _ocr_status(),
            "roles": router.role_stats() if router is not None else {},
            # Приватность зрения: какие окна она не видит. Названия окон
            # здесь не показываются — они и есть личное.
            "privacy": {
                "enabled": privacy_settings.active(),
                "mask": privacy_settings.mask,
                "refuse": privacy_settings.refuse,
                "private_labels": [rule.label for rule in privacy_settings.rules],
            },
            # Прямая отправка снимка в Discord мимо модели: файл уходит, а
            # содержимое она не видит.
            "direct_send": {
                "enabled": direct_send_settings.active(),
                "mask": direct_send_settings.mask,
                "folder": direct_send_settings.folder,
                "repeat_window_seconds": direct_send_settings.repeat_window_seconds,
                "max_delay_seconds": direct_send_settings.max_delay_seconds,
            },
        }
        return JSONResponse(payload)

    @app.get("/api/router/stats")
    async def api_router_stats() -> dict[str, Any]:
        """Подробно про роутер: кто отвечает, сколько съедено квоты, где отказы.

        Тот же набор, что и в панели, но целиком: видно по каждой роли, какая
        модель ответила последней, сколько было вызовов, сколько отказов и
        какого они типа (таймаут, квота, пусто, отказ модели), сколько ушло
        места в общей очереди.
        """
        router: Router | None = state.get("router")
        if router is None:
            return {"status": "starting", "roles": {}, "recent": [], "budget": {}}
        return {
            "status": "ok",
            "roles": router.role_stats(),
            "recent": router.recent_calls(20),
            "budget": _budget_spent(router, cfg),
            "failures": router.failure_stats(),
            "queue": router.gate.stats(),
            "limits": {
                "per_hour": (cfg.models.get("budgets") or {}).get("per_hour") or {},
                "per_day": (cfg.models.get("budgets") or {}).get("per_day") or {},
            },
        }


def _register_service_routes(
    app: FastAPI, cfg: AppConfig, state: dict[str, Any]
) -> None:
    """Управление сервисом: статус, перезапуск, остановка."""

    @app.get("/api/service/status")
    async def api_service_status() -> dict[str, Any]:
        """Статус сервиса: онлайн, uptime, pid, версия.

        Для кнопки «онлайн/офлайн» на панели — чтобы точно знать, куда её
        ставить, и когда стоит нажать «перезапустить».
        """
        started = float(state.get("started_at") or SERVICE_STARTED_AT)
        uptime = time.time() - started
        return {
            "online": True,
            "version": __version__,
            "pid": int(state.get("pid") or os.getpid()),
            "uptime_seconds": round(uptime, 1),
            "uptime": _human_uptime(uptime),
            "host": cfg.service.host,
            "port": cfg.service.port,
            # Просьба о выходе уже принята: сервис доживает свои дни.
            "exit_pending": exit_mode() or "",
        }

    @app.post("/api/service/restart")
    async def api_service_restart() -> dict[str, Any]:
        """Перезапуск сервиса: гасим всё живое и поднимаем заново.

        Новый процесс стартует через pythonw.exe (без окна консоли) и только
        после того, как старый отпустил порт. Раньше новый процесс поднимался
        первым, пока старый ещё держал порт: из-за этого оставался второй
        процесс сервиса, а новый не мог занять порт.
        """
        log.info("Перезапуск сервиса: прошу сервер завершиться и подняться заново")
        mode = request_exit(EXIT_RESTART, cfg.service.shutdown_timeout_seconds * 3)
        return {"ok": True, "mode": mode}

    @app.post("/api/service/stop")
    async def api_service_stop() -> dict[str, Any]:
        """Остановить сервер: graceful shutdown и выход из процесса.

        После этого веб-панель недоступна до ручного запуска через
        start_service.ps1 / start_service.bat / start_service.vbs.
        """
        log.info("Остановка сервера по запросу пользователя")
        mode = request_exit(EXIT_STOP, cfg.service.shutdown_timeout_seconds * 3)
        return {"ok": True, "mode": mode}


def _register_static_routes(
    app: FastAPI, cfg: AppConfig, state: dict[str, Any]
) -> None:
    """Статика: панель, холст и её страница."""

    @app.get("/")
    async def index() -> HTMLResponse:
        # Панель не должна остаться на старой версии: после обновления
        # браузер обязан спросить сервер, а не отдать старый файл из кэша.
        # Версия в ссылках на скрипты и стили — по времени их изменения.
        html = await asyncio.to_thread(_PAGES.read, STATIC_DIR / "index.html")
        html = html.replace("__PANEL_VERSION__", await _panel_version_async())
        return HTMLResponse(html, headers=_NO_CACHE)

    @app.get("/static/{filename}")
    async def static_file(filename: str) -> FileResponse:
        path = (STATIC_DIR / filename).resolve()
        if not await asyncio.to_thread(path.is_file):
            raise HTTPException(status_code=404, detail="not found")
        if STATIC_DIR.resolve() not in path.parents:
            raise HTTPException(status_code=404, detail="not found")
        return FileResponse(path, headers=_NO_CACHE)

    @app.get("/canvas")
    async def canvas_page() -> HTMLResponse:
        """Холст: страница, на которой она рисует.

        Размер холста — из конфига, и подставляется сюда: иначе модель
        рисовала бы по одним координатам, а программа считала бы по другим.
        """
        cfg = load_config()
        width, height = cfg.canvas_size
        html = await asyncio.to_thread(_PAGES.read, STATIC_DIR / "canvas.template.html")
        html = html.replace("__CANVAS_WIDTH__", str(width)).replace(
            "__CANVAS_HEIGHT__", str(height)
        )
        # Последний рисунок подставляется в страницу: после перезагрузки
        # холст не пустой, а тот, который она нарисовала.
        html = html.replace("__SAVED_STROKES__", await asyncio.to_thread(_canvas_saved, cfg))
        return HTMLResponse(html, headers=_NO_CACHE)

    @app.get("/her")
    async def her_page() -> HTMLResponse:
        """Её страница: рабочая вкладка браузера.

        Раньше вкладка висела пустой (about:blank) и выглядела сломанной.
        Теперь здесь видно, чем она занималась, что у неё в проектах и что
        она записала, — и ссылка на холст.
        """
        conn: sqlite3.Connection = state["conn"]
        html = await asyncio.to_thread(_PAGES.read, STATIC_DIR / "her.template.html")
        html = html.replace("__ACTIVITY__", await run_db(_her_activity, conn))
        html = html.replace("__PROJECTS__", await run_db(_her_projects, conn))
        html = html.replace("__KNOWLEDGE__", await run_db(_her_knowledge, conn))
        return HTMLResponse(html, headers=_NO_CACHE)


async def _iter_events(stream: DialogueStream) -> AsyncIterator[Any]:
    while True:
        event = await stream.queue.get()
        yield event
        if event.type in {"done", "error"}:
            break


def get_app() -> FastAPI:
    load_env()
    return create_app()


_ = (set_kv, SessionRegistry, asyncio)  # зависимости используются в других модулях
