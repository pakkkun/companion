"""Steam: библиотека, запуск игры, профиль и достижения.

Своё окно у Steam уже есть, и вкладки оно переключает само: вместо кликов по
пикселям открываем `steam://…` — это тот же переход, что и по ссылке.
Установленные игры читаем из манифестов Steam (в том числе с других дисков),
а профиль и достижения — из открытых страниц сообщества. Так она видит
настоящие названия и числа, а не догадки по снимку экрана.

Личное остаётся личным: SteamID берётся из настроек Steam на этой машине или
из `.env`, в конфиг репозитория он не попадает.
"""

from __future__ import annotations

import logging
import os
import re
import time
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx

if TYPE_CHECKING:
    # Тип возврата известен только для проверки: сам конфиг грузится лениво,
    # чтобы не тянуть yaml при каждом импорте инструмента.
    from ..config import SteamConfig

log = logging.getLogger(__name__)

COMMUNITY = "https://steamcommunity.com"
NEWS_API = "https://api.steampowered.com/ISteamNews/GetNewsForApp/v2/"
USER_AGENT = "companion/1.0 (local)"
HTTP_TIMEOUT = 25.0

# Вкладки клиента. По-русски и по-английски: модель не должна искать словарь,
# а человек называет их как ему удобно.
CLIENT_PAGES: dict[str, str] = {
    "библиотека": "steam://open/games",
    "library": "steam://open/games",
    "игры": "steam://open/games",
    "магазин": "steam://open/store",
    "store": "steam://open/store",
    "сообщество": "steam://open/community",
    "community": "steam://open/community",
    "друзья": "steam://open/friends",
    "friends": "steam://open/friends",
    "загрузки": "steam://open/downloads",
    "downloads": "steam://open/downloads",
    "скриншоты": "steam://open/screenshots",
    "screenshots": "steam://open/screenshots",
    "профиль": "steam://url/SteamIDMyProfile",
    "profile": "steam://url/SteamIDMyProfile",
}

# Сколько знаков новости показывать: полный текст патча в промпт не влезет.
NEWS_TEXT_CHARS = 400

# Кэш ответов сообщества: страницы не меняются каждую секунду, а лишние
# запросы Steam встречает пустой страницей.
_CACHE: dict[str, tuple[float, Any]] = {}
CACHE_SECONDS = 60.0


@lru_cache(maxsize=1)
def steam_config() -> SteamConfig:
    from ..config import load_config

    return load_config().steam


# --- локальные файлы Steam ----------------------------------------------------


_VDF_TOKEN = re.compile(r'//[^\n]*|"((?:[^"\\]|\\.)*)"|([{}])')


def parse_vdf(text: str) -> dict[str, Any]:
    """Разобрать Valve Data Format: вложенные словари из строк.

    Полноценный парсер не нужен: в манифестах и localconfig только пары
    «ключ — значение» и блоки в фигурных скобках.
    """
    root: dict[str, Any] = {}
    stack: list[dict[str, Any]] = [root]
    key: str | None = None
    for match in _VDF_TOKEN.finditer(text):
        quoted, brace = match.group(1), match.group(2)
        if brace == "{":
            child: dict[str, Any] = {}
            if key is not None:
                stack[-1][key] = child
            stack.append(child)
            key = None
        elif brace == "}":
            if len(stack) > 1:
                stack.pop()
            key = None
        elif quoted is not None:
            value = quoted.replace('\\"', '"').replace("\\\\", "\\")
            if key is None:
                key = value
            else:
                stack[-1][key] = value
                key = None
    return root


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        log.debug("Steam: не прочитала %s (%s)", path, exc)
        return ""


def steam_root() -> Path | None:
    """Где установлен Steam. Пусто — значит, его на этой машине нет."""
    cfg = steam_config()
    candidates: list[str] = []
    if cfg.root:
        candidates.append(str(cfg.root))
    for name in ("STEAM_ROOT", "STEAM_PATH"):
        value = str(os.environ.get(name) or "").strip()
        if value:
            candidates.append(value)
    candidates += [r"C:\Program Files (x86)\Steam", r"C:\Program Files\Steam"]
    for raw in candidates:
        path = Path(raw)
        if (path / "steamapps").is_dir() or (path / "steam.exe").is_file():
            return path
    return None


def library_roots(root: Path) -> list[Path]:
    """Все папки библиотеки, а не только та, куда Steam ставили по умолчанию."""
    roots = [root]
    data = parse_vdf(_read(root / "steamapps" / "libraryfolders.vdf"))
    folders = data.get("libraryfolders") or data.get("LibraryFolders") or {}
    for key, value in folders.items():
        path = ""
        if isinstance(value, dict):
            path = str(value.get("path") or "").strip()
        elif str(key).isdigit():
            # Старый формат: "1" "D:\\SteamLibrary"
            path = str(value or "").strip()
        if not path:
            continue
        folder = Path(path)
        if folder.is_dir() and folder.resolve() not in {item.resolve() for item in roots}:
            roots.append(folder)
    return roots


def installed_games(root: Path | None = None) -> list[dict[str, Any]]:
    """Установленные игры: имя, appid и размер из манифестов Steam."""
    base = root or steam_root()
    if base is None:
        return []
    games: dict[str, dict[str, Any]] = {}
    for folder in library_roots(base):
        for manifest in sorted((folder / "steamapps").glob("appmanifest_*.acf")):
            state = parse_vdf(_read(manifest)).get("AppState") or {}
            appid = str(state.get("appid") or re.sub(r"\D", "", manifest.stem))
            name = " ".join(str(state.get("name") or "").split())
            if not appid or not name or appid in games:
                continue
            try:
                size = int(str(state.get("SizeOnDisk") or 0))
            except ValueError:
                size = 0
            games[appid] = {
                "appid": appid,
                "name": name,
                "size_gb": round(size / 2**30, 1) if size else 0.0,
            }
    return sorted(games.values(), key=lambda item: item["name"].casefold())


def owner_id(root: Path | None = None) -> str:
    """SteamID64 хозяина: из профиля в настройках или из Steam на этой машине."""
    cfg = steam_config()
    for raw in (cfg.profile, os.environ.get("STEAM_PROFILE", "")):
        found = _steam_id_from(str(raw or ""))
        if found:
            return found
    base = root or steam_root()
    if base is None:
        return ""
    users = parse_vdf(_read(base / "config" / "loginusers.vdf")).get("users") or {}
    if not isinstance(users, dict) or not users:
        return ""
    # Недавний аккаунт важнее первого в списке: за компьютером один человек,
    # но в Steam могли заходить и раньше.
    for steam_id, data in users.items():
        if isinstance(data, dict) and str(data.get("MostRecent") or "") == "1":
            return str(steam_id)
    return str(next(iter(users)))


def _steam_id_from(raw: str) -> str:
    match = re.search(r"(7656\d{13})", str(raw or ""))
    return match.group(1) if match else ""


def profile_base(root: Path | None = None) -> tuple[str, str]:
    """Адрес профиля и SteamID, если он известен."""
    steam_id = owner_id(root)
    if steam_id:
        return f"{COMMUNITY}/profiles/{steam_id}", steam_id
    cfg = steam_config()
    raw = str(cfg.profile or os.environ.get("STEAM_PROFILE") or "").strip().rstrip("/")
    if "steamcommunity.com/" in raw:
        return raw, ""
    if raw and " " not in raw:
        return f"{COMMUNITY}/id/{raw}", ""
    return "", ""


# Папки в userdata названы номером аккаунта, а не SteamID64: это он минус база.
_STEAM64_BASE = 76561197960265728


def account_id(steam_id: str) -> str:
    """Номер аккаунта из SteamID64 — так называется папка в userdata."""
    try:
        return str(int(str(steam_id).strip()) - _STEAM64_BASE)
    except ValueError:
        return ""


def playtime(root: Path | None = None, steam_id: str = "") -> dict[str, dict[str, int]]:
    """Сколько минут наиграно и когда последний раз — по данным самого Steam."""
    base = root or steam_root()
    if base is None:
        return {}
    sid = steam_id or owner_id(base)
    if not sid:
        return {}
    # Steam держит настройки в папке с номером аккаунта; SteamID64 — запасной
    # вариант, если Steam когда-нибудь назовёт папку иначе.
    folders = [base / "userdata" / account_id(sid), base / "userdata" / sid]
    path = next(
        (
            folder / "config" / "localconfig.vdf"
            for folder in folders
            if (folder / "config" / "localconfig.vdf").is_file()
        ),
        None,
    )
    if path is None:
        return {}
    data = parse_vdf(_read(path))
    store = (data.get("UserLocalConfigStore") or {}).get("Software") or {}
    steam = (store.get("Valve") or {}).get("Steam") or {}
    apps = steam.get("apps") or {}
    if not isinstance(apps, dict):
        return {}
    result: dict[str, dict[str, int]] = {}
    for appid, entry in apps.items():
        if not isinstance(entry, dict):
            continue
        try:
            minutes = int(str(entry.get("Playtime") or 0))
            last = int(str(entry.get("LastPlayed") or 0))
        except ValueError:
            continue
        result[str(appid)] = {"minutes": minutes, "last_played": last}
    return result


def find_games(query: str, games: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Найти игру по названию или appid. Несколько совпадений — вернуть все."""
    text = " ".join(str(query or "").split())
    if not text:
        return []
    if text.isdigit():
        return [game for game in games if game["appid"] == text]
    lowered = text.casefold()
    exact = [game for game in games if game["name"].casefold() == lowered]
    if exact:
        return exact
    # Слова в любом порядке: «hollow knight» и «knight hollow» — одна игра.
    words = [word for word in re.split(r"[\s:,.!?«»\"'-]+", lowered) if len(word) > 2]
    scored: list[tuple[int, dict[str, Any]]] = []
    for game in games:
        name = game["name"].casefold()
        if lowered in name:
            scored.append((len(name), game))
        elif words and all(word in name for word in words):
            scored.append((len(name) + 100, game))
    scored.sort(key=lambda item: item[0])
    return [game for _, game in scored]


def client_url(page: str, appid: str = "") -> str:
    """Ссылка, которую понимает клиент Steam: вкладка или страница игры."""
    name = " ".join(str(page or "").split()).casefold()
    if appid:
        if name in ("", "игра", "game", "страница", "details", "библиотека", "library"):
            return f"steam://nav/games/details/{appid}"
        if name in ("магазин", "store", "купить"):
            return f"steam://store/{appid}"
        if name in ("сообщество", "community", "обсуждение", "руководства"):
            return f"steam://url/GameHub/{appid}"
    return CLIENT_PAGES.get(name, "")


def open_client(url: str) -> dict[str, Any]:
    """Открыть ссылку steam:// — клиент сам решает, что показать."""
    if not url.startswith("steam://"):
        return {"ok": False, "reason": "это не ссылка Steam"}
    try:
        os.startfile(url)  # type: ignore[attr-defined]  # только steam://
    except OSError as exc:
        return {"ok": False, "reason": f"Steam не принял ссылку: {exc}"}
    return {"ok": True, "opened": url}


# --- сообщество ---------------------------------------------------------------


def _cached(key: str) -> Any | None:
    hit = _CACHE.get(key)
    if not hit:
        return None
    when, value = hit
    if time.time() - when > CACHE_SECONDS:
        _CACHE.pop(key, None)
        return None
    return value


async def _get(url: str, params: dict[str, Any] | None = None) -> httpx.Response:
    async with httpx.AsyncClient(
        timeout=HTTP_TIMEOUT, follow_redirects=True, headers={"User-Agent": USER_AGENT}
    ) as client:
        return await client.get(url, params=params)


def parse_profile_xml(text: str, url: str = "") -> dict[str, Any]:
    """Профиль из XML сообщества: ник, статус, во что играл больше всего."""
    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        return {"ok": False, "reason": "Steam отдал не профиль: страница не разобралась"}
    if root.tag != "profile":
        return {"ok": False, "reason": "Steam отдал не профиль: страница не разобралась"}
    privacy = (root.findtext("privacyState") or "").strip()
    if privacy and privacy != "public":
        return {
            "ok": False,
            "reason": f"профиль закрыт настройками Steam ({privacy})",
            "url": url,
        }
    played = []
    for item in root.findall("./mostPlayedGames/mostPlayedGame")[:5]:
        played.append(
            {
                "name": (item.findtext("gameName") or "").strip(),
                "link": (item.findtext("gameLink") or "").strip(),
                "hours": (item.findtext("hoursPlayed") or "").strip(),
            }
        )
    return {
        "ok": True,
        "name": (root.findtext("steamID") or "").strip(),
        "steam_id": (root.findtext("steamID64") or "").strip(),
        "state": (root.findtext("onlineState") or "").strip(),
        "message": (root.findtext("stateMessage") or "").strip(),
        "member_since": (root.findtext("memberSince") or "").strip(),
        "hours_2wk": (root.findtext("hoursPlayed2Wk") or "").strip(),
        "most_played": [item for item in played if item["name"]],
        "url": url or (root.findtext("steamID64") or "").strip(),
    }


async def profile() -> dict[str, Any]:
    """Профиль хозяина: то, что открыто всем, без входа в аккаунт."""
    base, _sid = profile_base(steam_root())
    if not base:
        return {
            "ok": False,
            "reason": "не нашла профиль: укажи ссылку в .env (STEAM_PROFILE) или в config.yaml",
        }
    cached = _cached(f"profile:{base}")
    if cached is not None:
        return cached
    try:
        response = await _get(f"{base}/?xml=1")
    except httpx.HTTPError as exc:
        return {"ok": False, "reason": f"сообщество Steam не ответило ({type(exc).__name__})"}
    result = parse_profile_xml(response.text, url=base)
    _CACHE[f"profile:{base}"] = (time.time(), result)
    return result


def parse_achievements_xml(text: str, limit: int = 8) -> dict[str, Any]:
    """Достижения из XML: сколько открыто и какие недавно."""
    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        return {
            "ok": False,
            "reason": "Steam не отдал достижения этой игры списком",
        }
    if root.tag != "playerstats":
        # Вместо списка Steam иногда отдаёт обычную страницу: у CS2 так всегда.
        return {"ok": False, "reason": "Steam не отдал достижения этой игры списком"}
    privacy = (root.findtext("privacyState") or "").strip()
    if privacy and privacy != "public":
        return {"ok": False, "reason": f"достижения скрыты настройками профиля ({privacy})"}
    items = root.findall("./achievements/achievement")
    if not items:
        return {"ok": False, "reason": "у этой игры нет достижений в таком виде"}
    unlocked: list[dict[str, Any]] = []
    for item in items:
        stamp = (item.findtext("unlockTimestamp") or "0").strip()
        try:
            when = int(stamp)
        except ValueError:
            when = 0
        if when <= 0:
            continue
        unlocked.append(
            {
                "name": (item.findtext("name") or "").strip(),
                "description": (item.findtext("description") or "").strip(),
                "unlocked_at": datetime.fromtimestamp(when, UTC).strftime("%Y-%m-%d"),
                "timestamp": when,
            }
        )
    unlocked.sort(key=lambda item: int(item["timestamp"]), reverse=True)
    total = len(items)
    return {
        "ok": True,
        "game": (root.findtext("./game/gameName") or "").strip(),
        "total": total,
        "unlocked": len(unlocked),
        "percent": round(100 * len(unlocked) / total) if total else 0,
        "recent": unlocked[: max(1, int(limit))],
    }


async def achievements(appid: str, limit: int = 8) -> dict[str, Any]:
    base, _sid = profile_base(steam_root())
    if not base:
        return {"ok": False, "reason": "не нашла профиль Steam: укажи его в .env или config.yaml"}
    key = f"achievements:{base}:{appid}"
    cached = _cached(key)
    if cached is not None:
        return cached
    try:
        response = await _get(f"{base}/stats/{appid}/achievements?xml=1")
    except httpx.HTTPError as exc:
        return {"ok": False, "reason": f"сообщество Steam не ответило ({type(exc).__name__})"}
    result = parse_achievements_xml(response.text, limit)
    _CACHE[key] = (time.time(), result)
    return result


async def news(appid: str, limit: int = 3) -> dict[str, Any]:
    """Последние новости и патчи игры: открытый API, без ключа."""
    key = f"news:{appid}:{limit}"
    cached = _cached(key)
    if cached is not None:
        return cached
    try:
        response = await _get(
            NEWS_API, params={"appid": appid, "count": limit, "maxlength": NEWS_TEXT_CHARS}
        )
        payload = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        return {"ok": False, "reason": f"новости не пришли ({type(exc).__name__})"}
    items = ((payload or {}).get("appnews") or {}).get("newsitems") or []
    result = {
        "ok": True,
        "items": [
            {
                "title": str(item.get("title") or "").strip(),
                "date": datetime.fromtimestamp(int(item.get("date") or 0), UTC).strftime(
                    "%Y-%m-%d"
                ),
                "url": str(item.get("url") or "").strip(),
                "text": " ".join(str(item.get("contents") or "").split())[:NEWS_TEXT_CHARS],
            }
            for item in items[: max(1, int(limit))]
        ],
    }
    _CACHE[key] = (time.time(), result)
    return result


__all__ = [
    "CLIENT_PAGES",
    "account_id",
    "achievements",
    "client_url",
    "find_games",
    "installed_games",
    "library_roots",
    "news",
    "open_client",
    "owner_id",
    "parse_achievements_xml",
    "parse_profile_xml",
    "parse_vdf",
    "playtime",
    "profile",
    "profile_base",
    "steam_root",
]
