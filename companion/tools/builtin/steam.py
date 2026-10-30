"""Инструмент Steam: библиотека, статистика, достижения, новости."""

from __future__ import annotations

from typing import Any

from ..registry import READ, WRITE, Registry


def _steam_named(query: str) -> tuple[dict[str, Any] | None, str]:
    """Одна игра по названию или appid. Несколько — честный вопрос."""
    from ..steam import find_games, installed_games

    games = installed_games()
    if not games:
        return None, "не нашла Steam с установленными играми на этой машине"
    text = str(query or "").strip()
    if not text:
        return None, "какую игру? назови её или appid"
    found = find_games(text, games)
    if not found:
        names = ", ".join(game["name"] for game in games[:12])
        return None, f"не нашла «{text}» среди установленных. Есть: {names}"
    if len(found) > 1:
        names = ", ".join(game["name"] for game in found[:8])
        return None, f"под «{text}» подходит несколько игр: {names}. Уточни, какая"
    return found[0], ""


def _register_steam(registry: Registry) -> None:
    """Steam: библиотека, профиль, достижения, новости и запуск игры.

    Клиент умеет переключать вкладки сам — по ссылке steam://, а не кликами
    по пикселям. Установленные игры читаются из манифестов Steam, профиль и
    достижения — из открытых страниц сообщества: она видит настоящие названия
    и числа, а не догадки по снимку экрана.
    """
    _register_steam_library(registry)
    _register_steam_game(registry)
    _register_steam_client(registry)


def _register_steam_library(registry: Registry) -> None:
    """Библиотека Steam и профиль."""

    @registry.tool(
        "steam.library",
        "Мои игры в Steam: что установлено, сколько занимает и сколько наиграно",
        {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "часть названия, если нужна одна игра",
                }
            },
        },
        policy=READ,
        cooldown_s=2.0,
    )
    async def steam_library(query: str = "", **_: Any) -> dict[str, Any]:
        from datetime import UTC, datetime

        from ..steam import find_games, installed_games, playtime

        games = installed_games()
        if not games:
            return {"ok": False, "reason": "не нашла игры Steam на этой машине"}
        usage = playtime()
        for game in games:
            stats = usage.get(game["appid"]) or {}
            minutes = int(stats.get("minutes") or 0)
            game["hours"] = round(minutes / 60, 1)
            stamp = int(stats.get("last_played") or 0)
            game["last_played"] = (
                datetime.fromtimestamp(stamp, UTC).strftime("%Y-%m-%d") if stamp > 0 else ""
            )
        text = str(query or "").strip()
        if text:
            games = find_games(text, games)
            if not games:
                return {"ok": False, "reason": f"не нашла «{text}» среди установленных"}
        return {"ok": True, "count": len(games), "games": games}

    @registry.tool(
        "steam.profile",
        "Мой профиль Steam: ник, статус, сколько играл за две недели, во что больше всего",
        {"type": "object", "properties": {}},
        policy=READ,
        cooldown_s=5.0,
    )
    async def steam_profile(**_: Any) -> dict[str, Any]:
        from ..steam import profile

        return await profile()


def _register_steam_game(registry: Registry) -> None:
    """Достижения и новости по игре."""

    @registry.tool(
        "steam.achievements",
        "Достижения по игре: сколько открыто, сколько всего и какие недавно",
        {
            "type": "object",
            "properties": {
                "game": {
                    "type": "string",
                    "description": "название установленной игры или appid",
                }
            },
            "required": ["game"],
        },
        policy=READ,
        cooldown_s=3.0,
    )
    async def steam_achievements(game: str = "", **_: Any) -> dict[str, Any]:
        from ..steam import achievements

        found, reason = _steam_named(game)
        if found is None:
            return {"ok": False, "reason": reason}
        result = await achievements(found["appid"], _steam_limit("achievements_limit"))
        result["name"] = found["name"]
        return result

    @registry.tool(
        "steam.news",
        "Последние новости и патчи по игре Steam",
        {
            "type": "object",
            "properties": {
                "game": {
                    "type": "string",
                    "description": "название установленной игры или appid",
                }
            },
            "required": ["game"],
        },
        policy=READ,
        cooldown_s=3.0,
    )
    async def steam_news(game: str = "", **_: Any) -> dict[str, Any]:
        from ..steam import news

        found, reason = _steam_named(game)
        if found is None:
            return {"ok": False, "reason": reason}
        result = await news(found["appid"], _steam_limit("news_limit"))
        result["name"] = found["name"]
        return result


def _register_steam_client(registry: Registry) -> None:
    """Вкладки клиента Steam и запуск игры."""

    @registry.tool(
        "steam.open",
        "Открыть вкладку в Steam: библиотеку, магазин, сообщество, друзей, "
        "загрузки, скриншоты, профиль — или страницу игры",
        {
            "type": "object",
            "properties": {
                "page": {
                    "type": "string",
                    "description": "библиотека, магазин, сообщество, друзья, "
                    "загрузки, скриншоты, профиль или игра",
                },
                "game": {
                    "type": "string",
                    "description": "название игры, если открываешь её страницу",
                },
            },
        },
        policy=WRITE,
        cooldown_s=2.0,
    )
    async def steam_open(page: str = "", game: str = "", **_: Any) -> dict[str, Any]:
        from ..steam import client_url, open_client

        appid = ""
        name = ""
        if str(game or "").strip():
            found, reason = _steam_named(game)
            if found is None:
                return {"ok": False, "reason": reason}
            appid, name = found["appid"], found["name"]
        url = client_url(page or ("игра" if appid else ""), appid)
        if not url:
            return {
                "ok": False,
                "reason": f"не знаю такую вкладку: «{page}». Умею: библиотека, магазин, "
                "сообщество, друзья, загрузки, скриншоты, профиль, игра",
            }
        result = open_client(url)
        if result.get("ok") and name:
            result["name"] = name
        return result

    @registry.tool(
        "steam.launch",
        "Запустить установленную игру в Steam",
        {
            "type": "object",
            "properties": {
                "game": {
                    "type": "string",
                    "description": "название установленной игры или appid",
                }
            },
            "required": ["game"],
        },
        policy=WRITE,
        cooldown_s=3.0,
    )
    async def steam_launch(game: str = "", **_: Any) -> dict[str, Any]:
        from ..steam import open_client

        found, reason = _steam_named(game)
        if found is None:
            return {"ok": False, "reason": reason}
        result = open_client(f"steam://rungameid/{found['appid']}")
        if result.get("ok"):
            result["name"] = found["name"]
        return result


def _steam_limit(name: str) -> int:
    """Порог из config.yaml: сколько достижений или новостей показывать."""
    from ...config import load_config

    return int(getattr(load_config().steam, name, 0) or 0)
