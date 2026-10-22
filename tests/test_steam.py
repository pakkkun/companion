"""Проверки Steam: манифесты, профиль, достижения и запуск игры.

Сеть в тестах не трогаем: разбор проверяем на сохранённых ответах, а запуск —
на подменённом `os.startfile`. Живые страницы Steam смотрятся руками, не в
наборе тестов: иначе набор зависит от того, что сегодня лежит на сервере.
"""

from __future__ import annotations

import pytest

from companion.config import SteamConfig, load_config
from companion.db.db import connect, init_db
from companion.tools import steam
from companion.tools.builtin import register_all
from companion.tools.gateway import ToolGateway
from companion.tools.registry import READ, WRITE, Registry

REPO_ROOT = load_config().root
STEAM_ID = "76561198000000001"


@pytest.fixture(autouse=True)
def quiet_config(monkeypatch):
    """Конфиг без личных данных: тесты не зависят от .env и config.yaml."""
    monkeypatch.setattr(steam, "steam_config", lambda: SteamConfig())


def fake_root(tmp_path):
    root = tmp_path / "Steam"
    (root / "steamapps").mkdir(parents=True)
    return root


def add_manifest(root, appid, name, size=0):
    text = (
        '"AppState"\n{\n'
        f'    "appid" "{appid}"\n'
        f'    "name" "{name}"\n'
        f'    "SizeOnDisk" "{size}"\n'
        "}\n"
    )
    (root / "steamapps" / f"appmanifest_{appid}.acf").write_text(text, encoding="utf-8")


def vdf_path(path):
    """Путь в VDF: обратные слэши в нём экранированы, как в файлах Steam."""
    return str(path).replace("\\", "\\\\")


# --- локальные файлы ----------------------------------------------------------


def test_parse_vdf_reads_nested_blocks():
    data = steam.parse_vdf('"AppState" { "appid" "730" "UserConfig" { "language" "russian" } }')
    assert data["AppState"]["appid"] == "730"
    assert data["AppState"]["UserConfig"]["language"] == "russian"


def test_installed_games_come_from_manifests(tmp_path):
    root = fake_root(tmp_path)
    add_manifest(root, 367520, "Hollow Knight", 5 * 2**30)
    add_manifest(root, 1030300, "Hollow Knight: Silksong", 8 * 2**30)

    games = steam.installed_games(root)

    assert [game["appid"] for game in games] == ["367520", "1030300"]
    assert games[0]["name"] == "Hollow Knight"
    assert games[0]["size_gb"] == 5.0
    assert games[1]["size_gb"] == 8.0


def test_library_on_another_drive_is_found(tmp_path):
    """Игры на втором диске видно: Steam сам перечисляет свои библиотеки."""
    main = fake_root(tmp_path)
    add_manifest(main, 367520, "Hollow Knight")
    second = tmp_path / "Games" / "SteamLibrary"
    (second / "steamapps").mkdir(parents=True)
    add_manifest(second, 730, "Counter-Strike 2")
    (main / "steamapps" / "libraryfolders.vdf").write_text(
        '"libraryfolders"\n{\n'
        f'    "0" {{ "path" "{vdf_path(main)}" }}\n'
        f'    "1" {{ "path" "{vdf_path(second)}" }}\n'
        "}\n",
        encoding="utf-8",
    )

    names = {game["name"] for game in steam.installed_games(main)}

    assert names == {"Hollow Knight", "Counter-Strike 2"}


def test_playtime_comes_from_localconfig(tmp_path):
    root = fake_root(tmp_path)
    # В userdata папка называется номером аккаунта, а не SteamID64.
    config = (
        root / "userdata" / str(int(STEAM_ID) - 76561197960265728) / "config" / "localconfig.vdf"
    )
    config.parent.mkdir(parents=True)
    config.write_text(
        '"UserLocalConfigStore"\n{\n'
        '    "Software" { "Valve" { "Steam" { "apps" {\n'
        '        "367520" { "Playtime" "530" "LastPlayed" "1669294753" }\n'
        '        "730" { "Playtime" "0" }\n'
        "    } } } }\n}\n",
        encoding="utf-8",
    )

    usage = steam.playtime(root, STEAM_ID)

    assert usage["367520"]["minutes"] == 530
    assert usage["367520"]["last_played"] == 1669294753
    assert usage["730"]["minutes"] == 0


def test_account_id_converts_steam64():
    assert steam.account_id(STEAM_ID) == str(int(STEAM_ID) - 76561197960265728)
    assert steam.account_id("не число") == ""


def test_owner_prefers_the_recent_account(tmp_path):
    root = fake_root(tmp_path)
    (root / "config").mkdir()
    (root / "config" / "loginusers.vdf").write_text(
        '"users"\n{\n'
        '    "76561198000000002" { "MostRecent" "0" "PersonaName" "Старый" }\n'
        f'    "{STEAM_ID}" {{ "MostRecent" "1" "PersonaName" "Нынешний" }}\n'
        "}\n",
        encoding="utf-8",
    )

    assert steam.owner_id(root) == STEAM_ID


def test_profile_setting_overrides_local_steam(tmp_path, monkeypatch):
    monkeypatch.setattr(
        steam,
        "steam_config",
        lambda: SteamConfig(profile=f"https://steamcommunity.com/profiles/{STEAM_ID}"),
    )
    base, steam_id = steam.profile_base(tmp_path)
    assert base == f"https://steamcommunity.com/profiles/{STEAM_ID}"
    assert steam_id == STEAM_ID


# --- поиск игры и ссылки ------------------------------------------------------


def test_find_games_by_name_and_appid():
    games = [
        {"appid": "367520", "name": "Hollow Knight"},
        {"appid": "1030300", "name": "Hollow Knight: Silksong"},
        {"appid": "730", "name": "Counter-Strike 2"},
    ]

    assert steam.find_games("silksong", games)[0]["appid"] == "1030300"
    assert steam.find_games("hollow knight", games)[0]["appid"] == "367520"
    assert steam.find_games("730", games)[0]["name"] == "Counter-Strike 2"
    assert steam.find_games("ведьмак", games) == []


def test_client_url_knows_tabs_and_games():
    assert steam.client_url("библиотека") == "steam://open/games"
    assert steam.client_url("Профиль") == "steam://url/SteamIDMyProfile"
    assert steam.client_url("магазин", "730") == "steam://store/730"
    assert steam.client_url("игра", "367520") == "steam://nav/games/details/367520"
    assert steam.client_url("неизвестная вкладка") == ""


def test_open_client_starts_only_steam_links(monkeypatch):
    opened: list[str] = []
    monkeypatch.setattr(steam.os, "startfile", lambda url: opened.append(url), raising=False)

    assert steam.open_client("steam://open/games")["ok"] is True
    assert opened == ["steam://open/games"]
    assert steam.open_client("https://example.com")["ok"] is False
    assert opened == ["steam://open/games"]


# --- ответы сообщества --------------------------------------------------------

PROFILE_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<profile>
    <steamID64>76561198000000001</steamID64>
    <steamID><![CDATA[Зера]]></steamID>
    <onlineState>online</onlineState>
    <stateMessage><![CDATA[Играет в Hollow Knight]]></stateMessage>
    <privacyState>public</privacyState>
    <memberSince>July 1, 2017</memberSince>
    <hoursPlayed2Wk>12.5</hoursPlayed2Wk>
    <mostPlayedGames>
        <mostPlayedGame>
            <gameName><![CDATA[Hollow Knight]]></gameName>
            <gameLink><![CDATA[https://steamcommunity.com/app/367520]]></gameLink>
            <hoursPlayed>53.0</hoursPlayed>
        </mostPlayedGame>
    </mostPlayedGames>
</profile>
"""

ACHIEVEMENTS_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<playerstats>
    <privacyState>public</privacyState>
    <game><gameName><![CDATA[Hollow Knight]]></gameName></game>
    <achievements>
        <achievement closed="0">
            <name><![CDATA[Charmed]]></name>
            <description><![CDATA[Приобрести все амулеты]]></description>
            <unlockTimestamp>1669548438</unlockTimestamp>
        </achievement>
        <achievement closed="1">
            <name><![CDATA[Enchanted]]></name>
            <description><![CDATA[Приобрести все амулеты]]></description>
            <unlockTimestamp>1669294753</unlockTimestamp>
        </achievement>
        <achievement closed="1">
            <name><![CDATA[Секрет]]></name>
            <description><![CDATA[Ещё не открыто]]></description>
            <unlockTimestamp>0</unlockTimestamp>
        </achievement>
    </achievements>
</playerstats>
"""


def test_profile_xml_parses_public_profile():
    result = steam.parse_profile_xml(PROFILE_XML, url="https://steamcommunity.com/profiles/1")

    assert result["ok"] is True
    assert result["name"] == "Зера"
    assert result["state"] == "online"
    assert result["message"] == "Играет в Hollow Knight"
    assert result["most_played"][0]["name"] == "Hollow Knight"
    assert result["most_played"][0]["hours"] == "53.0"


def test_closed_profile_is_an_honest_refusal():
    result = steam.parse_profile_xml("<profile><privacyState>private</privacyState></profile>")

    assert result["ok"] is False
    assert "закрыт" in result["reason"]


def test_achievements_are_counted_and_sorted():
    result = steam.parse_achievements_xml(ACHIEVEMENTS_XML, limit=1)

    assert result["ok"] is True
    assert result["game"] == "Hollow Knight"
    assert result["total"] == 3
    assert result["unlocked"] == 2
    assert result["percent"] == 67
    # Недавнее — первым, и только один пункт: лимит из конфига.
    assert [item["name"] for item in result["recent"]] == ["Charmed"]
    assert result["recent"][0]["unlocked_at"] == "2022-11-27"


def test_achievements_page_instead_of_xml_is_refused():
    """CS2 отдаёт HTML вместо XML: лучше честный отказ, чем выдуманные числа."""
    result = steam.parse_achievements_xml("<!DOCTYPE html><html><body>достижения</body></html>")

    assert result["ok"] is False
    assert "не отдал" in result["reason"]


# --- инструменты и разрешения -------------------------------------------------


def test_steam_tools_are_registered():
    registry = register_all(Registry())

    assert registry.get("steam.library").policy == READ
    assert registry.get("steam.profile").policy == READ
    assert registry.get("steam.achievements").policy == READ
    assert registry.get("steam.news").policy == READ
    assert registry.get("steam.open").policy == WRITE
    assert registry.get("steam.launch").policy == WRITE
    # Песочница файлов не должна упираться в Program Files: аргумента path нет.
    assert "path" not in registry.get("steam.launch").schema["properties"]


def make_gateway(tmp_path):
    conn = connect(tmp_path / "gateway.db")
    init_db(conn)
    return ToolGateway(register_all(Registry()), load_config(REPO_ROOT).tool_policy, conn)


def test_steam_actions_need_his_words(tmp_path):
    gateway = make_gateway(tmp_path)

    assert gateway.verbal_requested("steam.launch", "запусти silksong")[0] is True
    assert gateway.verbal_requested("steam.launch", "не запускай игру")[0] is False
    assert gateway.verbal_requested("steam.open", "открой библиотеку")[0] is True
    assert gateway.verbal_requested("steam.open", "")[0] is False
    # Чтение профиля и достижений — без просьбы: это просто взгляд.
    assert gateway.verbal_requested("steam.achievements", "")[0] is True


@pytest.mark.asyncio()
async def test_steam_launch_starts_installed_game(tmp_path, monkeypatch):
    games = [{"appid": "1030300", "name": "Hollow Knight: Silksong", "size_gb": 7.6}]
    opened: list[str] = []
    monkeypatch.setattr(steam, "installed_games", lambda root=None: list(games))
    monkeypatch.setattr(
        steam, "open_client", lambda url: opened.append(url) or {"ok": True, "opened": url}
    )
    gateway = make_gateway(tmp_path)

    result = await gateway.execute(
        "steam.launch", {"game": "silksong"}, user_request="запусти silksong"
    )

    assert result.ok is True
    assert opened == ["steam://rungameid/1030300"]
    assert result.value["name"] == "Hollow Knight: Silksong"


@pytest.mark.asyncio()
async def test_steam_launch_refuses_without_his_request(tmp_path, monkeypatch):
    monkeypatch.setattr(
        steam,
        "installed_games",
        lambda root=None: [{"appid": "730", "name": "Counter-Strike 2", "size_gb": 1.0}],
    )
    gateway = make_gateway(tmp_path)

    result = await gateway.execute("steam.launch", {"game": "counter-strike"})

    assert result.ok is False
    assert "попросит" in result.reason


@pytest.mark.asyncio()
async def test_unknown_game_is_reported_with_what_is_installed(tmp_path, monkeypatch):
    monkeypatch.setattr(
        steam,
        "installed_games",
        lambda root=None: [{"appid": "367520", "name": "Hollow Knight", "size_gb": 5.0}],
    )
    gateway = make_gateway(tmp_path)

    result = await gateway.execute(
        "steam.open", {"page": "игра", "game": "ведьмак"}, user_request="открой игру"
    )

    assert result.ok is True  # инструмент отработал, отказ — внутри
    assert result.value["ok"] is False
    assert "Hollow Knight" in result.value["reason"]
