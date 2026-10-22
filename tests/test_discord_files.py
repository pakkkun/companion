"""Файлы в Discord: что она может отправить и как это происходит.

Отправка файла — это вынос данных с компьютера вовне, поэтому правила жёсткие:
свои файлы (снимки, скачанное) и те, что он назвал сам. Всё остальное — мимо.
"""

from __future__ import annotations

import sqlite3
from dataclasses import replace
from pathlib import Path

import pytest

from companion.config import load_config
from companion.tools.builtin import register_all
from companion.tools.files import (
    attach_roots,
    mentioned_files,
    resolve_sendable,
    save_download,
)
from companion.tools.registry import Registry

CFG = load_config()


# --- правила: что можно отправить ---------------------------------------------


def _root(tmp_path: Path) -> Path:
    (tmp_path / "data" / "screenshots").mkdir(parents=True, exist_ok=True)
    (tmp_path / "data" / "downloads").mkdir(parents=True, exist_ok=True)
    return tmp_path


def _roots(root: Path) -> list[Path]:
    """Папки для отправки — как в политике."""
    return attach_roots(root, CFG.tool_policy)


def test_her_own_screenshot_can_be_sent(tmp_path: Path):
    root = _root(tmp_path)
    shot = root / "data" / "screenshots" / "shot.png"
    shot.write_bytes(b"\x89PNG\r\n\x1a\n")
    target, reason = resolve_sendable(
        "data/screenshots/shot.png", root=root, max_bytes=1024, roots=_roots(root)
    )
    assert target == shot.resolve()
    assert reason == ""


def test_a_file_of_his_named_by_him_can_be_sent(tmp_path: Path):
    root = _root(tmp_path)
    outside = tmp_path / "picture.png"
    outside.write_bytes(b"\x89PNG\r\n\x1a\n")
    target, reason = resolve_sendable(
        str(outside),
        root=root,
        max_bytes=1024,
        roots=_roots(root),
        allowed={outside.resolve()},
    )
    assert target == outside.resolve()
    assert reason == ""


def test_a_file_nobody_mentioned_is_not_sent(tmp_path: Path):
    root = _root(tmp_path)
    outside = tmp_path / "secret.txt"
    outside.write_text("пароль", encoding="utf-8")
    target, reason = resolve_sendable(
        str(outside), root=root, max_bytes=1024, roots=_roots(root)
    )
    assert target is None
    assert "не называл" in reason


def test_a_missing_file_is_not_sent(tmp_path: Path):
    root = _root(tmp_path)
    target, reason = resolve_sendable(
        "data/screenshots/nope.png", root=root, max_bytes=1024, roots=_roots(root)
    )
    assert target is None
    assert reason == "файла нет"


def test_a_heavy_file_is_not_sent(tmp_path: Path):
    root = _root(tmp_path)
    shot = root / "data" / "screenshots" / "big.png"
    shot.write_bytes(b"0" * 100)
    target, reason = resolve_sendable(
        "data/screenshots/big.png", root=root, max_bytes=10, roots=_roots(root)
    )
    assert target is None
    assert "слишком большой" in reason


def test_the_roots_of_sending_are_in_the_policy():
    """Папки для отправки перечислены в политике, а не спрятаны в коде."""
    fs = CFG.tool_policy.get("filesystem") or {}
    assert "data/screenshots" in (fs.get("attach_roots") or [])
    assert "data/downloads" in (fs.get("attach_roots") or [])
    # Песочница файлов при этом — только её папка.
    assert fs.get("sandbox_roots") == ["data/her"]


# --- правила: файлы, которые он назвал -----------------------------------------


def test_the_file_he_named_is_remembered(tmp_path: Path):
    root = _root(tmp_path)
    picture = tmp_path / "Desktop" / "кот.png"
    picture.parent.mkdir(parents=True, exist_ok=True)
    picture.write_bytes(b"\x89PNG\r\n\x1a\n")
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE messages (id INTEGER PRIMARY KEY, role TEXT, text TEXT)")
    conn.execute(
        "INSERT INTO messages (role, text) VALUES (?, ?)",
        ("user", f"скинь мне {picture} пожалуйста"),
    )
    assert picture.resolve() in mentioned_files(conn, root)


def test_nothing_is_remembered_without_his_words(tmp_path: Path):
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE messages (id INTEGER PRIMARY KEY, role TEXT, text TEXT)")
    conn.execute("INSERT INTO messages (role, text) VALUES (?, ?)", ("her", "скинь мне файл"))
    assert mentioned_files(conn, tmp_path) == set()


def test_a_path_with_dots_is_not_a_named_file(tmp_path: Path):
    """«data/her/../../.env» — это не названный файл, а обход песочницы.

    После схлопывания такой путь указывает на настоящий файл с ключами,
    и «он его назвал» превратилось бы в «её можно отправить куда угодно».
    """
    root = _root(tmp_path)
    secret = root / ".env"
    secret.write_text("KEY=1", encoding="utf-8")
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE messages (id INTEGER PRIMARY KEY, role TEXT, text TEXT)")
    conn.execute(
        "INSERT INTO messages (role, text) VALUES (?, ?)",
        ("user", "взгляни на data/her/../../.env"),
    )
    assert secret.resolve() not in mentioned_files(conn, root)


def test_a_file_named_in_another_chat_is_not_named(tmp_path: Path):
    """Чужая реплика из другой беседы не разрешает отправку файла."""
    root = _root(tmp_path)
    picture = tmp_path / "Desktop" / "кот.png"
    picture.parent.mkdir(parents=True, exist_ok=True)
    picture.write_bytes(b"\x89PNG\r\n\x1a\n")
    conn = sqlite3.connect(":memory:")
    conn.execute(
        "CREATE TABLE messages (id INTEGER PRIMARY KEY, role TEXT, text TEXT, "
        "channel TEXT, chat_id TEXT)"
    )
    conn.execute(
        "INSERT INTO messages (role, text, channel, chat_id) VALUES (?, ?, ?, ?)",
        ("user", f"скинь {picture}", "discord", "чужой-канал"),
    )
    found = mentioned_files(conn, root, channel="web", chat_id="local")
    assert picture.resolve() not in found
    # В своей беседе — считается названным.
    own = mentioned_files(conn, root, channel="discord", chat_id="чужой-канал")
    assert picture.resolve() in own


# --- скачивание из интернета ------------------------------------------------------


def test_a_downloaded_file_lands_in_her_folder(tmp_path: Path):
    root = _root(tmp_path)
    path = save_download(b"hello", "картинка? из сети.png", root)
    assert path
    saved = Path(path)
    assert saved.parent == (root / "data" / "downloads").resolve()
    assert saved.read_bytes() == b"hello"
    # Имя из сети не доверяем: никаких «?» и пробелов в имени быть не должно.
    assert "?" not in saved.name


# --- инструменты ------------------------------------------------------------------


class FakeBot:
    """Discord, который только запоминает, что ему отправили."""

    def __init__(self) -> None:
        self.sent: list[dict] = []

    async def send_file(self, **kwargs) -> dict:
        self.sent.append(kwargs)
        return {"ok": True, "source": "его личка", "id": "42", "file": "shot.png"}


@pytest.fixture()
def registry() -> Registry:
    return register_all(Registry())


@pytest.fixture()
def config_in_tmp(monkeypatch, tmp_path: Path):
    """Конфиг с корнем в tmp: тесты не пишут в живую папку данных."""
    import companion.config as config_module

    root = _root(tmp_path)
    monkeypatch.setattr(
        config_module, "load_config", lambda *a, **k: replace(CFG, root=root)
    )
    return root


async def test_send_file_sends_her_own_screenshot(registry, config_in_tmp, tmp_path):
    shot = config_in_tmp / "data" / "screenshots" / "shot.png"
    shot.write_bytes(b"\x89PNG\r\n\x1a\n")
    bot = FakeBot()
    result = await registry.get("discord.send_file").handler(
        path="data/screenshots/shot.png", caption="вот", ctx={"discord": bot}
    )
    assert result["ok"] is True
    assert bot.sent[0]["path"] == str(shot.resolve())
    assert bot.sent[0]["caption"] == "вот"


async def test_send_file_refuses_a_file_of_his_own(registry, config_in_tmp, tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("пароль", encoding="utf-8")
    bot = FakeBot()
    result = await registry.get("discord.send_file").handler(
        path=str(secret), ctx={"discord": bot}
    )
    assert result["ok"] is False
    assert bot.sent == []


async def test_send_file_without_discord_says_so(registry, config_in_tmp):
    shot = config_in_tmp / "data" / "screenshots" / "shot.png"
    shot.write_bytes(b"\x89PNG\r\n\x1a\n")
    result = await registry.get("discord.send_file").handler(
        path="data/screenshots/shot.png", ctx={}
    )
    assert result["ok"] is False


def test_sending_files_is_not_allowed_on_her_own(registry):
    """Отправка файла — только по просьбе: сама она этого не делает."""
    from companion.autonomy.activities import SELF_ACTIVITY

    tool = registry.get("discord.send_file")
    assert tool is not None
    assert tool.policy == "write"
    assert "discord.send_file" not in SELF_ACTIVITY
    policy = CFG.tool_policy.get("autonomy") or {}
    assert "discord.send_file" in (policy.get("forbidden_self_activity") or [])


async def test_web_download_refuses_a_file_address(registry):
    result = await registry.get("web.download").handler(url="file:///C:/Windows/system.ini")
    assert result["ok"] is False


# --- шлюз: решение о файле принимает он ------------------------------------------


@pytest.fixture()
def db(tmp_path):
    from companion.db.db import connect, init_db

    conn = connect(tmp_path / "files.db")
    init_db(conn)
    yield conn
    conn.close()


@pytest.fixture()
def gateway(db, tmp_path):
    """Шлюз с настоящей политикой, но с корнем в tmp."""
    from companion.tools.gateway import ToolGateway

    return ToolGateway(
        register_all(Registry()),
        CFG.tool_policy,
        db,
        audit_enabled=False,
        root=_root(tmp_path),
    )


def test_the_gateway_allows_her_own_file(gateway, tmp_path):
    shot = tmp_path / "data" / "screenshots" / "shot.png"
    shot.write_bytes(b"\x89PNG\r\n\x1a\n")
    allowed, reason = gateway.check_attach_path(str(shot))
    assert allowed is True
    assert reason == ""


def test_the_gateway_refuses_a_file_of_his_own(gateway, tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("пароль", encoding="utf-8")
    allowed, reason = gateway.check_attach_path(str(secret))
    assert allowed is False
    assert "не называл" in reason


def test_the_gateway_allows_the_file_he_named(gateway, db, tmp_path):
    picture = tmp_path / "Desktop" / "кот.png"
    picture.parent.mkdir(parents=True, exist_ok=True)
    picture.write_bytes(b"\x89PNG\r\n\x1a\n")
    db.execute(
        "INSERT INTO messages (ts, channel, chat_id, role, text) "
        "VALUES (datetime('now'), 'discord', '1', ?, ?)",
        ("user", f"скинь мне {picture}"),
    )
    allowed, reason = gateway.check_attach_path(str(picture))
    assert allowed is True
    assert reason == ""


def test_the_gateway_refuses_a_forbidden_place(gateway):
    """Запрещённые системные пути не отправляются даже по его просьбе."""
    allowed, reason = gateway.check_attach_path("C:/Windows/system.ini")
    assert allowed is False
    assert "запрещён" in reason


def test_the_gateway_keeps_the_sandbox_narrow(gateway):
    """Песочница — только её папка: отправка — отдельное правило."""
    assert len(gateway.sandbox_roots) == 1
    assert gateway.sandbox_roots[0].endswith("data\\her")
    assert gateway.attach_roots


async def test_the_gateway_stops_a_foreign_file_before_the_tool(gateway, tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("пароль", encoding="utf-8")
    result = await gateway.execute("discord.send_file", {"path": str(secret)}, ctx={})
    assert result.ok is False
    assert "не называл" in result.reason


async def test_capture_can_cut_a_piece_of_the_screen(registry, monkeypatch, tmp_path):
    """Обрезка: снимок только куска, а не всего рабочего стола."""
    import companion.machine.screen as screen_module

    seen: dict = {}

    def _capture(dest, **kwargs):
        seen.update(kwargs)
        return tmp_path / "shot.png"

    monkeypatch.setattr(screen_module, "capture_screen", _capture)
    monkeypatch.setattr(screen_module, "virtual_screen", lambda: (0, 0, 3456, 1080))
    result = await registry.get("screen.capture").handler(
        x=100, y=200, width=800, height=600, ctx={"policy": CFG.tool_policy}
    )
    assert result["ok"] is True
    assert seen["region"] == (100, 200, 800, 600)
    assert result["region"] == [100, 200, 800, 600]
