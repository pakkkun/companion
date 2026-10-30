"""Снимок экрана, который уходит в Discord мимо модели.

Проверяем главное: файл отправляется и сразу удаляется, в результате нет ни
пути, ни байтов, а папка с кадром недоступна ей — иначе содержимое вернулось
бы к ней через image.look или fs.read.
"""

from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path

import pytest

from companion.machine import direct_send


def _file_info(path: str) -> tuple[bool, int]:
    """Есть ли файл и сколько в нём байтов."""
    exists = os.path.exists(path)
    return exists, os.path.getsize(path) if exists else 0


@pytest.fixture(autouse=True)
def clean_repeat_memory():
    """Память о последних отправках — между тестами не должна мешать."""
    direct_send.reset_state()
    yield
    direct_send.reset_state()


@pytest.fixture()
def db(tmp_path):
    """Пустая база: инструменту она нужна для журнала."""
    from companion.db.db import connect, init_db

    conn = connect(tmp_path / "direct.db")
    init_db(conn)
    yield conn
    conn.close()


@pytest.fixture()
def cfg():
    """Настоящий конфиг: правила прямой отправки берутся из его политики."""
    from companion.config import load_config

    return load_config()


class _Bot:
    """Discord без настоящего браузера: только приём файла."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def send_file(
        self, path="", caption="", chat="", server="", channel="", chat_id=""
    ):
        exists, size = await asyncio.to_thread(_file_info, path)
        self.calls.append(
            {
                "path": str(path),
                "caption": caption,
                "chat": chat,
                "chat_id": chat_id,
                "exists": exists,
                "bytes": size,
            }
        )
        return {"ok": True, "source": "его личка"}


def _fake_capture(monkeypatch, colors=None) -> list[dict]:
    """Подмена снимка: пишем настоящий файл, чтобы его потом удалить.

    colors — цвета по очереди: ими можно изобразить «другой экран», чтобы
    проверить, что повтор считается по содержимому кадра, а не по времени.
    """
    from PIL import Image

    calls: list[dict] = []
    palette = list(colors or [(10, 20, 30)])

    def _capture(dest, **kwargs):
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        color = palette[min(len(calls), len(palette) - 1)]
        Image.new("RGB", (64, 32), color).save(dest)
        calls.append({"dest": dest, "kwargs": kwargs})
        return dest

    monkeypatch.setattr("companion.machine.screen.capture_screen", _capture)
    return calls


# --- политика -----------------------------------------------------------------


def test_the_policy_allows_the_direct_send(cfg):
    """Прямая отправка включена в политике, и это решение пользователя."""
    settings = direct_send.settings_from_policy(cfg.tool_policy)
    assert settings.active() is True
    # Пользователь выбрал: экран уходит как есть, без закрытия личных окон.
    assert settings.mask is False
    assert settings.folder == "data/direct"


def test_the_autonomy_cannot_send_a_screen_by_itself(cfg):
    """Сама она снимок в Discord не отправляет: это решение человека."""
    forbidden = (cfg.tool_policy.get("autonomy") or {}).get("forbidden_self_activity") or []
    assert "screen.send" in forbidden

    from companion.autonomy.activities import SELF_ACTIVITY

    assert "screen.send" not in SELF_ACTIVITY


# --- отправка -----------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_screen_is_sent_and_the_file_is_deleted(cfg, tmp_path, monkeypatch):
    """Файл уходит в Discord и сразу исчезает: на диске его не остаётся."""
    calls = _fake_capture(monkeypatch)
    bot = _Bot()

    result = await direct_send.send_screen(
        bot,
        root=tmp_path,
        policy=cfg.tool_policy,
        caption="вот экран",
    )

    assert result["ok"] is True
    assert result["sent"] is True
    assert len(bot.calls) == 1
    assert bot.calls[0]["exists"] is True
    assert bot.calls[0]["caption"] == "вот экран"
    # Файл удалён после отправки.
    exists, _size = await asyncio.to_thread(_file_info, bot.calls[0]["path"])
    assert exists is False
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_the_result_carries_no_content_and_no_path(cfg, tmp_path, monkeypatch):
    """В результате — только метаданные: содержимое через модель не проходит."""
    _fake_capture(monkeypatch)
    bot = _Bot()

    result = await direct_send.send_screen(bot, root=tmp_path, policy=cfg.tool_policy)

    assert result["ok"] is True
    assert "path" not in result
    assert "image" not in result
    assert "description" not in result
    assert "bytes" in result
    assert "data" not in result
    # Ни байтов, ни куска картинки в результате быть не должно.
    assert not any(isinstance(value, (bytes, bytearray)) for value in result.values())


@pytest.mark.asyncio
async def test_the_screen_is_not_masked_when_the_policy_says_so(cfg, tmp_path, monkeypatch):
    """Маска — решение пользователя, и оно лежит в политике."""
    calls = _fake_capture(monkeypatch)

    await direct_send.send_screen(_Bot(), root=tmp_path, policy=cfg.tool_policy)

    assert calls[0]["kwargs"].get("mask") is False


@pytest.mark.asyncio
async def test_without_discord_it_refuses(cfg, tmp_path, monkeypatch):
    """Нет Discord — отправлять некуда."""
    _fake_capture(monkeypatch)

    result = await direct_send.send_screen(None, root=tmp_path, policy=cfg.tool_policy)

    assert result["ok"] is False
    assert "Discord" in result["reason"]


@pytest.mark.asyncio
async def test_when_disabled_by_policy_it_refuses(cfg, tmp_path, monkeypatch):
    """Политика может выключить прямую отправку целиком."""
    calls = _fake_capture(monkeypatch)
    policy = {
        **cfg.tool_policy,
        "machine_observation": {
            **cfg.tool_policy["machine_observation"],
            "direct_send": {"enabled": False},
        },
    }

    result = await direct_send.send_screen(_Bot(), root=tmp_path, policy=policy)

    assert result["ok"] is False
    assert calls == []


@pytest.mark.asyncio
async def test_the_same_screen_is_not_sent_twice(cfg, tmp_path, monkeypatch):
    """Повтор в ту же беседу — это дубль у человека, а не забота."""
    _fake_capture(monkeypatch)
    bot = _Bot()

    first = await direct_send.send_screen(bot, root=tmp_path, policy=cfg.tool_policy)
    second = await direct_send.send_screen(bot, root=tmp_path, policy=cfg.tool_policy)

    assert first["sent"] is True
    assert second["sent"] is False
    assert len(bot.calls) == 1


@pytest.mark.asyncio
async def test_another_screen_goes_right_away(cfg, tmp_path, monkeypatch):
    """Повтор считается по содержимому кадра: другой экран — не дубль."""
    _fake_capture(monkeypatch, colors=[(10, 20, 30), (200, 100, 50)])
    bot = _Bot()

    first = await direct_send.send_screen(bot, root=tmp_path, policy=cfg.tool_policy)
    second = await direct_send.send_screen(bot, root=tmp_path, policy=cfg.tool_policy)

    assert first["sent"] is True
    assert second["sent"] is True
    assert len(bot.calls) == 2


@pytest.mark.asyncio
async def test_the_default_caption_is_used_when_the_model_gave_none(cfg, tmp_path, monkeypatch):
    """Молчаливый снимок выглядит странно: подпись берётся из политики."""
    _fake_capture(monkeypatch)
    bot = _Bot()

    await direct_send.send_screen(bot, root=tmp_path, policy=cfg.tool_policy)

    settings = direct_send.settings_from_policy(cfg.tool_policy)
    assert bot.calls[0]["caption"] == settings.default_caption
    assert settings.default_caption


@pytest.mark.asyncio
async def test_the_screen_goes_to_the_current_conversation(cfg, tmp_path, monkeypatch):
    """Цель по умолчанию — та беседа, где он сейчас пишет."""
    _fake_capture(monkeypatch)
    bot = _Bot()

    await direct_send.send_screen(
        bot,
        root=tmp_path,
        policy=cfg.tool_policy,
        chat_id="discord:12345",
    )

    assert bot.calls[0]["chat_id"] == "discord:12345"


@pytest.mark.asyncio
async def test_the_delay_is_waited_out(cfg, tmp_path, monkeypatch):
    """«Через 5 секунд» — значит ждать, а не снимать сразу."""
    _fake_capture(monkeypatch)
    bot = _Bot()

    started = time.monotonic()
    await direct_send.send_screen(
        bot,
        root=tmp_path,
        policy=cfg.tool_policy,
        delay_seconds=0.2,
    )
    elapsed = time.monotonic() - started

    assert elapsed >= 0.15
    assert len(bot.calls) == 1


@pytest.mark.asyncio
async def test_the_delay_is_capped_by_the_policy(cfg, tmp_path, monkeypatch):
    """«Через полчаса» — это уже не снимок: ждать столько нельзя."""
    _fake_capture(monkeypatch)
    bot = _Bot()
    policy = {
        **cfg.tool_policy,
        "machine_observation": {
            **cfg.tool_policy["machine_observation"],
            "direct_send": {
                **cfg.tool_policy["machine_observation"]["direct_send"],
                "max_delay_seconds": 0.05,
            },
        },
    }

    started = time.monotonic()
    result = await direct_send.send_screen(
        bot,
        root=tmp_path,
        policy=policy,
        delay_seconds=600,
    )
    elapsed = time.monotonic() - started

    assert result["sent"] is True
    assert elapsed < 5.0


@pytest.mark.asyncio
async def test_one_window_can_be_chosen(cfg, tmp_path, monkeypatch):
    """Можно снять одно окно, а не весь рабочий стол."""
    calls = _fake_capture(monkeypatch)
    bot = _Bot()
    monkeypatch.setattr(
        "companion.machine.screen.find_window", lambda needle: (123, "Discord")
    )
    monkeypatch.setattr(
        "companion.machine.screen.window_rect", lambda hwnd: (10, 20, 300, 400)
    )

    result = await direct_send.send_screen(
        bot,
        root=tmp_path,
        policy=cfg.tool_policy,
        window="Discord",
    )

    assert result["sent"] is True
    assert result["window"] == "Discord"
    assert calls[0]["kwargs"].get("region") == (10, 20, 300, 400)


@pytest.mark.asyncio
async def test_a_missing_window_is_an_honest_refusal(cfg, tmp_path, monkeypatch):
    """Окна нет — снимка нет: отправлять нечего."""
    calls = _fake_capture(monkeypatch)
    bot = _Bot()
    monkeypatch.setattr("companion.machine.screen.find_window", lambda needle: None)

    result = await direct_send.send_screen(
        bot,
        root=tmp_path,
        policy=cfg.tool_policy,
        window="Нет такого",
    )

    assert result["ok"] is False
    assert "не нашлось" in result["reason"]
    assert calls == []
    assert bot.calls == []


@pytest.mark.asyncio
async def test_the_primary_monitor_can_be_chosen(cfg, tmp_path, monkeypatch):
    """Если мониторов два, можно снять только основной."""
    calls = _fake_capture(monkeypatch)
    bot = _Bot()

    result = await direct_send.send_screen(
        bot,
        root=tmp_path,
        policy=cfg.tool_policy,
        primary=True,
    )

    assert result["sent"] is True
    assert calls[0]["kwargs"].get("primary") is True


@pytest.mark.asyncio
async def test_the_file_is_removed_even_if_the_send_failed(cfg, tmp_path, monkeypatch):
    """Неотправленный кадр на диске — лишний риск: убираем в любом случае."""
    calls = _fake_capture(monkeypatch)

    class _Broken:
        async def send_file(self, **_kwargs):
            raise RuntimeError("Discord не отвечает")

    result = await direct_send.send_screen(_Broken(), root=tmp_path, policy=cfg.tool_policy)

    assert result["ok"] is False
    exists, _size = await asyncio.to_thread(_file_info, str(calls[0]["dest"]))
    assert exists is False


# --- папка --------------------------------------------------------------------


def test_the_folder_with_the_screen_is_not_readable_by_her(cfg, tmp_path):
    """Папка с кадром — вне песочницы, папок отправки и папок картинок."""
    folder = direct_send.folder_path(tmp_path, direct_send.settings_from_policy(cfg.tool_policy))
    assert direct_send.folder_is_private(folder, tmp_path, cfg.tool_policy) is True

    for name in ("data/screenshots", "data/attachments", "data/downloads", "data/her"):
        assert (
            direct_send.folder_is_private(tmp_path / name, tmp_path, cfg.tool_policy) is False
        )


# --- инструмент и слова ------------------------------------------------------


def test_the_tool_is_registered():
    """Инструмент есть в реестре и ждёт его слов."""
    from companion.tools.builtin import register_all
    from companion.tools.registry import Registry

    registry = register_all(Registry())
    tool = registry.get("screen.send")
    assert tool is not None
    assert "снимок" in tool.description.casefold()
    # Пути у инструмента нет: файла она не знает и знать не должна.
    assert "path" not in tool.schema.get("properties", {})
    # Окно, монитор и пауза — тоже часть инструмента.
    properties = tool.schema.get("properties", {})
    assert "window" in properties
    assert "primary" in properties
    assert "delay_seconds" in properties


@pytest.mark.asyncio
async def test_it_works_only_when_both_the_action_and_the_subject_are_named(
    db, cfg
):
    """«Отправь» без «снимка» — это не разрешение отправлять снимок."""
    from companion.tools.builtin import register_all
    from companion.tools.gateway import ToolGateway
    from companion.tools.registry import Registry

    gateway = ToolGateway(register_all(Registry()), cfg.tool_policy, db)

    allowed, _ = gateway.verbal_requested("screen.send", "отправь скриншот в дискорд")
    assert allowed is True

    allowed, reason = gateway.verbal_requested("screen.send", "отправь ему фотку")
    assert allowed is False
    assert "сам попросит" in reason

    allowed, _ = gateway.verbal_requested("screen.send", "не отправляй скриншот")
    assert allowed is False

    allowed, _ = gateway.verbal_requested("screen.send", "как дела?")
    assert allowed is False


@pytest.mark.asyncio
async def test_the_tool_sends_the_screen_without_showing_it(db, cfg, tmp_path, monkeypatch):
    """Инструмент отправляет снимок и отдаёт только метаданные."""
    from companion.tools.builtin import register_all
    from companion.tools.registry import Registry

    _fake_capture(monkeypatch)
    bot = _Bot()
    registry = register_all(Registry())
    tool = registry.get("screen.send")
    assert tool is not None

    # Корень — временный: снимок не должен появляться в настоящих data/.
    from dataclasses import replace

    monkeypatch.setattr(
        "companion.config.load_config", lambda *args, **kwargs: replace(cfg, root=tmp_path)
    )

    result = await tool.handler(
        conn=db,
        ctx={
            "discord": bot,
            "policy": cfg.tool_policy,
            "chat_id": "discord:777",
        },
    )

    assert result["ok"] is True
    assert len(bot.calls) == 1
    # Цель — текущая беседа, а не «его личка по умолчанию».
    assert bot.calls[0]["chat_id"] == "discord:777"
    assert "path" not in result
