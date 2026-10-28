"""Сверка прочитанного в инструменте screen.look."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from companion.tools.builtin import register_all
from companion.tools.registry import Registry

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 64


class FakeRouter:
    """Модель зрения: сначала выдумывает сервер, потом отвечает честно."""

    def __init__(self, answers: list[str]) -> None:
        self.answers = list(answers)
        self.prompts: list[str] = []

    async def describe_image(self, role: str, image: bytes, prompt: str) -> str:
        self.prompts.append(prompt)
        if len(self.answers) > 1:
            return self.answers.pop(0)
        return self.answers[0]


class FakeDiscord:
    async def list_servers(self) -> dict[str, Any]:
        return {
            "ok": True,
            "servers": [
                {"server": "Сервер Zera", "channels": [{"channel": "основной"}]},
            ],
        }

    async def list_chats(self) -> dict[str, Any]:
        return {"ok": True, "chats": [{"name": "notzer0puck"}]}


POLICY = {"machine_observation": {"allowed": ["screenshot"]}}


@pytest.fixture()
def tool():
    return register_all(Registry()).get("screen.look")


@pytest.fixture()
def screen(monkeypatch, tmp_path: Path):
    """Снимок экрана — фейковый, чтобы тест не зависел от машины."""
    import companion.machine.screen as screen_mod
    import companion.solo as solo_mod

    def fake_capture(dest, **kwargs):
        path = Path(dest)
        path.write_bytes(PNG)
        return path

    # Снимки — только во временную папку теста: иначе тест пишет мусорные
    # PNG в настоящий data/screenshots и они попадают в чистку и в панель.
    monkeypatch.setattr(solo_mod, "SCREENSHOT_DIR", tmp_path)
    monkeypatch.setattr(screen_mod, "capture_screen", fake_capture)
    monkeypatch.setattr(
        screen_mod, "active_window_region", lambda: ((0, 0, 800, 600), "Окно теста")
    )
    monkeypatch.setattr(
        screen_mod, "list_windows", lambda limit=20: [{"title": "Окно теста"}]
    )
    return tmp_path


async def test_a_made_up_server_is_read_again(tool, screen):
    """Назвала сервер, которого нет — модель перечитывает кадр с подсказкой."""
    router = FakeRouter(
        [
            "Вижу сервер «Your Know» и канал «сверо»",
            "Вижу окно Discord, название сервера не разобрать",
        ]
    )
    result = await tool.handler(
        question="Что видно в окне",
        conn=None,
        ctx={"router": router, "discord": FakeDiscord(), "policy": POLICY},
    )
    # Подсказка с настоящими именами ушла во второй запрос.
    assert len(router.prompts) == 2
    assert "Your Know" in router.prompts[1]
    assert "Сервер Zera" in router.prompts[1]
    assert "Your Know" not in result["description"]


async def test_the_look_asks_about_clothes(tool, screen):
    """Одежда на кадре — часть описания: без неё нагота молчит."""
    router = FakeRouter(["Вижу окно Discord, переписка"])
    await tool.handler(
        question="Что видно в окне",
        conn=None,
        ctx={"router": router, "discord": FakeDiscord(), "policy": POLICY},
    )
    assert any("одет" in prompt for prompt in router.prompts)


async def test_a_clean_answer_is_not_read_again(tool, screen):
    """Нет выдумки — второй запрос не делаем: бюджет зрения не безграничен."""
    router = FakeRouter(["Вижу окно Discord, переписка"])
    result = await tool.handler(
        question="Что видно в окне",
        conn=None,
        ctx={"router": router, "discord": FakeDiscord(), "policy": POLICY},
    )
    assert len(router.prompts) == 1
    assert result["suspects"] == []
