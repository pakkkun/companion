"""Приватность зрения: личные окна она не видит.

Проверяем главное: правила лежат в политике, окно по заголовку и по геометрии
даёт отказ, а на кадре личное окно закрывается чёрным до отправки в модель.
"""

from __future__ import annotations

import pytest

from companion.machine import privacy


@pytest.fixture()
def db(tmp_path):
    """Пустая база: инструменту она нужна для журнала."""
    from companion.db.db import connect, init_db

    conn = connect(tmp_path / "privacy.db")
    init_db(conn)
    yield conn
    conn.close()


@pytest.fixture()
def cfg():
    """Настоящий конфиг: правила приватности берутся из его политики."""
    from companion.config import load_config

    return load_config()


def _policy(*rules: dict) -> dict:
    return {
        "machine_observation": {
            "private_windows": {
                "enabled": True,
                "mask": True,
                "refuse": True,
                "cover_ratio": 0.8,
                "rules": list(rules),
            }
        }
    }


DISCORD_RULE = {
    "label": "Discord",
    "title_contains": ["discord"],
    "processes": ["discord.exe", "chrome.exe"],
}
GOOGLE_RULE = {
    "label": "Google",
    "title_contains": ["gmail", "google диск"],
    "processes": ["chrome.exe"],
}


def _settings():
    return privacy.settings_from_policy(_policy(DISCORD_RULE, GOOGLE_RULE))


def _window(title: str, rect: tuple[int, int, int, int], process: str = "chrome.exe"):
    return privacy.WindowInfo(
        hwnd=1,
        title=title,
        class_name="Chrome_WidgetWin_1",
        process=process,
        rect=rect,
    )


def test_the_real_policy_keeps_google_and_discord_private():
    """Правила по умолчанию лежат в политике, а не в коде."""
    from companion.config import load_config

    settings = privacy.settings_from_policy(load_config().tool_policy)
    assert settings.active() is True
    assert privacy.is_private_title(
        "Входящие (3) - user@gmail.com - Google Chrome", settings
    )
    assert privacy.is_private_title("#болото | Гоев ковчег - Discord", settings)
    assert not privacy.is_private_title("CLIP STUDIO PAINT EX", settings)


def test_settings_are_read_from_the_policy():
    """Политика — единственный источник правил."""
    settings = _settings()
    assert len(settings.rules) == 2
    assert settings.rules[0].label == "Discord"
    assert settings.rules[0].matches("#болото - Discord", "discord.exe") is True
    # Заголовок совпал, но процесс другой: это не то окно.
    assert settings.rules[0].matches("#болото - Discord", "notepad.exe") is False


def test_a_private_window_is_refused_by_its_title():
    """В личное окно не смотрят, даже если попросили именно его."""
    settings = _settings()
    reason = privacy.refusal_reason(settings, title="#болото - Discord")
    assert "Discord" in reason
    assert privacy.refusal_reason(settings, title="CLIP STUDIO PAINT EX") == ""


def test_a_private_window_covering_the_frame_is_refused_by_geometry(monkeypatch):
    """Если кадр целиком закрыт личным окном — снимка не будет."""
    settings = _settings()
    monkeypatch.setattr(
        privacy,
        "visible_windows",
        lambda: [_window("Discord", (0, 0, 800, 600), "discord.exe")],
    )
    reason = privacy.refusal_reason(settings, region=(0, 0, 800, 600))
    assert "Discord" in reason
    # Кадр шире окна: закрыта только часть — это не отказ, а маскирование.
    assert privacy.refusal_reason(settings, region=(0, 0, 1600, 600)) == ""


def test_private_windows_are_hidden_from_the_window_list(monkeypatch):
    """Название личного окна — тоже личное: в списке его быть не должно."""
    import companion.machine.verify as verify

    settings = _settings()
    privacy.apply_settings(settings)
    monkeypatch.setattr(
        "companion.machine.screen.list_windows",
        lambda limit=20: [
            {"title": "#болото - Discord"},
            {"title": "CLIP STUDIO PAINT EX"},
        ],
    )
    names = verify.known_windows()
    assert "CLIP STUDIO PAINT EX" in names
    assert not any("Discord" in name for name in names)


def test_the_capture_masks_private_windows(monkeypatch, tmp_path):
    """Личное окно на кадре закрывается чёрным до отправки в модель."""
    from PIL import Image

    import companion.machine.screen as screen_module

    settings = _settings()
    privacy.apply_settings(settings)
    monkeypatch.setattr(
        privacy,
        "visible_windows",
        lambda: [_window("Discord", (10, 10, 20, 20), "discord.exe")],
    )

    def _native(dest, **_kwargs):  # noqa: ANN001, ANN202 - подмена снимка
        Image.new("RGB", (100, 50), (255, 255, 255)).save(dest)
        return True

    monkeypatch.setattr(screen_module, "_capture_native", _native)
    monkeypatch.setattr(screen_module, "IS_WINDOWS", True)
    monkeypatch.setattr(screen_module, "_dpi_awareness", lambda: 2)

    path = screen_module.capture_screen(tmp_path / "shot.png", region=(0, 0, 100, 50))
    assert path is not None
    with Image.open(path) as image:
        assert image.getpixel((15, 15)) == (0, 0, 0)
        assert image.getpixel((80, 40)) == (255, 255, 255)
    assert privacy.last_masked() == 1


def test_a_capture_that_cannot_be_masked_is_thrown_away(monkeypatch, tmp_path):
    """Если закрыть не вышло, кадра не будет: незакрытый он опаснее пустого."""
    import companion.machine.screen as screen_module

    settings = _settings()
    privacy.apply_settings(settings)
    monkeypatch.setattr(
        privacy,
        "visible_windows",
        lambda: [_window("Discord", (0, 0, 100, 50), "discord.exe")],
    )

    def _native(dest, **_kwargs):  # noqa: ANN001, ANN202 - подмена снимка
        dest.write_bytes(b"not a picture")
        return True

    monkeypatch.setattr(screen_module, "_capture_native", _native)
    monkeypatch.setattr(screen_module, "IS_WINDOWS", True)
    monkeypatch.setattr(screen_module, "_dpi_awareness", lambda: 2)

    dest = tmp_path / "shot.png"
    assert screen_module.capture_screen(dest, region=(0, 0, 100, 50)) is None
    assert not dest.exists()


def test_a_capture_without_dpi_awareness_is_thrown_away(monkeypatch, tmp_path):
    """Если окна и кадр считаются в разных системах координат, кадра нет.

    Иначе закрыть личное окно «по нему» не получится, и кадр уйдёт в модель
    открытым.
    """
    from PIL import Image

    import companion.machine.screen as screen_module

    privacy.apply_settings(_settings())
    monkeypatch.setattr(
        privacy,
        "visible_windows",
        lambda: [_window("Discord", (0, 0, 100, 50), "discord.exe")],
    )

    def _native(dest, **_kwargs):  # noqa: ANN001, ANN202 - подмена снимка
        Image.new("RGB", (100, 50), (255, 255, 255)).save(dest)
        return True

    monkeypatch.setattr(screen_module, "_capture_native", _native)
    monkeypatch.setattr(screen_module, "IS_WINDOWS", True)
    monkeypatch.setattr(screen_module, "_dpi_awareness", lambda: 0)

    dest = tmp_path / "shot.png"
    assert screen_module.capture_screen(dest, region=(0, 0, 100, 50)) is None
    assert not dest.exists()


@pytest.mark.asyncio
async def test_screen_look_refuses_a_private_window(db, cfg, monkeypatch):
    """Инструмент не смотрит в личное окно и говорит об этом прямо."""
    import companion.machine.screen as screen_module
    from companion.tools.builtin import register_all
    from companion.tools.registry import Registry

    privacy.apply_settings(_settings())
    monkeypatch.setattr(
        screen_module,
        "active_window_region",
        lambda: ((0, 0, 800, 600), "#болото | Гоев ковчег - Discord"),
    )

    def _capture(*_args, **_kwargs):  # noqa: ANN002, ANN003, ANN202 - снимка быть не должно
        raise AssertionError("снимок личного окна брать нельзя")

    monkeypatch.setattr(screen_module, "capture_screen", _capture)

    registry = register_all(Registry())
    tool = registry.get("screen.look")
    assert tool is not None
    result = await tool.handler(conn=db, ctx={"router": object(), "policy": cfg.tool_policy})

    assert result["ok"] is False
    assert "Discord" in result["reason"]
