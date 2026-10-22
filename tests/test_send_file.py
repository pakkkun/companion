"""Отправка файлов: картинка уходит в личку, и один раз."""

from __future__ import annotations

from pathlib import Path

import pytest

from companion.config import load_config
from companion.db.db import connect, init_db
from companion.tools.builtin import register_all
from companion.tools.gateway import SEND_REPEAT_SECONDS, ToolGateway
from companion.tools.registry import Registry

REPO_ROOT = load_config().root


@pytest.fixture()
def db(tmp_path: Path):
    conn = connect(tmp_path / "s.db")
    init_db(conn)
    yield conn
    conn.close()


@pytest.fixture()
def gateway(db):
    return ToolGateway(register_all(Registry()), load_config(REPO_ROOT).tool_policy, db)


def test_the_same_file_twice_is_refused(gateway):
    """Дубль в личке — это сбой, а не «на всякий случай»."""
    import time

    gateway._sent_files[gateway._send_key({"path": "data/screenshots/shot.png", "friend": "notzer0puck"})] = time.time()
    reason = gateway._send_repeated({"path": "data/screenshots/shot.png", "friend": "notzer0puck"})
    assert reason
    assert "только что отправила" in reason


def test_a_repeat_after_another_send_is_still_a_repeat(gateway):
    """Между двумя одинаковыми файлами могла встать другая отправка."""
    import time

    now = time.time()
    gateway._sent_files[gateway._send_key({"path": "data/screenshots/shot.png", "friend": "notzer0puck"})] = now - 30
    gateway._sent_files[gateway._send_key({"path": "data/downloads/art.webp", "friend": "notzer0puck"})] = now
    reason = gateway._send_repeated({"path": "data/screenshots/shot.png", "friend": "notzer0puck"})
    assert reason


def test_another_file_is_allowed(gateway):
    import time

    gateway._sent_files[gateway._send_key({"path": "data/screenshots/shot.png", "friend": "notzer0puck"})] = time.time()
    assert not gateway._send_repeated(
        {"path": "data/downloads/art.webp", "friend": "notzer0puck"}
    )


def test_another_target_is_allowed(gateway):
    import time

    gateway._sent_files[gateway._send_key({"path": "data/screenshots/shot.png", "friend": "notzer0puck"})] = time.time()
    assert not gateway._send_repeated({"path": "data/screenshots/shot.png", "friend": "другой"})


def test_an_old_send_is_allowed(gateway):
    """Снова отправить тот же файл через несколько минут — можно."""
    import time

    gateway._sent_files[gateway._send_key({"path": "data/screenshots/shot.png", "friend": "notzer0puck"})] = (
        time.time() - SEND_REPEAT_SECONDS - 10
    )
    assert not gateway._send_repeated(
        {"path": "data/screenshots/shot.png", "friend": "notzer0puck"}
    )


def test_the_same_file_in_another_notation_is_a_repeat(gateway):
    """Путь приходит то «data/a/b.jpg», то «data\\\\a\\\\b.jpg» — отправка та же."""
    import time

    gateway._sent_files[gateway._send_key({"path": "data/attachments/x.jpg"})] = time.time()
    reason = gateway._send_repeated({"path": "data\\attachments\\x.jpg"})
    assert reason
    assert "только что отправила" in reason


def test_an_absolute_path_is_the_same_file(gateway):
    """Тот же файл, но путь абсолютный."""
    import time

    gateway._sent_files[gateway._send_key({"path": "data/attachments/x.jpg"})] = time.time()
    absolute = str(Path(gateway.root) / "data" / "attachments" / "x.jpg")
    assert gateway._send_repeated({"path": absolute})


def test_the_repeat_window_is_sane():
    assert 30 <= SEND_REPEAT_SECONDS <= 600
