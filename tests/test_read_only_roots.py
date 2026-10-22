"""Корни «только для чтения»: папка загрузок.

Ключ `read_only_roots` в политике был заведён, но его никто не читал: она не
могла перечислить то, что сама скачала. Теперь читать — можно, писать — нет.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from companion.config import load_config
from companion.db.db import connect, init_db
from companion.tools.builtin import register_all
from companion.tools.gateway import ToolGateway
from companion.tools.registry import Registry

REPO_ROOT = load_config().root


@pytest.fixture()
def db(tmp_path: Path):
    conn = connect(tmp_path / "r.db")
    init_db(conn)
    yield conn
    conn.close()


@pytest.fixture()
def gateway(db):
    return ToolGateway(register_all(Registry()), load_config(REPO_ROOT).tool_policy, db)


def test_the_policy_lists_the_downloads():
    policy = load_config(REPO_ROOT).tool_policy
    assert "data/downloads" in policy["filesystem"]["read_only_roots"]


def test_she_can_read_the_downloads(gateway):
    allowed, reason = gateway.check_path("data/downloads", writable=False)
    assert allowed, reason


def test_she_cannot_write_to_the_downloads(gateway):
    allowed, reason = gateway.check_path("data/downloads/новый.jpg", writable=True)
    assert not allowed
    assert "вне песочницы" in reason


def test_the_sandbox_still_holds(gateway):
    allowed, _ = gateway.check_path("data/companion.db", writable=False)
    assert not allowed


def test_system_paths_stay_closed(gateway):
    allowed, reason = gateway.check_path("C:/Windows/System32/x.dll")
    assert not allowed
    assert "запрещён" in reason
