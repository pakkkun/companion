"""Режим без API: шлюз выключен, чтение через API выключено."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from companion.config import load_config

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_the_api_is_off_by_default():
    """Её аккаунт не должен ходить в API без отдельного решения."""
    cfg = load_config(REPO_ROOT)
    discord = cfg.channel("discord")
    assert discord.use_token is False
    assert discord.use_token_for_reads is False
    assert discord.use_gateway is False


def test_the_browser_is_the_way_in():
    """Окно браузера — основной путь: без него каналу нечем жить."""
    cfg = load_config(REPO_ROOT)
    assert cfg.channel("discord").browser.enabled is True


def test_the_flags_can_be_switched_on_independently():
    """Каждый путь включается сам по себе."""
    cfg = load_config(REPO_ROOT)
    base = cfg.channel("discord")
    only_reads = replace(base, use_token_for_reads=True)
    assert only_reads.use_token_for_reads is True
    assert only_reads.use_gateway is False
    only_gateway = replace(base, use_gateway=True)
    assert only_gateway.use_gateway is True
    assert only_gateway.use_token_for_reads is False
