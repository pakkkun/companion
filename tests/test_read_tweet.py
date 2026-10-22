"""Чтение поста X по ссылке.

X гостю отдаёт страницу аккаунта вместо поста, и картинка не подгружается.
Эмбеддер отдаёт тот же пост целиком: текст, автор, дата и адрес картинки.
"""

from __future__ import annotations

import pytest

from companion.tools.builtin import _tweet_from_url, register_all
from companion.tools.registry import Registry


def test_the_link_is_parsed():
    assert _tweet_from_url("https://x.com/Seed0fl1ght/status/2111211119046168590?s=20") == (
        "Seed0fl1ght",
        "2111211119046168590",
    )
    assert _tweet_from_url("https://twitter.com/foo/status/123") == ("foo", "123")
    assert _tweet_from_url("x.com/foo/status/9") == ("foo", "9")


def test_a_profile_is_not_a_post():
    assert _tweet_from_url("https://x.com/foo") is None
    assert _tweet_from_url("") is None
    assert _tweet_from_url("https://example.com/a/b") is None


def test_the_tool_is_registered():
    registry = register_all(Registry())
    tool = registry.get("web.read_tweet")
    assert tool is not None
    assert "url" in tool.schema.get("properties", {})


@pytest.mark.asyncio
async def test_a_plain_link_is_refused():
    registry = register_all(Registry())
    tool = registry.get("web.read_tweet")
    assert tool is not None
    result = await tool.handler(url="https://example.com/a", ctx={})
    assert result["ok"] is False
    assert "пост" in result["reason"]


@pytest.mark.asyncio
async def test_a_broken_link_is_not_a_crash():
    registry = register_all(Registry())
    tool = registry.get("web.read_tweet")
    assert tool is not None
    result = await tool.handler(url="https://x.com/foo/status/1", ctx={})
    # Сети может не быть — это не повод упасть.
    assert isinstance(result, dict)
    assert "ok" in result


def test_the_describe_argument_takes_a_question_or_a_flag():
    """Модель понимает «описать картинку» и как вопрос, и как да/нет."""
    registry = register_all(Registry())
    tool = registry.get("web.read_tweet")
    assert tool is not None
    spec = tool.schema["properties"]["describe"]
    assert "string" in spec["type"]
    assert "boolean" in spec["type"]
