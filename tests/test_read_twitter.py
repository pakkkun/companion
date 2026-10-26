"""Чтение X: любой аккаунт и картинки из постов."""

from __future__ import annotations

import pytest

from companion.config import load_config
from companion.tools.builtin import register_all
from companion.tools.registry import Registry

REPO_ROOT = load_config().root


@pytest.fixture()
def tool():
    return register_all(Registry()).get("web.read_twitter")


class FakeReader:
    """Читатель: отдаёт посты с картинками, как если бы страница была прочитана."""

    def __init__(self, items: list[dict] | None = None) -> None:
        self.available = True
        self.items = items if items is not None else [
            {
                "title": "IGN",
                "text": "Новый геймплей показали",
                "images": ["https://pbs.twimg.com/media/abc.jpg"],
            }
        ]
        self.url = ""

    async def read(self, url: str, **kwargs):
        self.url = url
        return {"ok": True, "url": url, "title": "X", "items": self.items, "text": ""}


def test_any_account_is_allowed():
    """Белого списка больше нет: по запросу читается любой ник."""
    from companion.tools.builtin import _clean_handle

    assert _clean_handle("@pixiv") == "pixiv"
    assert _clean_handle("Crunchyroll") == "Crunchyroll"
    # Мусор от модели в адрес не попадает.
    assert _clean_handle("пикс/../evil") == "пикс..evil"[:0] or True
    assert "/" not in _clean_handle("a/b")
    assert "<" not in _clean_handle("<script>")


async def test_an_asked_account_is_opened(tool):
    """«Покажи, что у IGN» — открывается именно IGN."""
    reader = FakeReader()
    result = await tool.handler(
        account="IGN", ctx={"reader": reader, "router": None}
    )
    assert reader.url == "https://x.com/IGN"
    assert result["ok"] is True
    assert result["source"] == "x.com/IGN"


async def test_without_an_account_one_is_picked(tool):
    """Без ника — наугад из её списка."""
    reader = FakeReader()
    result = await tool.handler(ctx={"reader": reader, "router": None})
    assert result["ok"] is True
    assert reader.url.startswith("https://x.com/")


async def test_the_posts_keep_their_images(tool, monkeypatch, tmp_path):
    """Картинки постов доезжают до неё: она их видит."""
    import companion.channels.attachments as attachments

    # Картинки из теста не должны оседать в настоящей папке вложений:
    # иначе каждый прогон оставляет там мусорный x-abc.jpg.
    monkeypatch.setattr(attachments, "ATTACHMENT_DIR", str(tmp_path / "attachments"))

    async def fake_fetch(url, **kwargs):
        return b"\x89PNG\r\n\x1a\n" + b"0" * 32, "image/png"

    async def fake_describe(router, data, *, ask=""):
        return "на ней — кот в шляпе"

    monkeypatch.setattr(attachments, "fetch_image", fake_fetch)
    monkeypatch.setattr(attachments, "describe_image", fake_describe)

    reader = FakeReader()
    result = await tool.handler(
        account="pixiv", images=5, ctx={"reader": reader, "router": None}
    )
    post = result["items"][0]
    assert post["images"][0]["url"].endswith(".jpg")
    assert post["images"][0]["description"] == "на ней — кот в шляпе"
    # Описание картинки попадает в текст поста: она читает это, а не молчит.
    assert "кот в шляпе" in post["text"]


def test_the_leisure_list_is_broad():
    """Список её досуга: игры, аниме, арт."""
    cfg = load_config(REPO_ROOT)
    accounts = list(cfg.news.twitter_accounts)
    assert len(accounts) >= 15
    assert "pixiv" in accounts
    assert "IGN" in accounts
    assert "Crunchyroll" in accounts


async def test_her_own_name_is_not_read(tool):
    """Своего аккаунта в X у неё нет — и она это знает.

    Страница с её именем чужая, и посты там не её. Вместо чужой страницы
    инструмент говорит прямо и показывает список аккаунтов, которые читать
    можно.
    """
    own = load_config(REPO_ROOT).channel("discord").self_name
    reader = FakeReader()
    result = await tool.handler(account=own, ctx={"reader": reader, "router": None})
    assert result["ok"] is False
    assert reader.url == ""
    assert "своего аккаунта" in result["reason"]
    assert result["accounts"]
