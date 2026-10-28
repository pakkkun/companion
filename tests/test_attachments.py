"""Вложения: картинка в беседе должна доехать до неё словами.

Без разбора вложений сообщение с картинкой выглядит пустым, и она отвечает
«не вижу, что прислали». Проверяем, что вложение собирается, качается,
разглядывается и попадает в разговор текстом.
"""

from __future__ import annotations

import asyncio

import httpx
import pytest

from companion.channels import attachments as att

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32


class FakeRouter:
    """Роутер-заглушка: смотрит на картинку и отвечает заранее."""

    def __init__(self, answer: str = "на картинке бинго-лист") -> None:
        self.answer = answer
        self.seen: list[bytes] = []
        self.roles: list[str] = []

    async def describe_image(self, role: str, image: bytes, prompt: str, params=None) -> str:  # noqa: ANN001
        self.seen.append(image)
        self.roles.append(role)
        return self.answer


def test_description_uses_its_own_role():
    """Подробное описание живёт в своей роли: у неё свой бюджет и модель."""
    router = FakeRouter()
    text = asyncio.run(att.describe_image(router, PNG))
    assert text
    assert router.roles == [att.ROLE_DESCRIBE]


# --- сбор вложений -----------------------------------------------------------


def test_attachments_are_read_from_the_api_message():
    """У сообщения Discord есть список вложений: у каждого адрес, имя и тип."""
    message = {
        "attachments": [
            {
                "url": "https://cdn.discordapp.com/attachments/1/2/image.png?ex=1",
                "filename": "image.png",
                "content_type": "image/png",
                "width": 877,
                "height": 1280,
            }
        ]
    }
    items = att.from_message(message)
    assert len(items) == 1
    assert items[0].filename == "image.png"
    assert items[0].is_image is True
    assert items[0].width == 877


def test_file_is_not_an_image():
    """Документ — не картинка: её не надо показывать модели как зрение."""
    items = att.from_message(
        {
            "attachments": [
                {
                    "url": "https://cdn.discordapp.com/attachments/1/2/list.pdf",
                    "filename": "list.pdf",
                    "content_type": "application/pdf",
                }
            ]
        }
    )
    assert items[0].is_image is False


def test_image_without_type_is_recognised_by_name():
    """Типа нет — смотрим на имя файла."""
    items = att.from_message(
        {"attachments": [{"url": "https://x/attachments/1/2/photo.jpg", "filename": "photo.jpg"}]}
    )
    assert items[0].is_image is True


def test_dom_keeps_only_attachments():
    """В окне браузера у картинок есть адрес — но у аватарок он другой."""
    entry = {
        "images": [
            "https://cdn.discordapp.com/attachments/42/77/image.png?ex=1",
            "https://cdn.discordapp.com/avatars/42/abc.png",
            "https://cdn.discordapp.com/emojis/42/1.gif",
        ]
    }
    items = att.from_dom(entry)
    assert len(items) == 1
    assert "image.png" in items[0].filename


def test_dom_accepts_media_host():
    """В окне Discord картинка часто отдаётся через media-прокси.

    media.discordapp.net умеет резать вложение под размер окна, поэтому в
    разметке стоит именно он. Раньше такой адрес отбрасывался, и картинка
    молча не доезжала.
    """
    items = att.from_dom(
        {"images": ["https://media.discordapp.net/attachments/42/77/image.png?width=400"]}
    )
    assert len(items) == 1
    assert items[0].filename == "image.png"
    assert items[0].is_image is True


def test_dom_accepts_extensionless_image():
    """У вложения может не быть расширения: тогда тип проверяет скачивание."""
    items = att.from_dom(
        {"images": ["https://media.discordapp.net/attachments/42/77/x-HVJO915WEAAY5T6"]}
    )
    assert len(items) == 1
    assert items[0].is_image is True


def test_dom_rejects_foreign_attachment_url():
    """Чужой сайт с путём /attachments/ — не вложение Discord."""
    items = att.from_dom(
        {"images": ["https://evil.example/attachments/42/77/image.png"]}
    )
    assert items == []


# --- загрузка из веб-чата -----------------------------------------------------


def test_upload_type_is_taken_from_bytes_not_headers():
    """Браузер может назвать файл картинкой, а внутри лежать HTML."""
    assert att.sniff_image_kind(PNG) == "image/png"
    assert att.sniff_image_kind(b"\xff\xd8\xff" + b"0" * 8) == "image/jpeg"
    assert att.sniff_image_kind(b"<html>not an image</html>") == ""


def test_upload_without_suffix_gets_one(monkeypatch, tmp_path):
    """У скриншота из буфера может не быть имени — расширение нужно для показа."""
    monkeypatch.setattr(att, "ATTACHMENT_DIR", str(tmp_path / "attachments"))
    saved = att.save_upload(PNG, "screenshot")
    assert saved.endswith("screenshot.png")
    assert (tmp_path / "attachments" / "screenshot.png").exists()


def test_upload_rejects_non_image(monkeypatch, tmp_path):
    """Не картинку не сохраняем: иначе её потом попытаются показать как image."""
    monkeypatch.setattr(att, "ATTACHMENT_DIR", str(tmp_path / "attachments"))
    assert att.save_upload(b"<script>alert(1)</script>", "evil.png") == ""
    assert not (tmp_path / "attachments").exists()


# --- скачивание ---------------------------------------------------------------


@pytest.mark.asyncio
async def test_image_is_downloaded():
    """Картинка качается и отдаётся байтами."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=PNG, headers={"content-type": "image/png"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        fetched = await att.fetch_image("https://cdn.discordapp.com/attachments/1/2/i.png", client=client)
    assert fetched is not None
    data, kind = fetched
    assert data == PNG
    assert kind == "image/png"


@pytest.mark.asyncio
async def test_non_image_is_not_passed_to_the_model():
    """По ссылке может лежать не картинка: такое модели показывать нельзя."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"<html>", headers={"content-type": "text/html"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        fetched = await att.fetch_image("https://example.com/page", client=client)
    assert fetched is None


@pytest.mark.asyncio
async def test_lying_content_type_is_not_trusted():
    """Заголовок может врать: под image/png приходит HTML — модели не показываем."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"<html>", headers={"content-type": "image/png"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        fetched = await att.fetch_image("https://example.com/fake.png", client=client)
    assert fetched is None


@pytest.mark.asyncio
async def test_failed_download_is_not_a_crash():
    """Сеть отвалилась — это не повод ронять разговор."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        fetched = await att.fetch_image("https://example.com/gone.png", client=client)
    assert fetched is None


# --- описание -----------------------------------------------------------------


@pytest.mark.asyncio
async def test_picture_is_described_in_words(monkeypatch, tmp_path):
    """Картинка превращается в текст: он остаётся в истории разговора."""
    monkeypatch.setattr(att, "ATTACHMENT_DIR", str(tmp_path / "attachments"))

    async def fake_fetch(url, **kwargs):  # noqa: ANN001, ANN202
        return PNG, "image/png"

    monkeypatch.setattr(att, "fetch_image", fake_fetch)
    router = FakeRouter()
    items = att.from_message(
        {
            "attachments": [
                {
                    "url": "https://cdn.discordapp.com/attachments/1/2/image.png",
                    "filename": "image.png",
                    "content_type": "image/png",
                }
            ]
        }
    )
    pictures = await att.describe_attachments(router, items)
    assert len(pictures) == 1
    assert "бинго-лист" in pictures[0]["note"]
    assert router.seen == [PNG]
    # Картинка осталась на диске: её можно посмотреть и позже.
    assert list((tmp_path / "attachments").glob("*"))


@pytest.mark.asyncio
async def test_picture_comes_to_the_model_itself(monkeypatch, tmp_path):
    """Картинка уходит в модель целиком: она смотрит сама, а не читает пересказ."""
    monkeypatch.setattr(att, "ATTACHMENT_DIR", str(tmp_path / "attachments"))

    async def fake_fetch(url, **kwargs):  # noqa: ANN001, ANN202
        return PNG, "image/png"

    monkeypatch.setattr(att, "fetch_image", fake_fetch)
    items = att.from_message(
        {
            "attachments": [
                {
                    "url": "https://cdn.discordapp.com/attachments/1/2/image.png",
                    "filename": "image.png",
                    "content_type": "image/png",
                }
            ]
        }
    )
    pictures = await att.describe_attachments(FakeRouter(), items)
    picture = att.as_picture(pictures)
    assert picture is not None
    # Модель получает саму картинку, а не только слова о ней.
    assert picture["data"] == PNG
    # Короткая пометка — чтобы она знала, что перед ней картинка.
    assert picture["mark"] == "[картинка image.png]"
    assert "бинго-лист" in picture["note"]


@pytest.mark.asyncio
async def test_unknown_file_is_mentioned_by_name():
    """Файл она не открывает, но должна знать, что он пришёл."""
    items = att.from_message(
        {
            "attachments": [
                {
                    "url": "https://cdn.discordapp.com/attachments/1/2/plan.pdf",
                    "filename": "plan.pdf",
                    "content_type": "application/pdf",
                }
            ]
        }
    )
    pictures = await att.describe_attachments(FakeRouter(), items)
    assert "plan.pdf" in pictures[0]["note"]
    # Не картинка — показывать модели нечего.
    assert pictures[0]["data"] == b""


@pytest.mark.asyncio
async def test_silent_model_leaves_no_invention(monkeypatch, tmp_path):
    """Модель молчит — значит, описывать нечего. Выдумывать нельзя."""
    monkeypatch.setattr(att, "ATTACHMENT_DIR", str(tmp_path / "attachments"))

    async def fake_fetch(url, **kwargs):  # noqa: ANN001, ANN202
        return PNG, "image/png"

    monkeypatch.setattr(att, "fetch_image", fake_fetch)
    router = FakeRouter(answer="")
    items = att.from_message(
        {
            "attachments": [
                {
                    "url": "https://cdn.discordapp.com/attachments/1/2/i.png",
                    "filename": "i.png",
                    "content_type": "image/png",
                }
            ]
        }
    )
    pictures = await att.describe_attachments(router, items)
    assert "не разглядела" in pictures[0]["note"]
    # Сама картинка при этом есть: её модель всё равно увидит глазами.
    assert pictures[0]["data"] == PNG


@pytest.mark.asyncio
async def test_saved_picture_can_be_looked_at_again(monkeypatch, tmp_path):
    """Сохранённую картинку можно рассмотреть ещё раз — по пути к файлу."""
    monkeypatch.setattr(att, "ATTACHMENT_DIR", str(tmp_path / "attachments"))
    folder = tmp_path / "attachments"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "image.png").write_bytes(PNG)

    saved = att.read_saved_image(str(folder / "image.png"))
    assert saved is not None
    data, kind = saved
    assert data == PNG
    assert kind == "image/png"


def test_saved_picture_is_not_read_from_anywhere(monkeypatch, tmp_path):
    """Читать можно только из папки вложений: путь не должен быть лазейкой."""
    monkeypatch.setattr(att, "ATTACHMENT_DIR", str(tmp_path / "attachments"))
    secret = tmp_path / "secret.txt"
    secret.write_text("секрет", encoding="utf-8")
    assert att.read_saved_image(str(secret)) is None


# --- инструмент ---------------------------------------------------------------


@pytest.mark.asyncio
async def test_image_look_tool_describes_the_picture(monkeypatch, tmp_path):
    """Инструмент image.look: посмотреть на картинку по адресу."""
    from companion.config import load_config
    from companion.db.db import connect, init_db
    from companion.tools.builtin import register_all
    from companion.tools.registry import Registry

    monkeypatch.setattr(att, "ATTACHMENT_DIR", str(tmp_path / "attachments"))

    async def fake_fetch(url, **kwargs):  # noqa: ANN001, ANN202
        return PNG, "image/png"

    monkeypatch.setattr(att, "fetch_image", fake_fetch)
    conn = connect(tmp_path / "s.db")
    init_db(conn)
    try:
        cfg = load_config()
        registry = register_all(Registry())
        tool = registry.get("image.look")
        assert tool is not None, "инструмент должен быть зарегистрирован"
        router = FakeRouter()
        result = await tool.handler(
            url="https://cdn.discordapp.com/attachments/1/2/image.png",
            conn=conn,
            ctx={"router": router, "policy": cfg.tool_policy},
        )
    finally:
        conn.close()
    assert result["ok"] is True
    assert "бинго-лист" in result["description"]


@pytest.mark.asyncio
async def test_image_look_tool_obeys_the_policy(monkeypatch, tmp_path):
    """Смотреть можно не всегда: политика решает."""
    from companion.tools.builtin import register_all
    from companion.tools.registry import Registry

    registry = register_all(Registry())
    tool = registry.get("image.look")
    assert tool is not None
    result = await tool.handler(
        url="https://cdn.discordapp.com/attachments/1/2/image.png",
        conn=None,
        ctx={"policy": {"machine_observation": {"allowed": []}}},
    )
    assert result["ok"] is False
    assert "запрещено" in result["reason"]


@pytest.mark.asyncio
async def test_image_look_tool_wants_an_address():
    """Без адреса смотреть не на что."""
    from companion.tools.builtin import register_all
    from companion.tools.registry import Registry

    registry = register_all(Registry())
    tool = registry.get("image.look")
    assert tool is not None
    result = await tool.handler(url="", conn=None, ctx={"policy": {}})
    assert result["ok"] is False
