"""Вложения в беседе: картинки, которые прислали.

Discord отдаёт вложение файлом, а не текстом: у сообщения есть список
attachments с адресом, именем и типом. Без разбора вложений сообщение с
картинкой выглядит пустым — и она решает, что ей ничего не прислали, и
отвечает «не вижу, что прислали».

Здесь три вещи: собрать вложения из сообщения, скачать картинку и
превратить её в текст через модель со зрением. Тот же путь использует
инструмент `image.look`: посмотреть на картинку, адрес которой известен.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from ..config import REPO_ROOT
from ..machine.screen import PEOPLE_RULES

log = logging.getLogger(__name__)

# Сколько весит максимальная картинка. Больше — не качаем: это уже не
# «картинка в беседе», а файл.
MAX_IMAGE_BYTES = 8 * 1024 * 1024
# Как долго ждать скачивания.
DOWNLOAD_TIMEOUT_S = 30.0

IMAGE_TYPES = {
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/gif",
    "image/webp",
    "image/bmp",
    "image/avif",
}

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".avif")

# Расширение по настоящему содержимому файла: браузер присылает имя, но тип
# в заголовке можно подделать. Для показа картинки важны именно байты.
_SUFFIX_BY_KIND = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/gif": ".gif",
    "image/webp": ".webp",
    "image/bmp": ".bmp",
    "image/avif": ".avif",
}

# Discord отдаёт вложения и через cdn, и через media-прокси: media умеет
# резать картинку под размер окна, поэтому в разметке чаще стоит он.
DISCORD_MEDIA_HOSTS = ("cdn.discordapp.com", "media.discordapp.net")
DISCORD_MEDIA_SUFFIXES = (".discordapp.com", ".discordapp.net")
# Пути, по которым видно, что это вложение, а не аватарка или эмодзи.
ATTACHMENT_PATH_MARKS = ("/attachments/", "/stickers/", "/external/")

_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")

# Куда складывать то, что она посмотрела. Вне git: это личное.
ATTACHMENT_DIR = "data/attachments"

# Папки с её собственными картинками: вложения и снимки экрана. Их она
# может пересматривать — это то же самое, что смотреть экран заново.
SCREENSHOT_DIR = "data/screenshots"


def image_dirs() -> tuple[str, ...]:
    """Папки, из которых можно перечитать картинку."""
    return (ATTACHMENT_DIR, SCREENSHOT_DIR)


def absolute_path(path: str) -> Path:
    """Путь к файлу: относительный — от корня репозитория.

    Раньше относительный путь разбирался от текущего каталога, и память о
    картинках зависела от того, откуда запустили сервис: из папки проекта
    картинка читалась, а из Планировщика — нет.
    """
    target = Path(str(path or ""))
    if target.is_absolute():
        return target
    return REPO_ROOT / target

DESCRIBE_ASK = (
    "Опиши эту картинку по-русски: что на ней изображено, какой текст на ней "
    "написан (перепиши важное дословно) и что это значит. Если узнаёшь "
    "персонажа, серию, игру, фильм, место или стиль — назови их, но только "
    "если действительно узнаёшь; если сомневаешься, напиши «похоже на», а не "
    "выдавай догадку за факт. Отвечай обычным текстом, без разметки и "
    "заголовков. Если это таблица, список или документ — перепиши пункты. Не "
    "выдумывай того, чего на картинке нет. Если текст мелкий или размытый и "
    "прочитать его не вышло — так и напиши «неразборчиво», вместо того чтобы "
    "догадываться. "
    + PEOPLE_RULES
)

# Роль для подробного описания картинки. Отдельная от vision: промпт здесь
# длинный, и minimax на нём уходит в размышления на минуты, а nemotron на
# тех же кадрах отвечает за десятки секунд (см. models.yaml).
ROLE_DESCRIBE = "vision_describe"

# Сколько места описание занимает в разговоре: длинный пересказ всё равно
# полезнее, чем ничего, но в контекст он должен влезать.
DESCRIPTION_LIMIT = 2000


@dataclass
class Attachment:
    """Вложение: адрес, имя и что это за файл."""

    url: str
    filename: str = ""
    content_type: str = ""
    width: int = 0
    height: int = 0
    size: int = 0

    @property
    def is_image(self) -> bool:
        """Картинка ли это: по типу, а если типа нет — по имени файла."""
        kind = (self.content_type or "").split(";")[0].strip().lower()
        if kind:
            return kind in IMAGE_TYPES or kind.startswith("image/")
        name = (self.filename or self.url.split("?")[0]).lower()
        return name.endswith(IMAGE_SUFFIXES)

    @property
    def label(self) -> str:
        """Как назвать вложение в тексте."""
        return self.filename or self.url.rsplit("/", 1)[-1].split("?")[0] or "картинка"


def is_discord_attachment_url(url: str) -> bool:
    """Адрес вложения Discord, а не аватарки, эмодзи или чужого сайта.

    В окне Discord картинка может быть отдана и с ``cdn.discordapp.com``, и с
    ``media.discordapp.net``. Аватарки и эмодзи лежат по другим путям, их
    показывать модели нельзя. Чужие сайты тоже не берём: скачивание по
    произвольной ссылке из переписки — это уже не «посмотреть вложение».
    """
    try:
        parsed = urlparse(str(url or "").strip())
    except ValueError:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    host = (parsed.hostname or "").lower()
    if host not in DISCORD_MEDIA_HOSTS and not host.endswith(DISCORD_MEDIA_SUFFIXES):
        return False
    path = parsed.path or ""
    if any(mark in path for mark in ("/avatars/", "/emojis/", "/icons/")):
        return False
    return any(mark in path for mark in ATTACHMENT_PATH_MARKS)


def from_message(message: dict[str, Any]) -> list[Attachment]:
    """Вложения из сообщения API Discord."""
    out: list[Attachment] = []
    for item in message.get("attachments") or []:
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or item.get("proxy_url") or "").strip()
        if not url.startswith("http"):
            continue
        out.append(
            Attachment(
                url=url,
                filename=str(item.get("filename") or ""),
                content_type=str(item.get("content_type") or ""),
                width=int(item.get("width") or 0),
                height=int(item.get("height") or 0),
                size=int(item.get("size") or 0),
            )
        )
    return out


def from_dom(entry: dict[str, Any]) -> list[Attachment]:
    """Картинки из окна браузера: там у сообщения есть только адреса.

    Адрес вытаскивает сам скрипт в окне: только вложения, без аватарок.
    У таких адресов нет имени файла и типа, поэтому картинку определяем по
    пути: если расширения нет, пробуем скачать и посмотреть на content-type.
    """
    out: list[Attachment] = []
    for url in entry.get("images") or []:
        text = str(url or "").strip()
        if not is_discord_attachment_url(text):
            continue
        name = text.split("?")[0].rsplit("/", 1)[-1]
        # Скрипт в окне уже отобрал только картинки. У вложения без
        # расширения иначе is_image вернул бы False, и картинка молча
        # превратилась бы в «файл, который не открывают».
        content_type = "" if Path(name).suffix else "image/*"
        out.append(Attachment(url=text, filename=name, content_type=content_type))
    return out


async def fetch_image(
    url: str, *, client: Any = None, max_bytes: int = MAX_IMAGE_BYTES
) -> tuple[bytes, str] | None:
    """Скачать картинку. Возвращает байты и тип, либо None.

    None — это не картинка, не скачалось или слишком большая: молча отдавать
    такое модели нельзя, она бы описала то, чего не видела.
    """
    import httpx

    own = client is None
    if own:
        client = httpx.AsyncClient(timeout=DOWNLOAD_TIMEOUT_S, follow_redirects=True)
    try:
        async with client.stream("GET", url) as resp:
            if resp.status_code != 200:
                log.info("Вложение не скачалось: %s (%s)", resp.status_code, url[:120])
                return None
            kind = resp.headers.get("content-type", "").split(";")[0].strip().lower()
            if kind and not (kind in IMAGE_TYPES or kind.startswith("image/")):
                log.info("Вложение не картинка: %s (%s)", kind, url[:120])
                return None
            data = bytearray()
            async for chunk in resp.aiter_bytes():
                data.extend(chunk)
                if len(data) > max_bytes:
                    log.info("Вложение слишком большое: %s", url[:120])
                    return None
            if not data:
                return None
            # Заголовку Content-Type верить нельзя: под image/png приходит и
            # HTML, и огрызок файла. Тип берём из самих байтов.
            detected = sniff_image_kind(bytes(data))
            if not detected:
                log.info("Вложение не похоже на картинку: %s", url[:120])
                return None
            return bytes(data), detected
    except Exception as exc:  # noqa: BLE001 - сеть отвалилась, это не повод падать
        log.info("Вложение не скачалось: %s (%s)", exc, url[:120])
        return None
    finally:
        if own:
            await client.aclose()


def sniff_image_kind(data: bytes) -> str:
    """Настоящий тип картинки по первым байтам.

    Заголовку Content-Type от браузера верить нельзя: под image/png может
    прийти HTML или SVG со скриптом. Показываем только растровые форматы,
    которые умеет открыть браузер, и определяем их по содержимому.
    """
    if not data:
        return ""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data.startswith(b"BM"):
        return "image/bmp"
    if len(data) >= 12 and data[4:12] in (b"ftypavif", b"ftypavis"):
        return "image/avif"
    return ""


def save_upload(data: bytes, filename: str = "image.png") -> str:
    """Сохранить картинку из веб-чата. Пустая строка — это не картинка.

    Имя приводим к безопасному и добавляем расширение по содержимому: файл
    без расширения браузер позже не покажет как картинку.
    """
    kind = sniff_image_kind(data)
    if not kind:
        return ""
    name = Path(filename or "image").name
    if not Path(name).suffix:
        name = f"{name}{_SUFFIX_BY_KIND.get(kind, '.png')}"
    return save_image(data, name)


def save_image(data: bytes, filename: str = "image.png") -> str:
    """Положить картинку в data/attachments: чтобы можно было посмотреть и позже."""
    try:
        folder = Path(ATTACHMENT_DIR)
        folder.mkdir(parents=True, exist_ok=True)
        safe = _SAFE_NAME.sub("_", filename or "image.png")[-60:]
        target = folder / safe
        index = 1
        while target.exists():
            stem, _, suffix = safe.rpartition(".")
            target = folder / f"{stem or safe}_{index}.{suffix}" if stem else folder / f"{safe}_{index}"
            index += 1
        target.write_bytes(data)
        return str(target)
    except OSError as exc:  # noqa: BLE001 - файл не сохранился, но картинка уже есть
        log.info("Картинку не сохранил: %s", exc)
        return ""


def prepare_image(data: bytes, kind: str = "", filename: str = "image.jpg") -> tuple[bytes, str]:
    """Привести картинку к виду, который Discord покажет как картинку.

    Две беды с картинками из сети: у них часто нет расширения (файл
    «x-HVJO915WEAAY5T6_3» — Discord не понимает, что это картинка, и
    показывает иконку), а X отдаёт webp, который Discord не умеет
    встраивать. Переводим webp в jpeg и даём имя с расширением.
    """
    import io

    name = filename or "image.jpg"
    if not Path(name).suffix:
        name = f"{name}.jpg"
    if "webp" not in (kind or "").lower():
        return data, name
    try:
        from PIL import Image

        with Image.open(io.BytesIO(data)) as image:
            converted = io.BytesIO()
            image.convert("RGB").save(converted, format="JPEG", quality=90)
        return converted.getvalue(), f"{Path(name).stem}.jpg"
    except Exception as exc:  # noqa: BLE001 - не перевели, так отправим как есть
        log.info("Картинку не перевёл в jpeg: %s", exc)
        return data, f"{Path(name).stem}.webp"


def read_saved_image(path: str) -> tuple[bytes, str] | None:
    """Прочитать сохранённую картинку.

    Только из папок с её собственными картинками: вложения и снимки экрана.
    Путь не должен превращаться в способ прочитать что угодно на диске.
    """
    import mimetypes

    try:
        roots = [Path(folder).resolve() for folder in image_dirs()]
        target = Path(path)
        if not target.is_absolute():
            # Путь из сообщения вида «data/attachments/image.png».
            target = Path.cwd() / target
        target = target.resolve()
    except OSError:
        return None
    if not any(root in target.parents for root in roots) or not target.exists():
        return None
    try:
        data = target.read_bytes()
    except OSError:
        return None
    if not data or len(data) > MAX_IMAGE_BYTES:
        return None
    kind = mimetypes.guess_type(target.name)[0] or "image/png"
    if not kind.startswith("image/"):
        return None
    return data, kind


async def describe_image(router: Any, data: bytes, *, ask: str = "") -> str:
    """Что на картинке — словами. Пустая строка, если разглядеть не вышло."""
    if router is None:
        return ""
    question = ask or DESCRIBE_ASK
    from ..llm.router import VisionRefused
    from ..text import clamp

    try:
        if hasattr(router, "describe_image_result"):
            result = await router.describe_image_result(ROLE_DESCRIBE, data, question)
            text = result.text
            if result.degraded:
                text = f"неточно: {text}"
        else:
            text = await router.describe_image(ROLE_DESCRIBE, data, question)
    except VisionRefused:
        # Это не «пусто», а честный отказ всех моделей: пусть она так и
        # скажет, вместо того чтобы выдумывать содержание.
        return "все модели зрения отказались"
    except Exception as exc:  # noqa: BLE001 - модель молчит, это не повод падать
        log.info("Картинку не разглядели: %s", exc)
        return ""
    return clamp((text or "").strip(), DESCRIPTION_LIMIT)


async def describe_attachments(
    router: Any, attachments: list[Attachment], *, ask: str = ""
) -> list[dict[str, Any]]:
    """Вложения — готовыми картинками и словами о них.

    Каждая картинка возвращается словарём:
      label — имя файла,
      note — полная строка для истории («[картинка image.png: описание]»),
      mark — короткая пометка для модели («[картинка image.png]»): сама
      картинка уходит в модель, и подробный пересказ ей не нужен,
      data — байты картинки (пусто, если её не удалось забрать),
      path — куда сохранили, чтобы можно было посмотреть и позже.

    Не-картинки тоже упоминаются: она должна знать, что файл прислали, даже
    если открыть его нечем.
    """
    out: list[dict[str, Any]] = []
    for item in attachments:
        if not item.is_image:
            out.append(
                {
                    "label": item.label,
                    "note": f"[файл {item.label}: не открываю, знаю только имя]",
                    "mark": f"[файл {item.label}]",
                    "data": b"",
                    "path": "",
                }
            )
            continue
        fetched = await fetch_image(item.url)
        if fetched is None:
            out.append(
                {
                    "label": item.label,
                    "note": f"[картинка {item.label}: не получилось забрать]",
                    "mark": f"[картинка {item.label}]",
                    "data": b"",
                    "path": "",
                }
            )
            continue
        data, _kind = fetched
        saved = save_image(data, item.label)
        description = await describe_image(router, data, ask=ask)
        if not description:
            out.append(
                {
                    "label": item.label,
                    "note": f"[картинка {item.label}: не разглядела]",
                    "mark": f"[картинка {item.label}]",
                    "data": data,
                    "path": saved,
                }
            )
            continue
        note = f"[картинка {item.label}: {description}]"
        if saved:
            # Путь оставляем: к этой картинке можно вернуться и рассмотреть
            # её ещё раз через `image.look`.
            note += f" (файл: {saved})"
        out.append(
            {
                "label": item.label,
                "note": note,
                "mark": f"[картинка {item.label}]",
                "data": data,
                "path": saved,
                "description": description,
            }
        )
    return out


def as_picture(pictures: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Собрать из картинок то, что диалог умеет принять."""
    if not pictures:
        return None
    data = b""
    for item in pictures:
        if item.get("data"):
            data = item["data"]
            break
    return {
        "note": "\n".join(str(item.get("note") or "") for item in pictures).strip(),
        "mark": "\n".join(str(item.get("mark") or "") for item in pictures).strip(),
        "data": data,
        # Полный список нужен памяти: в модель уходит одна картинка, а
        # запомнить надо все, с описаниями и путями.
        "items": pictures,
    }


__all__ = [
    "Attachment",
    "DESCRIBE_ASK",
    "MAX_IMAGE_BYTES",
    "ROLE_DESCRIBE",
    "as_picture",
    "describe_attachments",
    "describe_image",
    "fetch_image",
    "from_dom",
    "from_message",
    "is_discord_attachment_url",
    "read_saved_image",
    "save_image",
    "save_upload",
    "sniff_image_kind",
]
