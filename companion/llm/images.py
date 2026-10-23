"""Картинки в запросах к модели.

Единый способ отдать изображение модели: тот же data-uri, что и в `image_url`.
Тип определяется по первым байтам файла, а не по имени: модель различает
jpeg и png, и неверная подпись может сбить разбор изображения.
"""

from __future__ import annotations

import base64
import io
import logging

log = logging.getLogger(__name__)

# magic-числа форматов: они надёжнее расширения файла.
_SIGNATURES: tuple[tuple[bytes, str], ...] = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
    (b"BM", "image/bmp"),
)


def image_mime(data: bytes) -> str:
    """Тип картинки по её содержимому. Не разобрали — считаем png."""
    for signature, mime in _SIGNATURES:
        if data.startswith(signature):
            return mime
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return "image/png"


def data_uri(data: bytes, *, max_side: int = 0, quality: int = 85) -> str:
    """Картинка в виде строки, которую можно положить в запрос к модели.

    Большой PNG на 8 МБ — это минуты размышлений и таймаутов у бесплатной
    модели. Перед отправкой уменьшаем длинную сторону: для описания кадра
    этого хватает, а мелкий текст всё равно читается отдельным точным
    взглядом. Ошибки сжатия не критичны — отправим исходные байты.
    """
    if max_side > 0:
        try:
            from PIL import Image

            with Image.open(io.BytesIO(data)) as image:
                if max(image.size) > max_side:
                    image.thumbnail((max_side, max_side))
                    if image.mode in {"RGBA", "LA", "P"}:
                        background = Image.new("RGB", image.size, (255, 255, 255))
                        rgba = image.convert("RGBA")
                        background.paste(rgba, mask=rgba.getchannel("A"))
                        image = background
                    else:
                        image = image.convert("RGB")
                    converted = io.BytesIO()
                    image.save(converted, format="JPEG", quality=quality, optimize=True)
                    data = converted.getvalue()
        except Exception as exc:  # noqa: BLE001 - сжатие не должно ломать взгляд
            log.info("Картинку не уменьшили: %s", exc)
    mime = image_mime(data)
    encoded = base64.b64encode(data).decode("ascii")
    return f"data:{mime};base64,{encoded}"


__all__ = ["data_uri", "image_mime"]
