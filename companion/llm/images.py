"""Картинки в запросах к модели.

Единый способ отдать изображение модели: тот же data-uri, что и в `image_url`.
Тип определяется по первым байтам файла, а не по имени: модель различает
jpeg и png, и неверная подпись может сбить разбор изображения.
"""

from __future__ import annotations

import base64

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


def data_uri(data: bytes) -> str:
    """Картинка в виде строки, которую можно положить в запрос к модели."""
    mime = image_mime(data)
    encoded = base64.b64encode(data).decode("ascii")
    return f"data:{mime};base64,{encoded}"


__all__ = ["data_uri", "image_mime"]
