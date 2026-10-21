"""Проверка прочитанного: названия, которых на самом деле нет.

Модель зрения на мелком тексте путает слова и спокойно называет сервер, которого
нет, а канал — «#сверо». Такое название потом возвращается в разговоре как правда.
Поэтому прочитанное сверяется с настоящими списками: окна на экране, серверы и
каналы Discord, беседы.

Проверка узкая: ловятся только названия, названные как сервер или канал, и теги
вида #имя. Обычные слова в кавычках (например, «ЛЮБЛЮ РОМАНТИКУ~» из его карточки)
не проверяются: там нет ничего опасного.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

# «сервер «Zera»», «сервер "Zera"»
_SERVER = re.compile(r"сервер[а-я]*\s*[«\"]([^»\"]{2,40})[»\"]", re.IGNORECASE)
# «канал «основной»», «канал "botbot"»
_CHANNEL = re.compile(r"канал[а-я]*\s*[«\"]([^»\"]{2,40})[»\"]", re.IGNORECASE)
# Тег канала: #сверо
_TAG = re.compile(r"#([^\s#,.;:!?«»\"()]{2,40})")
# Название сервера словами, без кавычек: «сервер Zera»
_SERVER_PLAIN = re.compile(r"сервер[а-я]*\s+([^\s«»\"#,.;:!?]{2,40})", re.IGNORECASE)
# Название канала словами: «канал основной», «в канале сверо»
_CHANNEL_PLAIN = re.compile(r"канал[а-я]*\s+([^\s«»\"#,.;:!?]{2,40})", re.IGNORECASE)
# В кавычках, но само название про сервер или канал: «Сервер Zera»
_QUOTED_ENTITY = re.compile(
    r"[«\"]((?:сервер|канал|сервера|канала)[^»\"]{1,40})[»\"]", re.IGNORECASE
)
# Любой кусок в кавычках: из него вырезаем, чтобы слова внутри не мешали.
_QUOTED_SPAN = re.compile(r"[«\"][^»\"]{0,60}[»\"]")

# Слова, после которых «канал/сервер» — это не название, а слово.
_NOT_A_NAME = {
    "он",
    "она",
    "ты",
    "вы",
    "там",
    "тут",
    "где",
    "куда",
    "откуда",
    "этот",
    "этого",
    "том",
    "наш",
    "ваш",
    "их",
    "его",
    "её",
    "который",
    "которого",
    "что",
}


def normalize(name: str) -> str:
    """Имя для сравнения: без лишних знаков, в нижнем регистре."""
    text = " ".join(str(name or "").split()).strip("«»\"'# \t.,;:")
    return text.casefold()


def _clean(raw: str) -> str:
    name = " ".join(str(raw or "").split()).strip("«»\"'# \t.,;:")
    if not name or normalize(name) in _NOT_A_NAME:
        return ""
    return name


def suspect_names(text: str, known: Iterable[str]) -> list[str]:
    """Названия серверов и каналов в тексте, которых нет на самом деле.

    known — настоящие названия: серверы, каналы, беседы, окна.
    """
    truth = {normalize(name) for name in known if str(name or "").strip()}
    if not truth:
        # Проверять не против чего: молчание честнее выдумки.
        return []
    suspects: list[str] = []
    seen: set[str] = set()

    def _check(raw: str) -> None:
        name = _clean(raw)
        if not name:
            return
        key = normalize(name)
        if key in truth or key in seen:
            return
        seen.add(key)
        suspects.append(name)

    for pattern in (_SERVER, _CHANNEL, _QUOTED_ENTITY):
        for match in pattern.finditer(text or ""):
            _check(match.group(1))
    for match in _TAG.finditer(text or ""):
        _check(match.group(1))
    # Словами без кавычек: «сервер Zera», «в канале сверо». Внутри кавычек
    # эти слова не ищутся: «Сервер Zera» — это уже разобранное название.
    bare = _QUOTED_SPAN.sub(" ", text or "")
    for pattern in (_SERVER_PLAIN, _CHANNEL_PLAIN):
        for match in pattern.finditer(bare):
            _check(match.group(1))
    return suspects


def known_windows() -> list[str]:
    """Названия открытых окон: настоящие, а не прочитанные с картинки."""
    from .screen import list_windows

    return [str(item.get("title") or "") for item in list_windows(limit=20)]


__all__ = ["suspect_names", "normalize", "known_windows"]
