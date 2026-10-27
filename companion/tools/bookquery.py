"""Запрос к каталогу книг.

Длинная фраза («книга про то, как читать людей в играх») в каталоге не
ищется: там слова связываются по всем сразу, и выдача пустеет. Поэтому из
фразы берутся только значащие слова — а если и это ничего не дало, она
честно говорит, что ничего не нашлось.
"""

from __future__ import annotations

import re

# Слова короче трёх букв в запрос не идут: служебные («о», «к») и обрезанные.
_WORD_RE = re.compile(r"[0-9A-Za-zА-Яа-яЁё]{3,}")


def query_terms(
    text: str, stopwords: tuple[str, ...] | list[str] = (), limit: int = 4
) -> list[str]:
    """Значащие слова запроса: без служебных, без повторов, не больше limit."""
    raw = str(text or "").strip()
    if not raw:
        return []
    words = _WORD_RE.findall(raw.lower())
    stop = {str(word).strip().lower() for word in (stopwords or ()) if str(word).strip()}
    meaningful = [word for word in words if word not in stop]
    if not meaningful:
        # Вся фраза — из служебных слов: тогда ищем по тому, что есть.
        meaningful = words
    seen: set[str] = set()
    terms: list[str] = []
    for word in meaningful:
        if word in seen:
            continue
        seen.add(word)
        terms.append(word)
    return terms[: max(1, int(limit))]


def search_variants(
    text: str, stopwords: tuple[str, ...] | list[str] = (), limit: int = 4
) -> list[str]:
    """Варианты запроса: от полного к короткому.

    Если по всем значащим словам ничего нет, короткий запрос («люди» вместо
    «читать людей игры») ещё может что-то найти.
    """
    terms = query_terms(text, stopwords, limit)
    if not terms:
        return []
    variants = [" ".join(terms)]
    if len(terms) > 2:
        variants.append(" ".join(terms[:2]))
    return variants
