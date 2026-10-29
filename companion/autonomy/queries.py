"""Короткие запросы для поиска по теме проекта.

Поисковик не ищет предложения. Склейка «цель + следующий шаг» — это мысль на
две строки, а не запрос: по ней выдача пустеет, и в поиск уходит один и тот
же длинный текст снова и снова. Поэтому запрос собирается из значащих слов
темы, а варианты идут от общего к частному — чтобы следующий поиск отличался
от предыдущего и не приносил ту же выдачу.
"""

from __future__ import annotations

from typing import Any

from ..tools.bookquery import query_terms


def shorten(text: str, max_chars: int) -> str:
    """Обрезать запрос по границе слова: обрывок слова не ищется."""
    clean = " ".join(str(text or "").split())
    limit = max(1, int(max_chars))
    if len(clean) <= limit:
        return clean
    cut = clean[:limit]
    # Слово оборвалось — отбрасываем его; если обрыв пришёлся ровно на
    # границу, последнее слово уцелело и остаётся.
    if " " in cut and not clean[limit].isspace():
        cut = cut.rsplit(" ", 1)[0]
    return cut.strip()


def build_query_variants(
    project: dict[str, Any],
    *,
    stopwords: tuple[str, ...] = (),
    terms: int = 4,
    max_chars: int = 80,
    variants: int = 8,
) -> list[str]:
    """Варианты коротких запросов по теме проекта — от темы к деталям.

    Сначала идут запросы из названия, цели и следующего шага: в них живут
    самые точные слова темы. Потом — пары слов и скользящие окна по общему
    списку: ими она пробует тему с другой стороны, когда прежние запросы
    уже ничего нового не дали.
    """
    limit = max(1, int(terms))
    title = query_terms(str(project.get("title") or ""), stopwords, limit)
    goal = query_terms(str(project.get("goal") or ""), stopwords, limit)
    step = query_terms(str(project.get("next_step") or ""), stopwords, limit)

    combined: list[str] = []
    for word in title + goal + step:
        if word not in combined:
            combined.append(word)

    candidates: list[str] = []
    candidates.append(" ".join(title[:limit]))
    candidates.append(" ".join((title + goal)[:limit]))
    candidates.append(" ".join(goal[:limit]))
    candidates.append(" ".join(step[:limit]))
    for start in range(len(combined)):
        candidates.append(" ".join(combined[start : start + 2]))
    for start in range(len(combined)):
        candidates.append(" ".join(combined[start : start + limit]))

    result: list[str] = []
    for text in candidates:
        query = shorten(text, max_chars)
        if not query or query in result:
            continue
        result.append(query)
        if len(result) >= max(1, int(variants)):
            break
    return result
