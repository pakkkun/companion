"""Свидетельства для фактов: на чём они держатся.

Факт о человеке тем надёжнее, чем ближе к его собственным словам. Поэтому
свидетельства собираются из трёх источников, и у каждого свой вес:

  * его реплики — лучший источник: он сам сказал;
  * наблюдения за машиной — какие окна у него открывались (факт «играл в X»
    держится на заголовке окна, а не на её догадке);
  * её собственные пересказы — слабейший: там она могла перепутать окно и
    выдумать деталь, поэтому как свидетельство он почти ничего не значит.

Аудит смотрит на всё это сразу и решает, что оставить, а что убрать.
"""

from __future__ import annotations

import re
import sqlite3
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

# Слова, которые ничего не различают: они есть в любой фразе и только шумят
# в подсчёте совпадений.
STOPWORDS = frozenset(
    ["он", "она", "они", "мы", "вы", "это", "тот", "та", "те", "там", "тут", "где", "когда", "что", "как", "но", "и", "или", "а", "также", "уже", "ещё", "не", "нет", "да", "быть", "был", "была", "были", "есть", "есть", "имел", "имеет", "очень", "так", "же", "вот", "при", "про", "для", "над", "под", "без", "из", "за", "до", "от", "со", "по", "так", "же", "там", "туда", "сюда", "нам", "нас", "вам", "вас", "его", "её", "им", "мне", "меня", "тебе", "ты", "себя", "себя", "свой", "своя", "свои", "своей", "своих", "мой", "моя", "мои", "мне", "ведь", "лишь", "только", "даже", "всё", "всего", "всём", "об", "обо", "все", "всех", "один", "одна", "одно", "одно", "и", "у", "же", "ж", "бы", "вы", "что", "чтоб", "чтобы", "этот", "эту", "эти", "этим", "этих", "может", "можно", "нужно", "очень", "свидомось", "видно", "слышно", "знаю", "знает", "знаешь", "сказал", "сказала", "говорит", "говорил", "говорила", "спросил", "спросила", "отвечает", "ответил", "тогда", "теперь", "сейчас", "уже", "потому", "поэтому", "если", "чтобы", "к", "нему", "у", "него", "с", "ним", "они", "меня", "мне", "себя", "свой", "за", "из-за", "нас", "вас", "open", "read", "look", "send", "write", "close", "tabs", "click", "type", "press", "screenshot"]
)

# Минимальный вес совпадения, при котором реплика считается свидетельством.
# Редкое слово весит много (1/частота), обычное — мало: одна общая фраза
# «да» или «ок» не должна подтверждать ни один факт.
MIN_EVIDENCE_SCORE = 0.8
# Сколько свидетельств каждого вида показывать на один факт.
QUOTES_LIMIT = 4
OBSERVATIONS_LIMIT = 3
HER_WORDS_LIMIT = 2
# Фраза такой длины, попавшая в реплику целиком, — сильное свидетельство.
PHRASE_LENGTH = 24
# Одни и те же названия пишутся то латиницей, то кириллицей: «Discord» и
# «дискорд» — одно и то же, но по буквам не совпадут. Здесь имена приводятся
# к общему виду.
ALIASES = {
    "дискорд": "discord",
    "дискорде": "discord",
    "дискорда": "discord",
    "дискордом": "discord",
    "дискорду": "discord",
    "дискордов": "discord",
    "твиттер": "twitter",
    "твиттера": "twitter",
    "твиттеру": "twitter",
    "хром": "chrome",
    "хрома": "chrome",
    "опенкод": "opencode",
    "опенкода": "opencode",
    "клип": "clipstudio",
    "клипа": "clipstudio",
    "clip": "clipstudio",
    "studio": "clipstudio",
    "пейнт": "paint",
    "пейнта": "paint",
    "элден": "eldenring",
    "ринг": "eldenring",
    "героев": "heroes",
    "герой": "heroes",
    "маг": "heroes",
    "стим": "steam",
    "годот": "godot",
    "бинго": "bingo",
    "нозеру": "nozeru",
    "нотзеро": "notzer0puck",
    "зера": "zera",
}
# Названия, о которых стоит говорить даже когда они встречаются часто:
# Discord и в окне, и в реплике — это всё одно и то же.
ANCHORS = frozenset(ALIASES.values())


def _canonical(word: str) -> str:
    """Имя в общем виде: «дискорд» и «discord» — одно слово."""
    return ALIASES.get(word, word)


def content_words(text: str) -> set[str]:
    """Слова, по которым ищется совпадение: длинные и не служебные."""
    words = re.findall(r"[а-яёa-z0-9]+", text.lower())
    return {
        _canonical(word)
        for word in words
        if len(word) > 2 and word not in STOPWORDS
    }


def _related(left: str, right: str) -> bool:
    """Одно ли это слово по смыслу формы: «переживай» и «переживать».

    Русские словоформы отличаются окончанием, и без этого правила реплика
    «Не переживай за меня» не находилась против факта «просил не переживать».
    """
    if left == right:
        return True
    if len(left) < 5 or len(right) < 5:
        return False
    shorter, longer = (left, right) if len(left) <= len(right) else (right, left)
    return longer.startswith(shorter) and len(shorter) >= 5


@dataclass
class Evidence:
    """Что подтверждает один факт."""

    quotes: list[dict[str, Any]] = field(default_factory=list)
    observations: list[dict[str, Any]] = field(default_factory=list)
    her_words: list[dict[str, Any]] = field(default_factory=list)

    @property
    def has_any(self) -> bool:
        return bool(self.quotes or self.observations or self.her_words)

    @property
    def grounded(self) -> bool:
        """Есть ли свидетельство, которому можно верить (его слова или экран)."""
        return bool(self.quotes or self.observations)

    def to_prompt(self) -> str:
        """Как показать свидетельства модели: по источникам и с пометками."""
        lines: list[str] = []
        if self.quotes:
            lines.append("Его слова:")
            for item in self.quotes:
                lines.append(f"  [{item['ts']}] {item['text']}")
        if self.observations:
            lines.append("Наблюдения (что у него открыто было):")
            for item in self.observations:
                lines.append(f"  [{item['ts']}] {item['text']}")
        if self.her_words:
            lines.append("Её слова (слабое свидетельство, могла перепутать):")
            for item in self.her_words:
                lines.append(f"  [{item['ts']}] {item['text']}")
        if not lines:
            lines.append("Свидетельств нет.")
        return "\n".join(lines)


def _rarity(counts: Counter[str], word: str) -> float:
    """Вес слова: чем реже оно встречается, тем весомее совпадение."""
    return 1.0 / max(1, counts.get(word, 1))


def _score(fact_words: set[str], text_words: set[str], counts: Counter[str]) -> float:
    """Насколько текст говорит о том же, о чём факт.

    Совпадение по форме слова тоже считается: «переживай» и «переживать» —
    одно слово. Название из списка якорей (Discord, Chrome) весит само по
    себе: оно и так означает, что речь о том же.
    """
    score = 0.0
    for word in fact_words:
        anchor = word in ANCHORS
        if word in text_words:
            score += 2.0 if anchor else _rarity(counts, word)
            continue
        if anchor and any(_related(word, other) for other in text_words):
            score += 2.0
            continue
        if len(word) >= 5 and any(_related(word, other) for other in text_words):
            score += _rarity(counts, word)
    return score


def _has_phrase(fact_text: str, text: str) -> bool:
    """Есть ли в тексте длинная фраза факта целиком."""
    needle = fact_text.strip().lower()
    if len(needle) < PHRASE_LENGTH:
        return False
    return needle in text.lower()


def _threshold(fact_words: set[str]) -> float:
    """Порог свидетельства: чем длиннее факт, тем меньше нужно совпадений.

    Раньше порог был один на всех, и факт из двух обычных слов не набирал
    его никогда: «любит романтику» — оба слова частые, и такой факт уходил
    из памяти как неподтверждённый, хотя он был правдой.
    """
    if not fact_words:
        return MIN_EVIDENCE_SCORE
    return min(MIN_EVIDENCE_SCORE, 1.0 / max(1, len(fact_words)))


def _clip(text: str, limit: int = 300) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def collect(
    conn: sqlite3.Connection,
    facts: list[dict[str, Any]],
    *,
    quotes_limit: int = QUOTES_LIMIT,
    observations_limit: int = OBSERVATIONS_LIMIT,
    her_words_limit: int = HER_WORDS_LIMIT,
) -> dict[int, Evidence]:
    """Собрать свидетельства для каждого факта.

    Источники: его реплики (role='user'), наблюдения за машиной и её собственные
    сообщения. Всё считается в одну проходку по базе: фактов мало, а вот
    сообщений сотни, и для каждого факта перечитывать их целиком — расточительно.
    """
    users = list(
        conn.execute(
            "SELECT id, ts, text FROM messages WHERE role = 'user' ORDER BY id"
        )
    )
    her = list(
        conn.execute(
            "SELECT id, ts, text FROM messages WHERE role = 'her' ORDER BY id"
        )
    )
    try:
        observations = list(
            conn.execute(
                "SELECT id, ts, payload FROM machine_observations WHERE kind = 'machine' "
                "ORDER BY id"
            )
        )
    except sqlite3.Error:  # таблицы может не быть вовсе
        observations = []

    user_words = [content_words(row["text"]) for row in users]
    counts: Counter[str] = Counter()
    for words in user_words:
        counts.update(words)

    out: dict[int, Evidence] = {}
    for fact in facts:
        fact_id = int(fact["id"])
        fact_text = str(fact.get("text") or "")
        fact_words = content_words(fact_text)
        evidence = Evidence()

        scored_quotes: list[tuple[float, dict[str, Any]]] = []
        threshold = _threshold(fact_words)
        for row, words in zip(users, user_words, strict=True):
            score = _score(fact_words, words, counts)
            if score < threshold and not _has_phrase(fact_text, row["text"]):
                continue
            scored_quotes.append(
                (
                    score,
                    {
                        "id": int(row["id"]),
                        "ts": str(row["ts"]),
                        "text": _clip(row["text"]),
                    },
                )
            )
        scored_quotes.sort(key=lambda item: (-item[0], item[1]["id"]))
        evidence.quotes = [item[1] for item in scored_quotes[:quotes_limit]]

        scored_obs: list[tuple[float, dict[str, Any]]] = []
        for row in observations:
            payload = str(row["payload"] or "")
            score = _score(fact_words, content_words(payload), counts)
            if score < threshold:
                continue
            scored_obs.append(
                (score, {"ts": str(row["ts"]), "text": _clip(payload)})
            )
        scored_obs.sort(key=lambda item: -item[0])
        evidence.observations = [item[1] for item in scored_obs[:observations_limit]]

        scored_her: list[tuple[float, dict[str, Any]]] = []
        for row in her:
            score = _score(fact_words, content_words(row["text"]), counts)
            if score < threshold:
                continue
            scored_her.append(
                (
                    score,
                    {
                        "id": int(row["id"]),
                        "ts": str(row["ts"]),
                        "text": _clip(row["text"]),
                    },
                )
            )
        scored_her.sort(key=lambda item: (-item[0], item[1]["id"]))
        evidence.her_words = [item[1] for item in scored_her[:her_words_limit]]

        out[fact_id] = evidence
    return out


__all__ = [
    "Evidence",
    "MIN_EVIDENCE_SCORE",
    "STOPWORDS",
    "collect",
    "content_words",
]
