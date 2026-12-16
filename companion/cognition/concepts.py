"""Концептуальный ученик: модель, которая начинает с нуля и учит мир сама.

Идея: у системы нет списка понятий, нет эмоционального словаря и нет знаний
о мире. Есть только минимальный врождённый каркас:

- **сенсор** — текст (и, позже, картинка, голос, действия);
- **опыт** — что было сказано, что из этого вышло, что ей стало;
- **правила пластичности** — новое слово рождает понятие, совместное
  употребление связывает понятия, значимое событие окрашивает понятие;
- **обратная связь** — слова учителя («X — это Y») и последствия в диалоге;
- **любопытство** — непонятное и важное становится вопросом, который она
  позже задаёт (человеку или, если разрешено, через поиск в интернете).

Всё, что система «знает», — это накопленный опыт: ни одно утверждение о мире
не приходит готовым. Поэтому она может ошибаться, путать понятия и уточнять
свои знания — как и должна вести себя система, которая действительно учится.

Хранение — обычный `kv` в SQLite: состояние маленькое и сериализуемое.
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from ..db.db import get_kv, set_kv
from .learned import _HashingEncoder

STATE_KEY = "cognition.concepts"

# Функциональные слова: они не названия вещей, поэтому понятий не рождают.
# Это не знание о мире, а устройство языка.
STOPWORDS = frozenset(
    {
        "это",
        "и",
        "в",
        "во",
        "не",
        "что",
        "он",
        "на",
        "я",
        "с",
        "со",
        "как",
        "а",
        "то",
        "все",
        "она",
        "так",
        "его",
        "но",
        "да",
        "ты",
        "к",
        "у",
        "же",
        "вы",
        "за",
        "бы",
        "по",
        "только",
        "ее",
        "мне",
        "было",
        "вот",
        "от",
        "меня",
        "еще",
        "нет",
        "о",
        "из",
        "ему",
        "теперь",
        "когда",
        "даже",
        "ну",
        "вдруг",
        "ли",
        "если",
        "уже",
        "или",
        "ни",
        "быть",
        "был",
        "него",
        "до",
        "вас",
        "нибудь",
        "опять",
        "уж",
        "вам",
        "ведь",
        "там",
        "потом",
        "себя",
        "ничего",
        "ей",
        "может",
        "они",
        "тут",
        "где",
        "есть",
        "надо",
        "ней",
        "для",
        "мы",
        "тебя",
        "их",
        "чем",
        "была",
        "сам",
        "чтоб",
        "без",
        "будто",
        "чего",
        "раз",
        "тоже",
        "себе",
        "под",
        "будет",
        "ж",
        "тогда",
        "кто",
        "этот",
        "того",
        "потому",
        "этого",
        "какой",
        "совсем",
        "ним",
        "здесь",
        "этом",
        "один",
        "почти",
        "мой",
        "тем",
        "чтобы",
        "нее",
        "были",
        "куда",
        "зачем",
        "всех",
        "никогда",
        "можно",
        "при",
        "наконец",
        "два",
        "об",
        "другой",
        "хоть",
        "после",
        "над",
        "больше",
        "тот",
        "через",
        "эти",
        "нас",
        "про",
        "всего",
        "них",
        "какая",
        "много",
        "разве",
        "три",
        "эту",
        "моя",
        "впрочем",
        "хорошо",
        "свою",
        "этой",
        "перед",
        "иногда",
        "лучше",
        "чуть",
        "том",
        "нельзя",
        "такой",
        "им",
        "более",
        "всегда",
        "конечно",
        "всю",
        "между",
    }
)

_WORD = re.compile(r"[a-zа-яё0-9]+", re.IGNORECASE)
# Лёгкий русский стем: не морфология, а способ увидеть «кот», «коты» и
# «котов» как одно и то же понятие. Без этого опыт дробится на формы.
_STEM_ENDINGS = (
    "ами",
    "ями",
    "ыми",
    "ими",
    "ов",
    "ев",
    "ый",
    "ий",
    "ая",
    "яя",
    "ое",
    "ее",
    "ые",
    "ие",
    "ам",
    "ям",
    "ах",
    "ях",
    "ой",
    "ей",
    "ем",
    "ом",
    "ю",
    "у",
    "а",
    "я",
    "о",
    "е",
    "ы",
    "и",
    "ь",
)
# «X — это Y», «X это Y», «X значит Y»: объяснение, данное человеком.
_DEFINITION = re.compile(
    r"(?P<subject>[\wЀ-ӿ ]{2,40}?)\s*(?:[-—–]|—|=|:)\s*это\s+"
    r"(?P<definition>[^.!?\n]{3,200})",
    re.IGNORECASE,
)
_MEANING = re.compile(
    r"(?P<subject>[\wЀ-ӿ ]{2,40}?)\s+значит\s+(?P<definition>[^.!?\n]{3,200})",
    re.IGNORECASE,
)
_QUESTION_SUBJECTS = frozenset(
    {"что", "как", "почему", "зачем", "когда", "где", "куда", "сколько", "какой"}
)


def _valid_definition_subject(subject: str) -> bool:
    """Вопрос «что X значит» — не название понятия «что для него»."""
    words = _normalize(subject).split()
    return bool(words) and words[0] not in _QUESTION_SUBJECTS

# Слова, рядом с которыми непонятное почти наверняка про него самого.
_PERSON_MARKERS = (
    " он ",
    " она ",
    " его ",
    " её ",
    " ему ",
    " ей ",
    " мой ",
    " моя ",
    " мои ",
    " моё ",
    " наш ",
    " наша ",
    " ты ",
    " тебя ",
    " тебе ",
)


def _now() -> float:
    return time.time()


def _normalize(text: str) -> str:
    return " ".join(str(text or "").split()).strip().casefold()


def _stem(word: str) -> str:
    """Очень грубая нормализация формы: «котов» и «коты» → «кот»."""
    for ending in _STEM_ENDINGS:
        if word.endswith(ending) and len(word) - len(ending) >= 3:
            return word[: -len(ending)]
    return word


def _tokens(text: str) -> list[str]:
    return [
        _stem(word)
        for word in _WORD.findall(str(text or "").casefold())
        if word not in STOPWORDS and len(word) > 1
    ]


def _proper_stems(text: str) -> set[str]:
    """Особые имена: их стоит спросить, обычные слова — не обязательно."""
    result: set[str] = set()
    for token in _WORD.findall(str(text or "")):
        if token[:1].isupper() and token.casefold() not in STOPWORDS:
            result.add(_stem(token.casefold()))
    return result


def _token_pairs(text: str) -> list[tuple[str, str]]:
    """Понятие (основа) вместе с тем, как слово выглядело в тексте."""
    pairs: list[tuple[str, str]] = []
    for token in _WORD.findall(str(text or "")):
        lowered = token.casefold()
        if lowered in STOPWORDS or len(lowered) <= 1:
            continue
        pairs.append((_stem(lowered), token))
    return pairs


@dataclass
class Concept:
    """Понятие, выросшее из опыта."""

    key: str
    name: str = ""
    definition: str = ""
    prototype: list[float] = field(default_factory=list)
    examples: list[str] = field(default_factory=list)
    valence: float = 0.0
    arousal: float = 0.0
    count: int = 0
    confidence: float = 0.0
    sources: dict[str, int] = field(default_factory=dict)
    first_seen: float = 0.0
    last_seen: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Concept:
        allowed = set(cls.__dataclass_fields__)
        return cls(**{key: value for key, value in raw.items() if key in allowed})


@dataclass
class Association:
    """Связь двух понятий: они встречались вместе."""

    a: str
    b: str
    weight: float = 0.0
    updated: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Association:
        allowed = set(cls.__dataclass_fields__)
        return cls(**{key: value for key, value in raw.items() if key in allowed})


@dataclass
class OpenQuestion:
    """Вопрос, который она пока не задала."""

    subject: str
    text: str
    why: str = ""
    salience: float = 0.0
    source: str = "self"
    created: float = 0.0
    answered: bool = False
    # Сколько раз она уже пыталась это узнать.
    attempts: int = 0
    # Когда она спрашивала в последний раз: чтобы не спрашивать подряд.
    last_asked: float = 0.0
    # «person» — это про него самого, «thing» — про мир: узнавать по-разному.
    kind: str = "thing"
    # Изучила ли она это сама (например, в интернете).
    studied: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> OpenQuestion:
        allowed = set(cls.__dataclass_fields__)
        return cls(**{key: value for key, value in raw.items() if key in allowed})


@dataclass
class ConceptConfig:
    """Настройки ученика. По умолчанию он осторожен."""

    enabled: bool = True
    max_concepts: int = 2000
    max_associations: int = 6000
    max_questions: int = 40
    max_examples: int = 5
    question_salience: float = 0.45
    match_threshold: float = 0.82
    web_weight: float = 0.35
    # За сколько минут внимание к незакрытому вопросу угасает. Это не таймер,
    # который заставляет её спросить, а забывчивость: неинтересное отпускает.
    question_focus_minutes: float = 180.0


class ConceptLearner:
    """Пустая модель, которая строит понятия из собственного опыта."""

    def __init__(self, conn: sqlite3.Connection, config: ConceptConfig | None = None) -> None:
        self.conn = conn
        self.config = config or ConceptConfig()
        self._encoder = _HashingEncoder(256)
        self._concepts: dict[str, Concept] = {}
        self._associations: dict[tuple[str, str], Association] = {}
        self._questions: list[OpenQuestion] = []
        self._loaded = False

    # --- хранение -------------------------------------------------------

    def load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        raw = get_kv(self.conn, STATE_KEY)
        if not raw:
            return
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return
        self._concepts = {
            str(key): Concept.from_dict(value)
            for key, value in (data.get("concepts") or {}).items()
        }
        self._associations = {}
        for item in data.get("associations") or []:
            edge = Association.from_dict(item)
            self._associations[(edge.a, edge.b)] = edge
        self._questions = [
            OpenQuestion.from_dict(item) for item in data.get("questions") or []
        ]

    def save(self) -> None:
        self.load()
        data = {
            "concepts": {key: value.to_dict() for key, value in self._concepts.items()},
            "associations": [edge.to_dict() for edge in self._associations.values()],
            "questions": [item.to_dict() for item in self._questions],
        }
        set_kv(self.conn, STATE_KEY, json.dumps(data, ensure_ascii=False))

    # --- базовые операции ------------------------------------------------

    @property
    def concepts(self) -> dict[str, Concept]:
        self.load()
        return self._concepts

    def _vector(self, word: str) -> list[float]:
        return self._encoder._vector(word)

    def _touch(self, key: str, word: str, source: str, weight: float = 1.0) -> Concept:
        self.load()
        concept = self._concepts.get(key)
        vector = self._vector(word)
        if concept is None:
            concept = Concept(
                key=key,
                name="",
                prototype=list(vector),
                first_seen=_now(),
            )
            self._concepts[key] = concept
            self._prune()
        elif vector and concept.prototype:
            mixed = [
                0.85 * old + 0.15 * new
                for old, new in zip(concept.prototype, vector, strict=False)
            ]
            norm = math.sqrt(sum(value * value for value in mixed))
            concept.prototype = (
                [value / norm for value in mixed] if norm else concept.prototype
            )
        elif vector:
            concept.prototype = list(vector)
        concept.count += 1
        concept.last_seen = _now()
        concept.sources[source] = concept.sources.get(source, 0) + int(max(1.0, weight))
        return concept

    def _prune(self) -> None:
        limit = max(50, int(self.config.max_concepts))
        if len(self._concepts) <= limit:
            return
        weakest = sorted(
            self._concepts.values(), key=lambda item: (item.count, item.last_seen)
        )[: len(self._concepts) - limit]
        for concept in weakest:
            self._concepts.pop(concept.key, None)
            for key in [key for key in self._associations if concept.key in key]:
                self._associations.pop(key, None)

    def _link(self, first: str, second: str, weight: float) -> None:
        if first == second:
            return
        pair = (first, second) if first < second else (second, first)
        edge = self._associations.get(pair)
        if edge is None:
            edge = Association(a=pair[0], b=pair[1])
            self._associations[pair] = edge
        edge.weight = min(20.0, edge.weight + weight)
        edge.updated = _now()
        limit = max(100, int(self.config.max_associations))
        if len(self._associations) > limit:
            weakest = sorted(self._associations.values(), key=lambda item: item.weight)
            for item in weakest[: len(self._associations) - limit]:
                self._associations.pop((item.a, item.b), None)

    def _link_window(self, words: list[str], weight: float) -> int:
        """Связать понятия, встретившиеся в одной реплике недалеко друг от друга."""
        linked = 0
        for index, first in enumerate(words):
            for offset in range(1, 4):
                position = index + offset
                if position >= len(words):
                    break
                self._link(first, words[position], weight / offset)
                linked += 1
        return linked

    # --- обучение --------------------------------------------------------

    def observe(
        self,
        text: str,
        *,
        label: str = "",
        significance: float = 0.0,
        valence: float = 0.0,
        arousal: float = 0.0,
        source: str = "user",
    ) -> dict[str, Any]:
        """Принять новый опыт: реплику человека и её эмоциональный след."""
        self.load()
        pairs = _token_pairs(text)
        words = [stem for stem, _ in pairs]
        if not words:
            return {
                "new": [],
                "linked": 0,
                "opened": [],
                "closed": [],
                "taught": [],
            }
        surfaces: dict[str, str] = {}
        for stem, surface in pairs:
            surfaces.setdefault(stem, surface)
        weight = 1.0 + max(0.0, float(significance))
        new_keys: list[str] = []
        for word in words:
            known = word in self._concepts
            concept = self._touch(word, word, source, weight)
            if not concept.name:
                concept.name = surfaces.get(word, word)
            if not known:
                new_keys.append(word)
            if valence or arousal:
                concept.valence = 0.8 * concept.valence + 0.2 * float(valence)
                concept.arousal = 0.8 * concept.arousal + 0.2 * float(arousal)
            if len(concept.examples) < self.config.max_examples:
                snippet = " ".join(str(text or "").split())[:160]
                if snippet and snippet not in concept.examples:
                    concept.examples.append(snippet)
            elif concept.examples:
                concept.examples[0] = " ".join(str(text or "").split())[:160]
        linked = self._link_window(words, weight)
        answered_before = {
            item.subject for item in self._questions if item.answered
        }
        taught = self._extract_definitions(text, source)
        opened = self._maybe_ask(
            words, significance, new_keys, source, _proper_stems(text), text
        )
        closed = [
            item.subject
            for item in self._questions
            if item.answered and item.subject not in answered_before
        ]
        self.save()
        return {
            "new": new_keys,
            "linked": linked,
            "opened": opened,
            "closed": closed,
            "taught": taught,
        }

    def learn_text(self, text: str, *, source: str = "web") -> dict[str, Any]:
        """Принять внешний текст (например, найденный в интернете).

        Внешние сведения весят меньше собственного опыта: это пересказ чужого
        текста, а не то, что случилось с ней.
        """
        self.load()
        pairs = _token_pairs(text)
        words = [stem for stem, _ in pairs]
        if not words:
            return {"new": [], "linked": 0}
        surfaces: dict[str, str] = {}
        for stem, surface in pairs:
            surfaces.setdefault(stem, surface)
        weight = max(0.1, float(self.config.web_weight))
        new_keys: list[str] = []
        for word in words:
            known = word in self._concepts
            concept = self._touch(word, word, source, weight)
            if not concept.name:
                concept.name = surfaces.get(word, word)
            if not known:
                new_keys.append(word)
            if len(concept.examples) < self.config.max_examples:
                snippet = " ".join(str(text or "").split())[:160]
                if snippet and snippet not in concept.examples:
                    concept.examples.append(snippet)
        self._link_window(words, weight * 0.5)
        self.save()
        return {"new": new_keys, "linked": max(0, len(words) - 1)}

    def teach(
        self,
        subject: str,
        definition: str,
        *,
        source: str = "user",
        confidence: float = 0.9,
    ) -> bool:
        """Записать объяснение.

        Человеческое объяснение — высшая точность (0.9). То, что она нашла
        сама в интернете, — заметно ниже (0.5): это пересказ чужого текста.
        """
        self.load()
        name = _normalize(subject)
        if not name or not definition:
            return False
        key = _stem(name.split()[-1])
        concept = self._concepts.get(key)
        if concept is None:
            concept = Concept(key=key, name=name, first_seen=_now())
            self._concepts[key] = concept
            self._prune()
        concept.name = name
        concept.definition = " ".join(str(definition).split())[:300]
        concept.confidence = max(concept.confidence, float(confidence))
        concept.sources[source] = concept.sources.get(source, 0) + 1
        concept.last_seen = _now()
        # Объяснение закрывает вопрос: ей больше не нужно это узнавать.
        for item in self._questions:
            if item.subject in {key, name}:
                item.answered = True
        self.save()
        return True

    def _extract_definitions(self, text: str, source: str) -> list[str]:
        taught: list[str] = []
        for pattern in (_DEFINITION, _MEANING):
            for match in pattern.finditer(str(text or "")):
                subject = match.group("subject").strip()
                definition = match.group("definition").strip()
                if (
                    subject
                    and definition
                    and _valid_definition_subject(subject)
                    and self.teach(subject, definition, source=source)
                ):
                    taught.append(subject)
        return taught

    def _maybe_ask(
        self,
        words: list[str],
        significance: float,
        new_keys: list[str],
        source: str,
        proper: set[str],
        text: str = "",
    ) -> list[str]:
        """Завести вопросы о непонятном и важном.

        Спрашивать имеет смысл про то, что похоже на имя или название: про
        обычные слова человек объяснять не обязан.
        """
        opened: list[str] = []
        if significance < self.config.question_salience:
            return opened
        asked = {item.subject for item in self._questions if not item.answered}
        for word in new_keys:
            if word not in proper or word in asked:
                continue
            if len(self._questions) >= self.config.max_questions:
                break
            concept = self._concepts.get(word)
            if concept is not None and concept.definition:
                continue
            self._questions.append(
                OpenQuestion(
                    subject=word,
                    text=f"Что такое «{concept.name if concept and concept.name else word}»?",
                    why="впервые встретила это в важном для нас разговоре",
                    salience=float(significance),
                    source=source,
                    created=_now(),
                    kind=self._kind_of(text),
                )
            )
            asked.add(word)
            opened.append(word)
        return opened

    @staticmethod
    def _kind_of(text: str) -> str:
        """Про него самого это или про мир: узнавать придётся по-разному."""
        lowered = f" {str(text or '').casefold()} "
        if any(marker in lowered for marker in _PERSON_MARKERS):
            return "person"
        return "thing"

    # --- чтение ----------------------------------------------------------

    def recall(self, text: str, *, limit: int = 6) -> list[dict[str, Any]]:
        """Какие понятия встречаются в тексте (по имени или по сходству)."""
        self.load()
        if not self._concepts:
            return []
        words = _tokens(text)
        found: dict[str, dict[str, Any]] = {}
        for word in words:
            vector = self._vector(word)
            for key, concept in self._concepts.items():
                score = 1.0 if key == word else 0.0
                if not score and concept.prototype and vector:
                    score = _cosine(vector, concept.prototype)
                if score < self.config.match_threshold:
                    continue
                current = found.get(key)
                if current is None or score > current["score"]:
                    found[key] = {
                        "key": key,
                        "name": concept.name or key,
                        "definition": concept.definition,
                        "score": round(score, 3),
                        "count": concept.count,
                        "valence": round(concept.valence, 3),
                        "sources": dict(concept.sources),
                    }
        ranked = sorted(found.values(), key=lambda item: -item["score"])
        return ranked[:limit]

    def neighbours(self, key: str, *, limit: int = 6) -> list[dict[str, Any]]:
        """Что обычно встречается рядом с понятием."""
        self.load()
        edges = [
            edge
            for edge in self._associations.values()
            if key in (edge.a, edge.b)
        ]
        edges.sort(key=lambda edge: -edge.weight)
        result: list[dict[str, Any]] = []
        for edge in edges[:limit]:
            other = edge.b if edge.a == key else edge.a
            concept = self._concepts.get(other)
            result.append(
                {
                    "key": other,
                    "name": (concept.name if concept and concept.name else other),
                    "weight": round(edge.weight, 2),
                }
            )
        return result

    def attention(self, question: OpenQuestion, *, now: float | None = None) -> float:
        """Сколько внимания вопрос держит сейчас.

        Это не таймер, который заставляет её спросить. Внимание угасает
        само: если вопрос не волнует, он отпускает и больше не тянет.
        Попытки без ответа тоже гасят интерес: дважды спросила — значит,
        выяснила, что оттуда ответа не будет.
        """
        moment = time.time() if now is None else float(now)
        age_min = max(0.0, (moment - float(question.created or moment)) / 60.0)
        decay = math.exp(-age_min / max(1.0, float(self.config.question_focus_minutes)))
        pull = float(question.salience) * decay
        pull *= max(0.1, 1.0 - 0.35 * int(question.attempts))
        if question.studied:
            pull *= 0.6
        return max(0.0, min(1.0, pull))

    def open_questions(self, *, now: float | None = None) -> list[dict[str, Any]]:
        """Незакрытые вопросы с тем, сколько внимания каждый держит.

        Список — это не план действий. Здесь только то, что её занимает:
        что она хочет понять и насколько сильно тянет прямо сейчас.
        """
        self.load()
        moment = time.time() if now is None else float(now)
        result: list[dict[str, Any]] = []
        for item in self._questions:
            if item.answered:
                continue
            pull = self.attention(item, now=moment)
            if pull <= 0.01:
                continue
            result.append(
                {
                    "subject": item.subject,
                    "text": item.text,
                    "why": item.why,
                    "kind": item.kind,
                    "attempts": item.attempts,
                    "studied": item.studied,
                    "pull": round(pull, 3),
                }
            )
        result.sort(key=lambda entry: -entry["pull"])
        return result

    def pull(self, *, now: float | None = None) -> float:
        """Общее натяжение: насколько сильно её тянет узнать что-то сейчас."""
        open_items = self.open_questions(now=now)
        if not open_items:
            return 0.0
        return max(0.0, min(1.0, max(item["pull"] for item in open_items)))

    def mark_asked(self, subject: str, *, now: float | None = None) -> bool:
        """Она спросила: это её память о том, что она уже пыталась."""
        self.load()
        key = _stem(_normalize(subject).split()[-1]) if subject else ""
        changed = False
        for item in self._questions:
            if item.subject == key or item.subject == _normalize(subject):
                item.attempts += 1
                item.last_asked = time.time() if now is None else float(now)
                changed = True
        if changed:
            self.save()
        return changed

    def mark_studied(self, subject: str) -> bool:
        """Она изучила это сама: вопрос не исчезает, но тянет слабее."""
        self.load()
        key = _stem(_normalize(subject).split()[-1]) if subject else ""
        changed = False
        for item in self._questions:
            if item.subject == key or item.subject == _normalize(subject):
                item.studied = True
                changed = True
        if changed:
            self.save()
        return changed

    def questions(self, *, limit: int = 5, unanswered_only: bool = True) -> list[dict[str, Any]]:
        self.load()
        items = [item for item in self._questions if not item.answered or not unanswered_only]
        items.sort(key=lambda item: -item.salience)
        return [item.to_dict() for item in items[:limit]]

    def answer_question(self, subject: str, definition: str) -> bool:
        """Вопрос закрыт: человек объяснил."""
        self.load()
        subject = _normalize(subject)
        taught = self.teach(subject, definition, source="user")
        for item in self._questions:
            if item.subject == subject:
                item.answered = True
        self.save()
        return taught

    def summary(self) -> str:
        """Короткая сводка о том, что она уже знает и что её занимает.

        Это не план: здесь нет заготовленных действий. Есть её знания и то,
        что сейчас тянет — а как она поступит, решает она сама.
        """
        self.load()
        if not self._concepts:
            return ""
        named = [
            concept
            for concept in self._concepts.values()
            if concept.definition or concept.confidence >= 0.5
        ][:6]
        pulling = self.open_questions()[:3]
        parts: list[str] = []
        if named:
            parts.append(
                "что я уже поняла: "
                + "; ".join(
                    f"{concept.name} — {concept.definition}" if concept.definition else concept.name
                    for concept in named
                )
            )
        if pulling:
            parts.append(
                "что меня тянет узнать: "
                + "; ".join(
                    f"{item['text']} ({item['kind']})" for item in pulling
                )
            )
        return "\n".join(parts)

    def stats(self) -> dict[str, Any]:
        self.load()
        return {
            "concepts": len(self._concepts),
            "named": sum(1 for item in self._concepts.values() if item.definition),
            "associations": len(self._associations),
            "open_questions": sum(1 for item in self._questions if not item.answered),
            "examples": sum(item.count for item in self._concepts.values()),
        }


def _cosine(left: list[float], right: list[float]) -> float:
    if not left or not right:
        return 0.0
    size = min(len(left), len(right))
    dot = sum(left[index] * right[index] for index in range(size))
    norm_left = math.sqrt(sum(value * value for value in left[:size]))
    norm_right = math.sqrt(sum(value * value for value in right[:size]))
    if not norm_left or not norm_right:
        return 0.0
    return dot / (norm_left * norm_right)
