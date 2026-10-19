"""Чтение людей: чужие эмоции по тексту.

Здесь «эмпатия» понимается не как утешение, а как умение читать состояние
другого: по реплике, по отрывку книги, по чужому сообщению — кто перед тобой
и что он чувствует. Персонажи книг — тоже люди для чтения: в них эмоция видна
не в прилагательных, а в действиях («плакал», «сжал кулаки», «отвернулся»).

Три механики, из которых это состоит:

  1. Чтение по тексту — модель (структурированный вызов), а если она
     недоступна, эвристика по словам и поступкам.
  2. Чтение именно его — что в эту минуту чувствует собеседник, с указанием
     заметности, чтобы не выдумывать его состояние.
  3. Память о его предпочтениях — «не советуй», «просто послушай» — записывается
     в профиль и в факты, чтобы соблюдаться дальше, а не забываться к вечеру.

Ничего из этого не выдумывает состояние насильно: у каждой метки есть заметность,
а «ничего явного» остаётся честным ответом.
"""

from __future__ import annotations

import logging
import re
import sqlite3
from dataclasses import dataclass
from typing import Any

from .emotions.core import EMOTIONS
from .memory.store import list_profile, record_activity, set_profile

log = logging.getLogger(__name__)

# Ключ в таблице profile: как он просит с ним обращаться.
PROFILE_KEY = "support"

# Слова, по которым читается его состояние. Порядок важен: сильное перекрывает
# слабое (потеря важнее усталости).
_HIS_HINTS: tuple[tuple[str, tuple[str, ...], float], ...] = (
    (
        "грусть",
        (
            "умер", "умерла", "умерли", "не стало", "потерял", "потеряла", "смерть",
            "тяжело", "плачу", "слёзы", "слезы", "скучаю", "тоска", "больно",
            "похорон", "хоронил", "расставани", "хорошо, что ты был",
        ),
        0.7,
    ),
    (
        "тревога",
        (
            "боюсь", "страшно", "тревожно", "волнуюсь", "паника", "нервничаю",
            "стресс", "экзамен", "собеседовани", "не сплю", "не выспал",
        ),
        0.65,
    ),
    (
        "злость",
        ("злюсь", "злит", "бесит", "разозлил", "наорал", "кричал", "хамит", "взбесил"),
        0.7,
    ),
    (
        "раздражение",
        ("надоел", "достал", "опять ты", "недоволен", "устал от", "бесишь"),
        0.55,
    ),
    (
        "радость",
        (
            "люблю", "рад", "радостно", "здорово", "отлично", "круто", "ура",
            "выиграл", "получилось", "спасибо", "обнял", "хорошо что",
        ),
        0.55,
    ),
    (
        "скука",
        ("скучно", "нечего делать", "нечем заняться", "нудно", "рутина", "тоска от"),
        0.4,
    ),
    (
        "усталость",
        ("устал", "устала", "вымотан", "вымотала", "нет сил", "не могу больше", "вымотан"),
        0.5,
    ),
)

# Все метки, которые мы умеем читать у него.
HIS_LABELS: tuple[str, ...] = tuple(label for label, _, _ in _HIS_HINTS) + ("спокойно",)

# Что уместно, когда он в таком состоянии. Это не утешительные слова,
# а указание, чего не делать и что делать вместо этого.
SUPPORT_HINTS: dict[str, str] = {
    "грусть": (
        "Ему плохо. Не бодри его и не хватайся сразу за решение: "
        "сначала признай, что ему тяжело, и побудь рядом."
    ),
    "тревога": (
        "Он тревожится. Говори спокойно и конкретно, без шуток; "
        "помоги разложить ситуацию на части, а не утешай."
    ),
    "злость": (
        "Он злится. Не оправдывай, не защищай и не переводи в шутку: "
        "признай, что это и правда бесит."
    ),
    "раздражение": (
        "Он раздражён. Не спорь и не оправдывайся: коротко признай и дай ему место."
    ),
    "радость": (
        "У него радостно. Раздели её, но не перетягивай на себя и не обесценивай."
    ),
    "скука": "Ему скучно. Предложи что-то вместе или дай тишину, а не лекцию.",
    "усталость": "Он устал. Не требуй от него энергии и не предлагай ничего сложного.",
}

# Что он прямо просит соблюдать. Ключевые слова -> как с ним обращаться.
_PREFERENCE_RULES: tuple[tuple[tuple[str, ...], str], ...] = (
    (
        ("не советуй", "без советов", "не надо советов", "советы не нужны", "не нужны советы"),
        "когда ему плохо, не давать советов",
    ),
    (
        ("просто послушай", "послушай меня", "только послушай", "просто слушай"),
        "когда он говорит, просто слушать",
    ),
    (("не утешай", "не надо утешать", "утешать не надо"), "не утешать дежурными словами"),
    (("не смейся", "не шути", "без шуток", "не шути мне"), "не шутить, когда ему плохо"),
    (("не спрашивай", "не надо спрашивать", "хватит вопросов"), "не засыпать его вопросами"),
)


def detect_his_state(text: str) -> tuple[str, float]:
    """Что он, по-твоему, чувствует: (метка, заметность 0..1).

    Эвристика по словам — запасной путь, когда модель оценки недоступна.
    """
    lowered = (text or "").lower()
    for label, words, strength in _HIS_HINTS:
        if any(word in lowered for word in words):
            bump = 0.0
            if text.isupper() or text.count("!") >= 2:
                bump = 0.1
            return label, min(1.0, strength + bump)
    return "", 0.0


def support_hint(label: str) -> str:
    """Как с ним быть в этом состоянии. Пусто — если состояние обычное."""
    return SUPPORT_HINTS.get(label, "")


def his_state_line(label: str, strength: float) -> str:
    """Строка для промпта: что он чувствует и как с ним быть."""
    if not label or strength < 0.3:
        return ""
    intensity = "заметно" if strength >= 0.5 else "едва заметно"
    line = f"Что он, по-твоему, сейчас чувствует: {label} ({intensity})."
    hint = support_hint(label)
    if hint:
        line += f" {hint}"
    return line


def detect_preferences(text: str) -> list[str]:
    """Что он прямо сказал, как с ним обращаться."""
    lowered = (text or "").lower()
    found: list[str] = []
    for words, preference in _PREFERENCE_RULES:
        if any(word in lowered for word in words) and preference not in found:
            found.append(preference)
    return found


def load_preferences(conn: sqlite3.Connection) -> list[str]:
    """Ранее сказанные им предпочтения — она помнит, как с ним быть."""
    raw = (list_profile(conn).get(PROFILE_KEY) or "").strip()
    return [item.strip() for item in raw.split(";") if item.strip()]


def remember_preferences(conn: sqlite3.Connection, text: str) -> list[str]:
    """Запомнить новое сказанное им. Возвращает то, что добавилось.

    Пишем и в профиль (это всегда видно в промпте), и в факты (это видно в панели
    и в памяти), чтобы предпочтение не потерялось вместе с загрузкой профиля.
    """
    fresh = [item for item in detect_preferences(text) if item not in load_preferences(conn)]
    if not fresh:
        return []
    prefs = load_preferences(conn) + fresh
    set_profile(conn, PROFILE_KEY, "; ".join(prefs))
    for preference in fresh:
        _add_fact_once(conn, f"он просит: {preference}")
    record_activity(
        conn, "notes", target="empathy", result="запомнила, как с ним обращаться: " + ", ".join(fresh)
    )
    return fresh


def preferences_line(preferences: list[str]) -> str:
    """Строка для промпта: что он просит соблюдать."""
    if not preferences:
        return ""
    return "Он говорил, как с ним обращаться: " + "; ".join(preferences) + "."


def _add_fact_once(conn: sqlite3.Connection, text: str) -> int | None:
    """Факт добавляется один раз: повторяться он не должен."""
    from .memory.store import add_fact

    row = conn.execute("SELECT id FROM facts WHERE text = ?", (text,)).fetchone()
    if row is not None:
        return int(row["id"])
    return add_fact(conn, text, subject="relationship", importance=0.7)


def describe(conn: sqlite3.Connection) -> dict[str, Any]:
    """Сводка для панели: чему он научил её обращаться с собой."""
    return {"preferences": load_preferences(conn)}


# --- чтение людей по тексту --------------------------------------------------

# Метки, которые мы умеем называть у человека: те же, что у неё самой, плюс
# «усталость» — для людей это состояние самое обычное.
PERSON_LABELS: tuple[str, ...] = tuple(EMOTIONS) + ("усталость",)

READ_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "people": {
            "type": "array",
            "description": "люди, о которых говорится в тексте",
            "items": {
                "type": "object",
                "properties": {
                    "who": {
                        "type": "string",
                        "description": "кто это: имя, роль («начальник», «мама»), «он», «она», «рассказчик»",
                    },
                    "emotion": {
                        "type": "string",
                        "description": f"что он чувствует: {', '.join(PERSON_LABELS)}",
                    },
                    "intensity": {"type": "number", "description": "насколько сильно, 0..1"},
                    "evidence": {
                        "type": "string",
                        "description": "слова или поступки, по которым это видно",
                    },
                },
                "required": ["who", "emotion", "intensity", "evidence"],
            },
        }
    },
    "required": ["people"],
}


@dataclass
class PersonState:
    """Состояние одного человека, прочитанного в тексте."""

    who: str
    emotion: str
    intensity: float
    evidence: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "who": self.who,
            "emotion": self.emotion,
            "intensity": round(self.intensity, 2),
            "evidence": self.evidence,
        }


async def read_people(
    text: str, router: Any = None, context: str = ""
) -> tuple[list[PersonState], str]:
    """Кто и что чувствует в тексте. Возвращает (люди, источник model|heuristic).

    Модель читает лучше — она видит иронию, недосказанность и привычки человека.
    Эвристика — запасной путь: она смотрит на слова и поступки, а потому
    работает даже в вязкой полосе, где модель недоступна.
    """
    text = (text or "").strip()
    if not text:
        return [], "heuristic"
    if router is not None:
        try:
            data = await router.structured(
                "appraisal",
                [
                    {
                        "role": "system",
                        "content": (
                            "Ты читаешь эмоции людей в тексте: и живых, и вымышленных. "
                            "Называй, что именно чувствует каждый, насколько сильно, "
                            "и показывай, по каким словам или поступкам это видно. "
                            "Не выдумывай: если чувство не читается — не пиши его. "
                            "Отвечай по-русски."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Источник: {context or 'неизвестно'}\n\n"
                            f"Текст:\n{text[:4000]}"
                        ),
                    },
                ],
                READ_SCHEMA,
            )
            people = _people_from_model(data)
            if people:
                return people, "model"
        except Exception as exc:  # noqa: BLE001 - чтение не должно ломать разговор
            log.info("Прочитать людей не вышло (%s), беру эвристику", type(exc).__name__)
    return _people_from_words(text), "heuristic"


def _people_from_model(data: dict[str, Any]) -> list[PersonState]:
    people: list[PersonState] = []
    for item in (data.get("people") or [])[:6]:
        if not isinstance(item, dict):
            continue
        who = str(item.get("who", "")).strip()[:40]
        emotion = str(item.get("emotion", "")).strip()
        if not who or emotion not in PERSON_LABELS:
            continue
        try:
            intensity = max(0.0, min(1.0, float(item.get("intensity", 0.4) or 0.4)))
        except (TypeError, ValueError):
            intensity = 0.4
        people.append(
            PersonState(
                who=who,
                emotion=emotion,
                intensity=intensity,
                evidence=str(item.get("evidence", ""))[:120],
            )
        )
    return people


# Роли и обращения, по которым видно, о ком речь.
_ROLES: tuple[str, ...] = (
    "мама", "мать", "папа", "отец", "брат", "сестра", "муж", "жена", "сын", "дочь",
    "начальник", "начальница", "босс", "директор", "друг", "подруга", "коллега",
    "сосед", "врач", "учитель", "учительница", "психолог", "няня", "малыш",
    "мальчик", "девочка", "женщина", "мужчина", "старик", "старуха", "незнакомец",
    "незнакомка", "клиент", "пациент", "водитель", "продавец", "официант",
)

# Поступки говорят о чувстве громче прилагательных. Порядок — от сильных к слабым.
_CUES: tuple[tuple[str, str, float], ...] = (
    ("рыдал", "грусть", 0.75), ("плак", "грусть", 0.7), ("слёз", "грусть", 0.65),
    ("слез", "грусть", 0.65), ("горьк", "грусть", 0.6), ("тоск", "грусть", 0.6),
    ("одинок", "грусть", 0.5),
    ("закричал", "злость", 0.75), ("закричала", "злость", 0.75), ("крикнул", "злость", 0.7),
    ("крикнула", "злость", 0.7), ("орал", "злость", 0.7), ("орала", "злость", 0.7),
    ("сжал кулак", "злость", 0.7), ("сжала кулак", "злость", 0.7), ("вскочил", "злость", 0.65),
    ("вскочила", "злость", 0.65), ("ненавист", "злость", 0.75), ("взбесил", "злость", 0.7),
    ("покраснел", "стыд", 0.65), ("покраснела", "стыд", 0.65), ("заикался", "стыд", 0.6),
    ("заикалась", "стыд", 0.6), ("смущ", "стыд", 0.6), ("стыд", "стыд", 0.7),
    ("улыбнул", "радость", 0.55), ("улыбнула", "радость", 0.55), ("рассмеял", "радость", 0.7),
    ("рассмеяла", "радость", 0.7), ("смеял", "радость", 0.6), ("смеяла", "радость", 0.6),
    ("восторг", "радость", 0.7), ("обрадовал", "радость", 0.7), ("радостно", "радость", 0.6),
    ("дрож", "тревога", 0.7), ("тряс", "тревога", 0.6), ("испуг", "тревога", 0.7),
    ("страх", "тревога", 0.7), ("затаил дыхание", "тревога", 0.75), ("волн", "тревога", 0.5),
    ("вздохн", "усталость", 0.55), ("выдохн", "усталость", 0.5), ("устал", "усталость", 0.6),
    ("устала", "усталость", 0.6), ("вымотан", "усталость", 0.65), ("нет сил", "усталость", 0.6),
    ("молчал", "обида", 0.5), ("молчала", "обида", 0.5), ("не ответил", "обида", 0.55),
    ("не ответила", "обида", 0.55), ("обидел", "обида", 0.65), ("обидно", "обида", 0.6),
    ("отвернул", "обида", 0.5), ("отвернула", "обида", 0.5), ("замолчал", "обида", 0.55),
    ("заскучал", "скука", 0.6), ("скучно", "скука", 0.55), ("тоскливо", "скука", 0.5),
    ("обнял", "тепло", 0.6), ("обняла", "тепло", 0.6), ("погладил", "тепло", 0.5),
    ("согрел", "тепло", 0.5), ("покачал головой", "обида", 0.45),
)

# Частые слова в начале фразы — не имена.
_STOP_CAPS = {
    "он", "она", "они", "я", "мы", "ты", "вы", "это", "и", "но", "а", "в", "на", "с",
    "к", "по", "из", "о", "что", "как", "если", "когда", "вот", "да", "нет", "всё",
    "все", "весь", "мой", "твой", "его", "её", "их", "наш", "ваш", "у", "за", "для",
    "уже", "ещё", "только", "даже", "было", "был", "была", "стал", "стала", "так",
    "там", "тогда", "потом", "потому", "чтобы", "чем", "через", "без", "под", "над",
    "после", "перед", "между", "очень", "более", "менее", "либо", "или",
}

_PRONOUNS = ("он", "она", "они", "я")


def _people_from_words(text: str) -> list[PersonState]:
    """Эвристика: чувство видно по словам и поступкам.

    Кто в фразе — первое лицо или роль, к которому относится поступок.
    """
    found: dict[str, PersonState] = {}
    last_who = ""
    for sentence in re.split(r"[.!?…;:\n]+", text):
        for clause in sentence.split(","):
            who = _who_in(clause) or last_who
            cue = _cue_in(clause)
            if cue is None:
                continue
            emotion, strength = cue
            if not who:
                who = "тот, о ком речь"
            last_who = who
            current = found.get(who)
            if current is None or strength > current.intensity:
                found[who] = PersonState(
                    who=who, emotion=emotion, intensity=strength, evidence=clause.strip()[:80]
                )
    return sorted(found.values(), key=lambda person: person.intensity, reverse=True)[:6]


def _cue_in(clause: str) -> tuple[str, float] | None:
    lowered = clause.lower()
    best: tuple[str, float] | None = None
    for needle, emotion, strength in _CUES:
        if needle in lowered and (best is None or strength > best[1]):
            best = (emotion, strength)
    return best


def _who_in(clause: str) -> str:
    lowered = clause.lower()
    for role in _ROLES:
        if role in lowered:
            return role
    names = [
        token
        for token in re.findall(r"[А-ЯЁ][а-яё]+", clause)
        if token.lower() not in _STOP_CAPS
    ]
    if names:
        return names[0]
    for pronoun in _PRONOUNS:
        match = re.search(rf"\b{pronoun}\b", lowered)
        if match:
            return "рассказчик" if pronoun == "я" else pronoun
    return ""


def people_line(people: list[PersonState]) -> str:
    """Строка для промпта: кого и что она прочитала в тексте."""
    if not people:
        return ""
    parts = [f"{person.who} — {person.emotion} ({person.intensity:.2f})" for person in people]
    return "Ты прочитала в тексте: " + "; ".join(parts) + "."

