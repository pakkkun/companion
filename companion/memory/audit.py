"""Аудит памяти: дубли, важность и «кто».

Факты копятся месяцами, и в них попадает всё: повторы одного и того же,
мелочи, состояние экрана, а иногда и выдумки. Разбирать это руками муторно,
поэтому аудит спрашивает модель по каждому факту: оставить, удалить или
переоценить. Модель здесь — судья, а не писатель: текст факта она не меняет.

Порядок работы:
1. дубли ищутся в коде (смысловое совпадение формулировок);
2. модель решает по каждому оставшемуся факту: оставить или удалить, и если
   оставить — какая у него важность и кто в нём упомянут;
3. решения применяются: лишнее удаляется, важность и «кто» переписываются.
"""

from __future__ import annotations

import logging
import re
import sqlite3
from typing import Any

from ..config import MemoryTiers

log = logging.getLogger(__name__)

# Кто бывает у факта. Всё, что не в этом списке, — опечатка модели.
SUBJECTS = ("user", "her", "relationship", "project")

# Порог, с которого два факта считаются одним и тем же.
DUPLICATE_SIMILARITY = 0.6
# Сколько пар в одном запросе к модели: больше — модель путается.
AUDIT_BATCH = 20

AUDIT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "facts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer", "description": "id факта из списка"},
                    "action": {
                        "type": "string",
                        "description": "keep — оставить, drop — удалить",
                    },
                    "importance": {"type": "number", "description": "новая важность 0..1"},
                    "subject": {
                        "type": "string",
                        "description": "user | her | relationship | project",
                    },
                    "reason": {"type": "string", "description": "почему так, коротко"},
                },
                "required": ["id", "action", "importance", "subject", "reason"],
            },
        }
    },
    "required": ["facts"],
}

RUBRIC = """Ты проверяешь память: записи о человеке, которых она накопила.

Иногда один и тот же факт записан несколько раз, чуть разными словами.
Если два факта говорят об одном и том же — оставь только один, а второй
пометь как drop (в причине напиши, что это дубль).

Для каждого факта реши:
- drop — удалить. Так помечай: выдумку (этого не было и быть не могло),
  ошибку (запись не соответствует смыслу), ненужную мелочь (состояние экрана,
  какая программа или игра была открыта, разовый интерес, чей-то отзыв
  впрямь, разбор разговора вместо факта);
- keep — оставить. Это настоящий факт о нём, о ней самой или об отношениях.

Для оставляемых переоцени важность:
- 0.0–0.3 — не хранить вовсе: разовый интерес, деталь момента;
- 0.3–0.6 — мелочь: привычка, что он любит, чем занят по мелочи;
- 0.6–1.0 — то, что меняет её отношение к нему: обещания, характер, важное
  в его жизни, то, как он с ней общается. Высокая оценка редка.

И «кто»: user — факт о нём; her — о ней самой; relationship — про то, как вы
с ним; project — про дело. Если в «кто» стоит мусор (например «другой
ИИ-агент» или «correction») — поставь правильный.

Текст факта не переписывай: отвечай только решением по каждому id."""


MERGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "groups": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "keeper": {"type": "integer", "description": "id факта, который остаётся"},
                    "duplicates": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": "id фактов-дублей, которые удаляются",
                    },
                },
                "required": ["keeper", "duplicates"],
            },
        }
    },
    "required": ["groups"],
}

MERGE_PROMPT = """Ты разбираешь память: список записанных фактов о человеке.

Найди группы фактов, которые говорят об одном и том же, но записаны по-разному:
например «Его зовут Пак» и «Он попросил называть его Пак», или «играет в
Elden Ring» и «играет в Elden Ring ночью с другом».

Возьми только настоящие дубли: разные факты (разные привычки, разные
проекты, разные обещания) не дубли, даже если слова похожи.

В каждой группе укажи keeper — тот факт, который остаётся: самый полный и
самый важный, а остальные идут в duplicates и удаляются. Если дублей нет —
верни пустой список групп."""


def _tokens(text: str) -> set[str]:
    return {word for word in re.findall(r"[а-яёa-z0-9]+", text.lower()) if len(word) > 2}


def similarity(left: str, right: str) -> float:
    """Насколько два факта говорят одинаково."""
    a, b = _tokens(left), _tokens(right)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def is_duplicate(left: str, right: str, threshold: float = DUPLICATE_SIMILARITY) -> bool:
    """Один факт ли это или два разных.

    Кроме похожих слов учитывается вхождение: «он любит пиво» и «он любит
    пиво и рыбу» — про одно и то же, хотя половина слов совпала лишь наполовину.
    """
    a, b = _tokens(left), _tokens(right)
    if not a or not b:
        return False
    smaller, bigger = (a, b) if len(a) <= len(b) else (b, a)
    if len(smaller) >= 3 and smaller <= bigger:
        return True
    return similarity(left, right) >= threshold


def find_duplicates(
    facts: list[dict[str, Any]], threshold: float = DUPLICATE_SIMILARITY
) -> list[list[int]]:
    """Группы одинаковых фактов (id). Внутри группы останется один."""
    groups: list[list[int]] = []
    by_id: dict[int, dict[str, Any]] = {}
    for fact in facts:
        fact_id = int(fact["id"])
        by_id[fact_id] = fact
        for group in groups:
            keeper = by_id[group[0]]
            if is_duplicate(str(keeper["text"]), str(fact["text"]), threshold):
                group.append(fact_id)
                break
        else:
            groups.append([fact_id])
    return [group for group in groups if len(group) > 1]


def pick_keeper(facts: list[dict[str, Any]], group: list[int]) -> int:
    """Кого из дубликатов оставить: самого важного, при равенстве — первого."""
    by_id = {int(fact["id"]): fact for fact in facts}
    members = [by_id[fid] for fid in group if fid in by_id]
    if not members:
        return group[0]
    keeper = max(
        members, key=lambda fact: (float(fact.get("importance") or 0.0), -int(fact["id"]))
    )
    return int(keeper["id"])


def subject_of(value: Any) -> str:
    """«Кто» у факта: только известные значения, остальное — user."""
    text = str(value or "").strip().lower()
    if text in SUBJECTS:
        return text
    if "relationship" in text or "отношен" in text:
        return "relationship"
    if "project" in text or "проект" in text:
        return "project"
    if "her" in text or text.startswith("она"):
        return "her"
    return "user"


class MemoryAuditor:
    """Разбор накопившейся памяти."""

    def __init__(self, router, tiers: MemoryTiers) -> None:  # noqa: ANN001 - Router
        self.router = router
        self.tiers = tiers

    async def audit(
        self,
        facts: list[dict[str, Any]],
        *,
        batch: int = AUDIT_BATCH,
    ) -> dict[int, dict[str, Any]]:
        """Решение по каждому факту: keep/drop, новая важность и «кто»."""
        decisions: dict[int, dict[str, Any]] = {}
        for start in range(0, len(facts), batch):
            chunk = facts[start : start + batch]
            payload = "\n".join(
                f"{fact['id']}. [{fact.get('subject')}] (важность {fact.get('importance')}) {fact['text']}"
                for fact in chunk
            )
            try:
                data = await self.router.structured(
                    "autonomy",
                    [
                        {"role": "system", "content": RUBRIC},
                        {"role": "user", "content": f"Факты:\n{payload}"},
                    ],
                    AUDIT_SCHEMA,
                )
            except Exception as exc:  # noqa: BLE001 - аудит не обязан быть умным
                log.info("Аудит партии не удался (%s)", type(exc).__name__)
                continue
            for item in data.get("facts") or []:
                if not isinstance(item, dict):
                    continue
                try:
                    fact_id = int(item.get("id"))
                except (TypeError, ValueError):
                    continue
                decisions[fact_id] = {
                    "action": "drop" if str(item.get("action")) == "drop" else "keep",
                    "importance": max(0.0, min(1.0, float(item.get("importance") or 0.0))),
                    "subject": subject_of(item.get("subject")),
                    "reason": str(item.get("reason") or "")[:200],
                }
        return decisions

    async def find_duplicates(
        self, facts: list[dict[str, Any]], *, batch: int = 40
    ) -> list[dict[str, Any]]:
        """Группы настоящих дублей: слова разные, смысл один.

        Лексическая проверка находит только очевидные повторы. Смысловые
        дубли («Его зовут Пак» и «Он просил называть его Пак») видно только
        глазами — их и ищем отдельным запросом.
        """
        groups: list[dict[str, Any]] = []
        for start in range(0, len(facts), batch):
            chunk = facts[start : start + batch]
            payload = "\n".join(
                f"{fact['id']}. [{fact.get('subject')}] {fact['text']}" for fact in chunk
            )
            try:
                data = await self.router.structured(
                    "autonomy",
                    [
                        {"role": "system", "content": MERGE_PROMPT},
                        {"role": "user", "content": f"Факты:\n{payload}"},
                    ],
                    MERGE_SCHEMA,
                )
            except Exception as exc:  # noqa: BLE001 - аудит не обязан быть умным
                log.info("Поиск дублей не удался (%s)", type(exc).__name__)
                continue
            for group in data.get("groups") or []:
                if not isinstance(group, dict):
                    continue
                try:
                    keeper = int(group.get("keeper"))
                    duplicates = [int(item) for item in group.get("duplicates") or []]
                except (TypeError, ValueError):
                    continue
                if duplicates and keeper not in duplicates:
                    groups.append({"keeper": keeper, "duplicates": duplicates})
        return groups


def apply_decisions(
    conn: sqlite3.Connection,
    facts: list[dict[str, Any]],
    decisions: dict[int, dict[str, Any]],
    *,
    duplicate_ids: set[int] | None = None,
    tiers: MemoryTiers | None = None,
) -> dict[str, Any]:
    """Применить решения: удалить лишнее, переоценить остальное.

    Факт с важностью ниже порога забывания тоже удаляется: ниже этого порога
    память мусор не хранит, держать его в базе незачем.
    """
    duplicate_ids = duplicate_ids or set()
    tiers = tiers or MemoryTiers()
    kept = 0
    dropped = 0
    rescaled = 0
    reasons: dict[int, str] = {}
    for fact in facts:
        fact_id = int(fact["id"])
        if fact_id in duplicate_ids:
            conn.execute("DELETE FROM facts WHERE id = ?", (fact_id,))
            dropped += 1
            reasons[fact_id] = "дубль"
            continue
        decision = decisions.get(fact_id)
        if not decision:
            kept += 1
            continue
        if decision["action"] == "drop":
            conn.execute("DELETE FROM facts WHERE id = ?", (fact_id,))
            dropped += 1
            reasons[fact_id] = decision.get("reason") or "выдумано или не нужно"
            continue
        importance = float(decision["importance"])
        subject = str(decision["subject"])
        if tiers and importance < tiers.forget:
            conn.execute("DELETE FROM facts WHERE id = ?", (fact_id,))
            dropped += 1
            reasons[fact_id] = "ниже порога: мусор"
            continue
        changed = (
            abs(float(fact.get("importance") or 0.0) - importance) > 0.01
            or str(fact.get("subject") or "") != subject
        )
        if changed:
            conn.execute(
                "UPDATE facts SET importance = ?, subject = ? WHERE id = ?",
                (importance, subject, fact_id),
            )
            rescaled += 1
        kept += 1
    return {"kept": kept, "dropped": dropped, "rescaled": rescaled, "reasons": reasons}


def plan(
    facts: list[dict[str, Any]], threshold: float = DUPLICATE_SIMILARITY
) -> dict[str, Any]:
    """Что считается дублями: план уборки до обращения к модели."""
    groups = find_duplicates(facts, threshold)
    by_id = {int(fact["id"]): fact for fact in facts}
    duplicate_ids: set[int] = set()
    keepers: list[int] = []
    for group in groups:
        keeper = pick_keeper(facts, group)
        keepers.append(keeper)
        for fact_id in group:
            if fact_id != keeper:
                duplicate_ids.add(fact_id)
    return {
        "groups": groups,
        "keepers": keepers,
        "duplicate_ids": duplicate_ids,
        "texts": {
            str(by_id[fid]["id"]): str(by_id[fid]["text"]) for group in groups for fid in group
        },
    }


__all__ = [
    "MemoryAuditor",
    "apply_decisions",
    "find_duplicates",
    "is_duplicate",
    "pick_keeper",
    "plan",
    "similarity",
    "subject_of",
    "SUBJECTS",
]
