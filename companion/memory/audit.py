"""Аудит памяти: дубли, важность и «кто».

Факты копятся месяцами, и в них попадает всё: повторы одного и того же,
мелочи, состояние экрана, а иногда и выдумки. Разбирать это руками муторно,
поэтому аудит спрашивает модель по каждому факту: оставить, удалить или
переоценить. Модель здесь — судья, а не писатель: текст факта она меняет
только когда может выкинуть из него неподтверждённую часть, и даже тогда
правку проверяет код.

Порядок работы:
1. дубли ищутся в коде (смысловое совпадение формулировок);
2. для каждого факта собираются свидетельства: его собственные слова,
   наблюдения за машиной, её пересказы (см. companion/memory/evidence.py);
3. модель решает по каждому оставшемуся факту: оставить или удалить, и если
   оставить — какая у него важность, кто в нём упомянут и не выкинуть ли из
   текста неподтверждённое;
4. решения применяются: лишнее удаляется, важность, «кто» и текст переписываются.
"""

from __future__ import annotations

import logging
import re
import sqlite3
from typing import TYPE_CHECKING, Any

from ..config import MemoryTiers
from .evidence import Evidence, content_words

if TYPE_CHECKING:
    from ..llm.router import Router

log = logging.getLogger(__name__)

# Кто бывает у факта. Всё, что не в этом списке, — опечатка модели.
SUBJECTS = ("user", "her", "relationship", "project")
# Служебная метка: заметка о перекрытии факта. В промпт не попадает, стирается
# через месяц. Это не «кто», поэтому её нельзя приводить к обычным значениям.
MARKER_SUBJECT = "correction"

# Порог, с которого два факта считаются одним и тем же.
DUPLICATE_SIMILARITY = 0.6
# Сколько пар в одном запросе к модели: больше — модель путается.
AUDIT_BATCH = 20
# Со свидетельствами запрос тяжелее, поэтому фактов в нём меньше.
EVIDENCE_BATCH = 8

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


EVIDENCE_SCHEMA: dict[str, Any] = {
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
                    "text": {
                        "type": "string",
                        "description": (
                            "исправленный текст факта, если в нём есть неподтверждённая "
                            "часть. Только сокращение или уточнение: ничего нового."
                        ),
                    },
                    "reason": {"type": "string", "description": "почему так, коротко"},
                },
                "required": ["id", "action", "importance", "subject", "reason"],
            },
        }
    },
    "required": ["facts"],
}


EVIDENCE_PROMPT = """Ты проверяешь память компаньона: записи о человеке, которого она знает.

К каждому факту даны свидетельства:
- «Его слова» — то, что он говорил сам. Это лучшее свидетельство.
- «Наблюдения» — какие программы и окна у него открывались. Это тоже реальность.
- «Её слова» — её собственные пересказы. Слабое свидетельство: она могла
  перепутать окно или выдумать деталь, поэтому само по себе оно ничего не доказывает.

Реши по каждому факту:
- drop — удалить. Так помечай: выдумку (свидетельств нет, и скорее всего она
  придумала), ошибку (факт противоречит свидетельствам), ненужную мелочь
  (состояние экрана, какая программа или игра была открыта, разговор вместо
  факта, то, что уже неверно);
- keep — оставить, если свидетельства это подтверждают.

Если факт в целом верен, но в нём есть часть, которой в свидетельствах нет
(выдуманная деталь, устаревшее число, неверная оценка), верни исправленный
текст в поле «text»: только убрать или уточнить, НИЧЕГО НОВОГО не добавляя.
Правка лучше удаления: если ядро факта подтверждено, выброси только
неподтверждённую часть и оставь факт. Удаляй целиком только когда подтверждения
нет вовсе или факт врёт.

Важность:
- 0.0–0.3 — не хранить вовсе: разовый интерес, деталь момента;
- 0.3–0.6 — мелочь: привычка, что он любит, чем занят по мелочи;
- 0.6–1.0 — то, что меняет её отношение к нему: обещания, характер, важное
  в его жизни, то, как он с ней общается. Высокая оценка редка.

«Кто»: user — факт о нём; her — о ней самой; relationship — про то, как вы
с ним; project — про дело. Если в «кто» стоит мусор — поставь правильный.

Отвечай только решением по каждому id."""


def _tokens(text: str) -> set[str]:
    return {word for word in re.findall(r"[а-яёa-z0-9]+", text.lower()) if len(word) > 2}


# Отрицания: «он пьёт пиво» и «он не пьёт пиво» — это разные факты, и
# стирать один из них нельзя.
_NEGATION_WORDS = ("не", "нет", "ни", "никогда", "ничего", "без")


def _negation_signature(text: str) -> frozenset[str]:
    """Какие отрицания есть в тексте: по ним факты различаются.

    Раньше «не» (две буквы) выпадало из слов, и «он не пьёт пиво» считалось
    тем же, что «он пьёт пиво»: ночной проход мог удалить одно из двух
    утверждений и оставить противоположное.
    """
    words = re.findall(r"[а-яёa-z0-9]+", str(text or "").lower())
    return frozenset(word for word in words if word in _NEGATION_WORDS)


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

    Но утверждения с разным отрицанием — это разные факты: «пьёт пиво» и
    «не пьёт пиво» не сливаются.
    """
    if _negation_signature(left) != _negation_signature(right):
        return False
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
    """Кого из дубликатов оставить.

    Если один факт входит в другой («играет в Elden Ring» и «играет в Elden
    Ring в три ночи с другом»), остаётся более подробный: короткая запись
    теряла деталь, ради которой всё и затевалось. Если подробных нету —
    самый важный, при равенстве первый.
    """
    by_id = {int(fact["id"]): fact for fact in facts}
    members = [by_id[fid] for fid in group if fid in by_id]
    if not members:
        return group[0]
    texts = {int(fact["id"]): _tokens(str(fact.get("text") or "")) for fact in members}
    candidates: list[dict[str, Any]] = []
    for fact in members:
        fid = int(fact["id"])
        mine = texts[fid]
        if not mine:
            candidates.append(fact)
            continue
        # Этот факт короче и целиком содержится в другом — значит, подробнее
        # другой, и остаться должен он.
        inside_other = any(
            int(other["id"]) != fid and mine < texts[int(other["id"])]
            for other in members
        )
        if not inside_other:
            candidates.append(fact)
    if not candidates:
        candidates = members
    keeper = max(
        candidates, key=lambda item: (float(item.get("importance") or 0.0), -int(item["id"]))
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

    def __init__(self, router: Router, tiers: MemoryTiers) -> None:
        self.router = router
        self.tiers = tiers

    async def audit(
        self,
        facts: list[dict[str, Any]],
        *,
        batch: int = AUDIT_BATCH,
        evidence: dict[int, Evidence] | None = None,
    ) -> dict[int, dict[str, Any]]:
        """Решение по каждому факту: keep/drop, новая важность и «кто».

        Со свидетельствами модель видит, на чём держится факт, и может выкинуть
        из текста неподтверждённую часть. Правку текста проверяет safe_rewrite:
        модель не может добавить в факт ничего нового, только убрать.
        """
        decisions: dict[int, dict[str, Any]] = {}
        for start in range(0, len(facts), batch):
            chunk = facts[start : start + batch]
            payload = self._payload(chunk, evidence)
            prompt = EVIDENCE_PROMPT if evidence is not None else RUBRIC
            try:
                data = await self.router.structured(
                    "autonomy",
                    [
                        {"role": "system", "content": prompt},
                        {"role": "user", "content": f"Факты:\n{payload}"},
                    ],
                    EVIDENCE_SCHEMA if evidence is not None else AUDIT_SCHEMA,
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
                    "text": str(item.get("text") or "").strip(),
                    "reason": str(item.get("reason") or "")[:200],
                }
        return decisions

    @staticmethod
    def _payload(
        facts: list[dict[str, Any]], evidence: dict[int, Evidence] | None
    ) -> str:
        """Текст задания для модели: факты и, если есть, их свидетельства."""
        blocks: list[str] = []
        for fact in facts:
            fact_id = int(fact["id"])
            blocks.append(
                f"{fact_id}. [{fact.get('subject')}] (важность {fact.get('importance')}) "
                f"{fact['text']}"
            )
            if evidence is None:
                continue
            proof = evidence.get(fact_id)
            if proof is None:
                continue
            blocks.append(f"Свидетельства к факту {fact_id}:\n{proof.to_prompt()}")
        return "\n".join(blocks)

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


# Слова, которые можно добавить в текст факта без вреда: они ничего не
# утверждают, а только объясняют, откуда взято сказанное.
SAFE_EXTRA_WORDS = frozenset(
    {
        "по",
        "его",
        "её",
        "им",
        "ими",
        "слова",
        "словам",
        "словом",
        "подтверждено",
        "подтверждена",
        "подтверждены",
        "ещё",
        "также",
        "там",
        "тогда",
    }
)
# Отрицание меняет смысл факта на противоположный. «Не» и «нет» отменить
# нельзя: «не любит» и «любит» — разные факты. А вот мягкие («без», «ни»)
# лишь уточняют: ими можно пожертвовать, если уточнение не подтверждено.
HARD_NEGATIONS = frozenset({"не", "нет", "никогда", "ничего"})
SOFT_NEGATIONS = frozenset({"без", "ни", "нельзя"})
# Слова, с которых начинается фраза, именем не считаются.
_NUMBERS = re.compile(r"\d+")


def _all_words(text: str) -> list[str]:
    return re.findall(r"[а-яёa-z0-9]+", text.lower())


def _negations(text: str) -> set[str]:
    return {word for word in _all_words(text) if word in HARD_NEGATIONS | SOFT_NEGATIONS}


def _soft_negations(text: str) -> set[str]:
    return {word for word in _all_words(text) if word in SOFT_NEGATIONS}


def _numbers(text: str) -> set[str]:
    return set(_NUMBERS.findall(text))


def _proper_nouns(text: str) -> set[str]:
    """Слова с заглавной буквы внутри текста: имена и названия.

    Обычное слово с большой буквы именем не считается: если оно где-то в
    тексте написано строчными — значит, это просто слово.
    """
    lowercase_words = set(re.findall(r"[а-яёa-z]+", text))
    out: set[str] = set()
    for index, token in enumerate(re.findall(r"[^\s]+", text)):
        stripped = token.strip(".,!?()«»\"'")
        if not stripped or index == 0:
            continue
        if not stripped[:1].isupper():
            continue
        lowered = stripped.lower()
        if lowered in lowercase_words:
            continue
        out.add(lowered)
    return out


def safe_rewrite(original: str, corrected: str) -> str:
    """Принять ли правку текста факта, и какую.

    Модель может выкинуть из факта неподтверждённую часть, но не может
    дописать в него новое. Проверяем поэтому не букву в букву, а утверждение:
    новых слов быть не должно (кроме служебных), числа — только из исходного
    текста, отрицание — то же самое, имена — те же самые. Всё остальное
    отклоняется, и факт остаётся как был.
    """
    original_text = str(original or "").strip()
    corrected_text = str(corrected or "").strip()
    if not corrected_text or corrected_text == original_text:
        return original_text

    original_words = content_words(original_text)
    corrected_words = content_words(corrected_text)
    if not corrected_words:
        return original_text

    for word in corrected_words:
        if word in original_words or word in SAFE_EXTRA_WORDS:
            continue
        # Русская морфология: «рисую» и «рисует» — одно и то же слово.
        if any(
            len(word) >= 5
            and len(other) >= 5
            and (word[:4] == other[:4] or word[:5] == other[:5])
            for other in original_words
        ):
            continue
        log.info("Правка факта отклонена: слово «%s» не было в исходном тексте", word)
        return original_text

    original_negations = _negations(original_text)
    corrected_negations = _negations(corrected_text)
    hard_original = original_negations & HARD_NEGATIONS
    hard_corrected = corrected_negations & HARD_NEGATIONS
    if hard_original != hard_corrected:
        log.info("Правка факта отклонена: изменилось отрицание")
        return original_text
    if (corrected_negations & SOFT_NEGATIONS) - (original_negations & SOFT_NEGATIONS):
        log.info("Правка факта отклонена: добавлено уточнение через отрицание")
        return original_text

    if not _numbers(corrected_text) <= _numbers(original_text):
        log.info("Правка факта отклонена: появилось новое число")
        return original_text

    new_names = _proper_nouns(corrected_text) - _proper_nouns(original_text)
    if new_names:
        log.info("Правка факта отклонена: появилось новое имя %s", sorted(new_names))
        return original_text

    if len(corrected_text) > len(original_text) * 1.3 + 40:
        log.info("Правка факта отклонена: текок разросся")
        return original_text

    if len(corrected_words) < 2:
        return original_text
    return corrected_text


def final_text(original: str, decision: dict[str, Any]) -> str:
    """Текст факта после решения: правку модели проверяем, ручную — нет.

    Ручная правка — это решение человека: она идёт как есть, даже если
    добавляет слова. Правка модели проходит через safe_rewrite.
    """
    if decision.get("manual"):
        text = str(decision.get("text") or "").strip()
        return text or str(original)
    return safe_rewrite(str(original), str(decision.get("text") or ""))


def merge_groups(groups: list[list[int]]) -> list[list[int]]:
    """Объединить группы, в которых один факт попал в разные группы."""
    parent: dict[int, int] = {}

    def find(item: int) -> int:
        parent.setdefault(item, item)
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(left: int, right: int) -> None:
        a, b = find(left), find(right)
        if a != b:
            parent[max(a, b)] = min(a, b)

    for group in groups:
        members = [int(item) for item in group]
        for member in members[1:]:
            union(members[0], member)
    components: dict[int, list[int]] = {}
    for item in parent:
        components.setdefault(find(item), []).append(item)
    return [sorted(members) for members in components.values()]


def reconcile_duplicates(
    facts: list[dict[str, Any]],
    decisions: dict[int, dict[str, Any]],
    groups: list[tuple[int, list[int]]],
    *,
    strict: bool = False,
) -> list[tuple[int, list[int]]]:
    """Разобраться с дублями: из группы остаётся ровно один.

    Хранителя выбирают с оглядкой на решения: если модель собиралась удалить
    выбранного хранителя, остаётся следующий по важности — иначе группа
    вычеркнула бы оба факта, и знание пропало бы совсем.

    Важность важнее выбора модели: она склонна оставить менее полный факт
    просто потому, что он написан аккуратнее. При равенстве важности
    выигрывает тот, кого модель назвала хранителем.

    strict=True — хранителя задал человек, и его выбор не обсуждается.
    """
    by_id = {int(fact["id"]): fact for fact in facts}
    dropped = {
        fact_id
        for fact_id, decision in decisions.items()
        if str(decision.get("action")) == "drop"
    }

    def importance(fact_id: int) -> float:
        fact = by_id.get(fact_id)
        return float(fact.get("importance") or 0.0) if fact else 0.0

    merged = merge_groups([[keeper, *dups] for keeper, dups in groups])
    keepers = {keeper for keeper, _ in groups}

    out: list[tuple[int, list[int]]] = []
    for members in merged:
        survivors = [m for m in members if m not in dropped]
        if not survivors:
            continue
        if strict:
            choices = [m for m in survivors if m in keepers]
            keeper = max(choices, key=importance) if choices else max(survivors, key=importance)
        else:
            keeper = max(survivors, key=lambda fid: (importance(fid), fid in keepers))
        duplicates = [m for m in survivors if m != keeper]
        if duplicates:
            out.append((keeper, duplicates))
    return out


def apply_decisions(
    conn: sqlite3.Connection,
    facts: list[dict[str, Any]],
    decisions: dict[int, dict[str, Any]],
    *,
    duplicates: list[tuple[int, list[int]]] | None = None,
    tiers: MemoryTiers | None = None,
) -> dict[str, Any]:
    """Применить решения: удалить лишнее, переоценить остальное.

    Факт с важностью ниже порога забывания тоже удаляется: ниже этого порога
    память мусор не хранит, держать его в базе незачем.
    """
    tiers = tiers or MemoryTiers()
    duplicate_map: dict[int, int] = {}
    for keeper, dups in duplicates or []:
        for fact_id in dups:
            duplicate_map[int(fact_id)] = int(keeper)

    kept = 0
    dropped = 0
    rescaled = 0
    rewritten = 0
    reasons: dict[int, str] = {}
    for fact in facts:
        fact_id = int(fact["id"])
        keeper = duplicate_map.get(fact_id)
        if keeper is not None:
            conn.execute("DELETE FROM facts WHERE id = ?", (fact_id,))
            dropped += 1
            reasons[fact_id] = f"дубль (остался #{keeper})"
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
        text = final_text(str(fact.get("text") or ""), decision)
        changed = (
            abs(float(fact.get("importance") or 0.0) - importance) > 0.01
            or str(fact.get("subject") or "") != subject
        )
        if text != str(fact.get("text") or ""):
            conn.execute("UPDATE facts SET text = ? WHERE id = ?", (text, fact_id))
            rewritten += 1
            changed = True
        if changed:
            conn.execute(
                "UPDATE facts SET importance = ?, subject = ? WHERE id = ?",
                (importance, subject, fact_id),
            )
            rescaled += 1
        kept += 1
    return {
        "kept": kept,
        "dropped": dropped,
        "rescaled": rescaled,
        "rewritten": rewritten,
        "reasons": reasons,
    }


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


def nightly_pass(
    conn: sqlite3.Connection,
    facts: list[dict[str, Any]],
    *,
    tiers: Any = None,  # MemoryTiers
) -> dict[str, Any]:
    """Ночная уборка памяти: без модели и без его слов.

    Два дела, которые не требуют спросить человека:
    - дубли сливаются (одно и то же, сказанное разными словами);
    - факты, которые держатся только на её словах, уходят из памяти: их
      никто не подтверждал, а она их записала сама.

    Факт, подтверждённый его словами или наблюдением, остаётся: даже если
    он сейчас не звучит, он настоящий.

    Перекрытие обратимо: факт, который сегодня не подтвердился, проверяется
    снова в следующую ночь и возвращается в память, если подтверждение
    появилось. Раньше он проверялся один раз и навсегда оставался в тени.
    """
    from .evidence import collect

    report = {
        "duplicates": 0,
        "ungrounded": 0,
        "kept": 0,
        "restored": 0,
        "ungrounded_ids": [],
    }
    if not facts:
        # Живых фактов нет — но перекрытые ещё могут вернуться: подтверждение
        # могло появиться, пока их не было в памяти.
        restored = _restore_grounded(conn, tiers=tiers)
        if restored:
            report["restored"] = restored
        return report

    # 1. Дубли.
    groups = plan(facts)["groups"]
    if groups:
        # apply_decisions ждёт пары: (кто остаётся, кого убираем).
        by_id = {int(fact["id"]): fact for fact in facts}
        pairs = []
        for group in groups:
            keeper = pick_keeper(facts, group)
            # Факт, поправленный человеком, дублем не считается: иначе правка
            # тихо исчезала бы в ночной уборке, и человек её потом не найдёт.
            dups = [
                fid
                for fid in group
                if fid != keeper and not _is_protected(by_id.get(fid, {}))
            ]
            if dups:
                pairs.append((keeper, dups))
        apply_decisions(conn, facts, {}, duplicates=pairs, tiers=tiers)
        report["duplicates"] = sum(len(dups) for _, dups in pairs)

    # 2. Факты без свидетельств.
    evidence = collect(conn, facts)
    for fact in facts:
        item = evidence.get(int(fact["id"]))
        if item is not None and item.grounded:
            report["kept"] += 1
            continue
        if _is_protected(fact):
            # Закреплённое человеком и сказанное им самим — не трогаем.
            report["kept"] += 1
            continue
        conn.execute(
            "UPDATE facts SET pinned = 0, retracted = 1, retracted_by = 'nightly' "
            "WHERE id = ? AND retracted = 0",
            (int(fact["id"]),),
        )
        report["ungrounded"] += 1
        report["ungrounded_ids"].append(int(fact["id"]))

    # 3. Возврат: перекрытый факт проверяется снова — вдруг подтвердился.
    restored = _restore_grounded(conn, tiers=tiers)
    if restored:
        report["restored"] = restored
    return report


# Факты, которые нельзя перекрывать ночной уборкой.
PROTECTED_SOURCES = ("manual", "lesson")


def _is_protected(fact: dict[str, Any]) -> bool:
    """Закреплено человеком или сказано им самим — такое не перекрывают."""
    if int(fact.get("pinned") or 0):
        return True
    return str(fact.get("source") or "").strip().lower() in PROTECTED_SOURCES


def _restore_grounded(conn: sqlite3.Connection, *, tiers: Any = None) -> int:
    """Вернуть в память факты, перекрытые ночной уборкой и уже подтверждённые.

    Перекрытие человеком не трогаем: это его решение, и «возвращать» такой
    факт без его слов — значит спорить с ним за его память.
    """
    from .evidence import collect

    try:
        rows = conn.execute(
            "SELECT id, subject, text, source, confidence, importance, pinned "
            "FROM facts WHERE retracted = 1 AND retracted_by = 'nightly'"
        ).fetchall()
    except sqlite3.Error:  # таблицы может не быть вовсе
        return 0
    if not rows:
        return 0
    facts = [
        {
            "id": int(row["id"]),
            "subject": str(row["subject"] or ""),
            "text": str(row["text"] or ""),
            "source": str(row["source"] or ""),
            "confidence": float(row["confidence"] or 0.0),
            "importance": float(row["importance"] or 0.0),
            "pinned": int(row["pinned"] or 0),
        }
        for row in rows
    ]
    evidence = collect(conn, facts)
    restored = 0
    for fact in facts:
        item = evidence.get(int(fact["id"]))
        if item is None or not item.grounded:
            continue
        conn.execute(
            "UPDATE facts SET retracted = 0 WHERE id = ? AND retracted = 1",
            (int(fact["id"]),),
        )
        restored += 1
    return restored


__all__ = [
    "MemoryAuditor",
    "apply_decisions",
    "find_duplicates",
    "is_duplicate",
    "merge_groups",
    "nightly_pass",
    "pick_keeper",
    "plan",
    "reconcile_duplicates",
    "safe_rewrite",
    "similarity",
    "subject_of",
    "SUBJECTS",
]
