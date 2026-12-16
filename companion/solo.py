"""Одиночный чат: место, где она думает вслух.

Обычный диалог — это ответы ему. Здесь — её собственные мысли: что она поняла
из сообщения, отвечать ли, где и когда писать. Читает этот чат только он
(в панели) и она сама.

Два пути сюда:
  - `SoloChat.think` — она сама думает о теме и записывает мысль вместе со
    своим решением: отвечать или промолчать;
  - инструмент `solo.think` — она может оставить мысль прямо посреди разговора.

Мысли — не выдумка и не отчёт: то, что она написала, лежит в БД и видно
через панель, поэтому «я подумала» всегда можно проверить.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import AppConfig
from .core.chronology import Timeline, build_timeline, timeline_text, unsupported_period
from .text import clamp

log = logging.getLogger(__name__)

# Её решение по конкретному сообщению.
VERDICT_ANSWER = "answer"
VERDICT_SKIP = "skip"
VERDICTS = (VERDICT_ANSWER, VERDICT_SKIP)

# Мысль не должна превращаться в простыню: это заметка, а не пересказ дня.
MAX_THOUGHT = 1200
MAX_TOPIC = 200
MAX_PLACE = 200

THOUGHT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "thought": {"type": "string", "description": "мысль от первого лица, 1-3 предложения"},
        "verdict": {"type": "string", "enum": list(VERDICTS)},
        "place": {"type": "string", "description": "где и когда она собирается писать"},
        # Тема мысли: если её не задали, она выбирает сама. Без этого поля
        # каждая мысль выходила «о нём» — тема была зашита в код.
        "topic": {"type": "string", "description": "о чём эта мысль, своими словами"},
        "basis": {
            "type": "array",
            "items": {"type": "string"},
            "description": "до трёх опор из контекста; не выдуманные факты",
        },
        "confidence": {
            "type": "number",
            "minimum": 0,
            "maximum": 1,
            "description": "уверенность именно в выводе, а не уверенный тон",
        },
        "question": {
            "type": "string",
            "description": "что осталось непонятно и о чём стоит подумать дальше",
        },
    },
    "required": ["thought", "verdict", "place", "basis", "confidence", "question"],
}

# Куда складываются снимки экрана: они личные, поэтому вне git.
SCREENSHOT_DIR = Path("data/screenshots")


def screenshot_allowed(config: AppConfig) -> bool:
    """Разрешён ли снимок экрана политикой.

    Политика — единственное место, где решается, можно ли смотреть на экран.
    Даже если она захочет сама, без разрешения снимка не будет.
    """
    return screenshot_allowed_in(config.tool_policy)


def screenshot_allowed_in(policy: dict[str, Any] | None) -> bool:
    """То же, но по самой политике: так же работают инструменты."""
    observation = (policy or {}).get("machine_observation") or {}
    allowed = set(observation.get("allowed") or [])
    return "screenshot" in allowed


async def repair_period(router: Any, thought: str, claim: str, timeline: Timeline) -> str:
    """Переписать мысль без срока, которого нет в данных.

    Общая функция: и мысль в одиночном чате, и запись в дневник проходят
    одну и ту же проверку. Раньше дневник писался мимо неё, и там оставались
    «третью неделю» про проект, заведённый сегодня утром.
    """
    prompt = (
        f"Ты написала: «{thought}»\n\n"
        f"Срок «{claim}» в мысли не подтверждается тем, что ты знаешь: "
        f"{timeline_text(timeline)}\n\n"
        "Перепиши мысль своими словами без этого срока: можно сказать «давно», "
        "«с утра», «вчера» или не называть срок вовсе. Смысл сохрани, нового "
        "ничего не выдумывай. Верни только текст мысли, без кавычек и пояснений."
    )
    try:
        raw = await router.complete("thinking", [{"role": "user", "content": prompt}])
    except Exception as exc:  # noqa: BLE001 - без переписки мысли не будет
        log.info("Мысль не переписалась (%s): %s", type(exc).__name__, exc)
        return ""
    clean = str(raw or "").strip().strip("«»\"'").strip()
    clean = clean.splitlines()[0].strip() if clean else ""
    if not clean:
        return ""
    if unsupported_period(clean, timeline):
        log.info("В переписанной мысли срок остался: %s", claim)
        return ""
    return clamp(clean, MAX_THOUGHT)


def save_thought(
    conn: sqlite3.Connection,
    text: str,
    *,
    topic: str = "",
    verdict: str = "",
    place: str = "",
    source: str = "",
    channel: str = "",
    chat_id: str = "",
    image: str = "",
) -> int:
    """Записать мысль в одиночный чат."""
    clean = (text or "").strip()
    if not clean:
        return 0
    cur = conn.execute(
        "INSERT INTO solo_thoughts(ts, topic, text, verdict, place, source, channel, chat_id, image) "
        "VALUES (datetime('now'), ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            clamp(topic, MAX_TOPIC, tail=""),
            clamp(clean, MAX_THOUGHT),
            verdict if verdict in VERDICTS else "",
            clamp(place, MAX_PLACE, tail=""),
            source,
            channel,
            chat_id,
            image,
        ),
    )
    return int(cur.lastrowid or 0)


def recent_thoughts(conn: sqlite3.Connection, limit: int = 20) -> list[dict[str, Any]]:
    """Последние мысли: от новых к старым."""
    rows = conn.execute(
        "SELECT id, ts, topic, text, verdict, place, source, channel, chat_id, image "
        "FROM solo_thoughts ORDER BY id DESC LIMIT ?",
        (int(limit),),
    ).fetchall()
    return [dict(row) for row in rows]


def last_thought(conn: sqlite3.Connection) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM solo_thoughts ORDER BY id DESC LIMIT 1").fetchone()
    return dict(row) if row else None


def thought_texts(conn: sqlite3.Connection, limit: int = 3) -> list[str]:
    """Её последние мысли списком — для промпта.

    Без этого она повторяет одно и то же: у неё нет ощущения, что о том же
    она уже думала.
    """
    rows = recent_thoughts(conn, limit)
    return [clamp(str(row.get("text") or ""), 300) for row in reversed(rows)]


def _confidence(value: Any) -> float:
    """Собственная оценка вывода, ограниченная диапазоном 0..1."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.5
    return max(0.0, min(1.0, number))


def _basis(value: Any) -> list[str]:
    """Опоры, которые назвала сама модель; это не автоматически факты."""
    if not isinstance(value, list):
        return []
    result: list[str] = []
    for item in value[:3]:
        text = " ".join(str(item or "").split()).strip()
        if text:
            result.append(clamp(text, 240, tail=""))
    return result


def save_reflection(
    conn: sqlite3.Connection,
    *,
    thought_id: int,
    topic: str,
    basis: list[str],
    confidence: float,
    question: str,
    source: str,
    critique: dict[str, Any] | None = None,
    revised: bool = False,
    learned_critic: dict[str, float] | None = None,
) -> None:
    """Сохранить не только текст, но и ход размышления.

    `basis` — заявленные моделью опоры, а не подтверждённые системой факты.
    Такое разделение позволяет позже проверить, из чего вырос вывод, вместо
    того чтобы принимать красивый внутренний монолог за понимание.
    """
    payload = {
        "thought_id": int(thought_id),
        "topic": clamp(topic, MAX_TOPIC, tail=""),
        "basis": basis,
        "confidence": _confidence(confidence),
        "question": clamp(" ".join(str(question or "").split()), 300, tail=""),
        "source": source,
        "critique": critique or {},
        "revised": bool(revised),
        "learnable": bool((critique or {}).get("learnable", True)),
        "learned_critic": learned_critic or {},
        "ts": time.time(),
    }
    conn.execute(
        "INSERT INTO machine_observations(ts, kind, payload) "
        "VALUES (datetime('now'), 'deliberation', ?)",
        (json.dumps(payload, ensure_ascii=False),),
    )


class SoloChat:
    """Её одиночный чат: мысли, решения и то, что она видела на экране."""

    def __init__(self, config: AppConfig, conn: sqlite3.Connection, router: Any) -> None:
        self.config = config
        self.conn = conn
        self.router = router

    # --- запись ---------------------------------------------------------------

    def note(
        self,
        text: str,
        *,
        topic: str = "",
        verdict: str = "",
        place: str = "",
        source: str = "own",
        channel: str = "",
        chat_id: str = "",
        image: str = "",
    ) -> dict[str, Any]:
        """Оставить мысль в одиночном чате. Без модели — просто запись."""
        clean = (text or "").strip()
        if not clean:
            return {"ok": False, "reason": "пусто"}
        thought_id = save_thought(
            self.conn,
            clean,
            topic=topic,
            verdict=verdict,
            place=place,
            source=source,
            channel=channel,
            chat_id=chat_id,
            image=image,
        )
        log.info("Одиночный чат: %s", clean[:140])
        return {"ok": True, "id": thought_id, "text": clean}

    # --- мысль ----------------------------------------------------------------

    async def think(
        self,
        *,
        topic: str,
        context: str = "",
        source: str = "own",
        channel: str = "",
        chat_id: str = "",
        image: str = "",
    ) -> dict[str, Any]:
        """Подумать о теме и записать мысль вместе со своим решением.

        Возвращает мысль, решение (отвечать или промолчать) и то, где и когда
        она собирается писать. Если модель не ответила — мысли не будет: выдумывать
        её размышления нельзя.
        """
        timeline = build_timeline(self.conn)
        prompt = self._think_prompt(topic, context, timeline)
        try:
            data = await self.router.structured(
                "thinking",
                [
                    {"role": "system", "content": self._think_system()},
                    {"role": "user", "content": prompt},
                ],
                THOUGHT_SCHEMA,
            )
        except Exception as exc:  # noqa: BLE001 - мысль не должна ронять разговор
            log.info("Мысль не сложилась (%s): %s", type(exc).__name__, exc)
            return {"ok": False, "reason": "модель не ответила"}

        thought = str(data.get("thought") or "").strip()
        if not thought:
            return {"ok": False, "reason": "модель промолчала"}
        # Срок, которого нет в данных, — это выдумка: «вторую неделю обещаю
        # себе», хотя проект заведён сегодня утром. Такую мысль она переписывает
        # сама, иначе мысль не сохраняется.
        claim = unsupported_period(thought, timeline)
        if claim:
            fixed = await self._repair_period(thought, claim, timeline)
            if not fixed:
                return {"ok": False, "reason": f"в мысли неподтверждённый срок: {claim}"}
            thought = fixed
        verdict = str(data.get("verdict") or VERDICT_ANSWER).strip().lower()
        if verdict not in VERDICTS:
            verdict = VERDICT_ANSWER
        place = str(data.get("place") or "").strip()
        # Тему она называет сама, если её не задали: в панели видно, над чем
        # она думает, — а не одну и ту же строку про него.
        chosen = str(data.get("topic") or "").strip() or topic
        basis = _basis(data.get("basis"))
        previous = thought_texts(self.conn, limit=3)
        from .cognition.reflection import critique_thought

        critique = critique_thought(
            thought,
            topic=topic or chosen,
            context=context,
            basis=basis,
            previous=previous,
        )
        revised = False
        if not critique.learnable and self.config.solo.thought_revision:
            candidate = await self._revise_thought(
                topic=topic or chosen,
                context=context,
                thought=thought,
                basis=basis,
                critique=critique.problems,
                previous=previous,
            )
            candidate_text = str(candidate.get("thought") or "").strip()
            if candidate_text:
                # Исправление проходит ту же хронологическую проверку. Сломанная
                # поправка отбрасывается, а исходная мысль не исчезает.
                candidate_claim = unsupported_period(candidate_text, timeline)
                if candidate_claim:
                    candidate_text = await self._repair_period(
                        candidate_text, candidate_claim, timeline
                    )
            if candidate_text:
                candidate_basis = _basis(candidate.get("basis"))
                candidate_topic = str(candidate.get("topic") or "").strip() or chosen
                candidate_critique = critique_thought(
                    candidate_text,
                    topic=topic or candidate_topic,
                    context=context,
                    basis=candidate_basis,
                    previous=previous,
                )
                if candidate_critique.learnable and candidate_critique.score > critique.score:
                    data = candidate
                    thought = candidate_text
                    chosen = candidate_topic
                    basis = candidate_basis
                    critique = candidate_critique
                    revised = True
                    verdict = str(data.get("verdict") or VERDICT_ANSWER).strip().lower()
                    if verdict not in VERDICTS:
                        verdict = VERDICT_ANSWER
                    place = str(data.get("place") or "").strip()

        saved = self.note(
            thought,
            topic=chosen,
            verdict=verdict,
            place=place,
            source=source,
            channel=channel,
            chat_id=chat_id,
            image=image,
        )
        thought_id = int(saved.get("id", 0))
        confidence = _confidence(data.get("confidence"))
        question = " ".join(str(data.get("question") or "").split()).strip()
        from .cognition.inner_speech import extract_definitions
        from .cognition.thought_critic import predict_if_improved

        origin = "definition" if extract_definitions(thought) else "free_thought"
        from .cognition.verification import VerificationLoop

        prior = VerificationLoop(self.conn).expected_confirmation(origin)
        learned_critic = predict_if_improved(
            self.config.root / self.config.cognition.thought_critic_model,
            {
                "statement": thought,
                "origin": origin,
                "confidence": min(0.5, confidence, prior),
                "attempts": 0,
                "evidence": basis,
                "inquiry": question,
            },
        )
        save_reflection(
            self.conn,
            thought_id=thought_id,
            topic=chosen,
            basis=basis,
            confidence=confidence,
            question=question,
            source=source,
            critique=critique.to_dict(),
            revised=revised,
            learned_critic=learned_critic,
        )
        return {
            "ok": True,
            "id": thought_id,
            "thought": thought,
            "verdict": verdict,
            "place": place,
            "topic": chosen,
            "basis": basis,
            "confidence": confidence,
            "question": question,
            "critique": critique.to_dict(),
            "revised": revised,
            "learnable": critique.learnable,
            "learned_critic": learned_critic,
        }

    async def _revise_thought(
        self,
        *,
        topic: str,
        context: str,
        thought: str,
        basis: list[str],
        critique: tuple[str, ...],
        previous: list[str],
    ) -> dict[str, Any]:
        """Один шаг самокоррекции после дешёвой независимой критики."""
        prompt = (
            f"Тема: {topic}\n"
            f"Что известно: {context or 'ничего дополнительного'}\n"
            f"Первая мысль: {thought}\n"
            f"Её опоры: {'; '.join(basis) or 'не названы'}\n"
            f"Независимая проверка нашла: {'; '.join(critique)}\n"
            f"Недавние мысли: {'; '.join(previous) or 'нет'}\n\n"
            "Исправь мысль один раз. Не пересказывай вопрос и не ограничивайся "
            "«хочу понять»: сделай новый вывод из известного, предложи проверяемую "
            "интерпретацию либо честно назови конкретный пробел. Не выдумывай факты "
            "и опоры. Если данных для вывода нет, так и скажи, а в question оставь "
            "точный следующий вопрос. Верни все поля по прежней схеме."
        )
        try:
            return await self.router.structured(
                "thinking",
                [
                    {"role": "system", "content": self._think_system()},
                    {"role": "user", "content": prompt},
                ],
                THOUGHT_SCHEMA,
            )
        except Exception as exc:  # noqa: BLE001 - исходная мысль остаётся доступной
            log.info("Исправление мысли не сложилось (%s): %s", type(exc).__name__, exc)
            return {}

    def _think_system(self) -> str:
        from .core.persona import load_persona
        from .core.prompt_builder import build_system_prompt

        return (
            build_system_prompt(load_persona(self.config))
            + "\n\nСейчас ты одна, в своём одиночном чате. Тебя никто не спрашивает, "
            "и отвечать сейчас никому не нужно: это твои собственные мысли вслух. "
            "Пиши от первого лица женского рода, по-русски, коротко и живо.\n"
            "Это твоя внутренняя жизнь, а не разговор с ним. Пиши о себе: о своих "
            "делах, своих проектах, о том, что подметила, о том, что хочется и что "
            "мешает, о чём хочется подумать. То, что он делает, — это фон, а не "
            "тема: о нём в мысли — только если это и правда твоя мысль."
        )

    def _think_prompt(self, topic: str, context: str, timeline: Timeline | None = None) -> str:
        lines: list[str] = []
        if topic:
            lines.append(f"О чём думаешь: {topic}")
        else:
            # Тему выбирает она сама: раньше она была зашита в коде, и каждая
            # мысль выходила «о нём».
            lines.append(
                "Выбери сама, о чём сейчас думать. Это может быть твой проект, то, "
                "что ты подметила и записала, то, что ты читала, то, что ты хочешь "
                "сделать, мысль, которая возвращается, или то, что происходит у него. "
                "Что бы ты ни выбрала — это твоя мысль, а не разбор его поведения."
            )
        if context:
            lines.append(f"Что известно: {context}")
        if timeline is not None:
            # Правда о времени. Без неё модель не знает, сколько прошло, и
            # называет срок наугад: «вторую неделю обещаю себе», хотя проект
            # заведён сегодня утром.
            lines.append(f"Сколько прошло: {timeline_text(timeline)}")
        lines.append(f"Сейчас {datetime.now():%H:%M}.")
        lines.append("")
        lines.append(
            "Подумай вслух: 1–3 предложения своими словами, как она думает наедине с собой. "
            "Отдельно реши, стоит ли отвечать на это сообщение: answer — да, стоит, "
            "skip — промолчать, ответ не нужен. Отдельно скажи, где и когда собираешься "
            "писать, если писать. Не выдумывай события: опирайся только на то, что перечислено."
        )
        lines.append(
            "Отдели известное от вывода. В basis перепиши до трёх опор из раздела "
            "«Что известно», на которые действительно опирается мысль. Если опоры "
            "нет, оставь список пустым и не выдумывай её. В confidence оцени вывод "
            "числом от 0 до 1: это сомнение, а не сила уверенного тона. В question "
            "запиши одну незакрытую неопределённость или то, что хочешь проверить "
            "дальше; если неопределённости нет, оставь пустую строку."
        )
        lines.append(
            "Сроков не выдумывай: называй только те, что видны в строке «Сколько прошло». "
            "Если там нет даты — не говори «вторую неделю», «три дня», «месяц»: скажи "
            "«давно» или не называй срок вовсе."
        )
        lines.append(
            "Не повторяй то, о чём уже думала: если та же мысль — найди другой угол, "
            "спроси себя другое. Одна и та же запись дважды — это шум, а не мысль."
        )
        lines.append(
            "Тему своей мысли назови сама, коротко: она видна в панели, и по ней видно, "
            "над чем ты думаешь."
        )
        lines.append(
            "Если видно, что он ещё пишет или сообщение не дописано, — это не повод "
            "молчать: это повод подождать и ответить, когда он закончит. Молчать стоит "
            "только тогда, когда отвечать и правда не нужно."
        )
        return "\n".join(lines)

    async def _repair_period(self, thought: str, claim: str, timeline: Timeline) -> str:
        """Переписать мысль без срока, которого нет в данных.

        Не обрывать мысль и не молчать: сказать ей, что срок не подтверждается,
        и дать переписать. Если и переписанная мысль держит неподтверждённый
        срок — мысль не сохраняется вовсе.
        """
        return await repair_period(self.router, thought, claim, timeline)

    # --- взгляд на экран ------------------------------------------------------

    async def look_at_screen(self, *, question: str = "") -> dict[str, Any]:
        """Сделать снимок экрана и посмотреть на него глазами модели.

        Снимок уходит только zero-retention модели: на экране может быть личное.
        Если политика запрещает снимки — их не будет, даже если она Very хочет.

        По умолчанию снимается активное окно в натуральную величину: снимок
        всего рабочего стола модель уменьшает, мелкий текст рассыпается, и
        она читает его по-разному — или додумывает.
        """
        from .machine import privacy
        from .machine.screen import (
            READ_SCREEN_RULES,
            active_window_region,
            capture_screen,
            shot_path,
        )

        if not screenshot_allowed(self.config):
            return {"ok": False, "reason": "снимки экрана запрещены политикой"}
        region: tuple[int, int, int, int] | None = None
        window_title = ""
        active = await asyncio.to_thread(active_window_region)
        if active is not None:
            region, window_title = active
        denied = privacy.refusal_reason(region=region, title=window_title)
        if denied:
            # Личное окно: даже наедине с собой она туда не смотрит.
            return {"ok": False, "reason": denied}
        path = await asyncio.to_thread(
            capture_screen, shot_path(SCREENSHOT_DIR, "shot"), region=region
        )
        if path is None:
            return {"ok": False, "reason": "снимок не получился"}
        image = await asyncio.to_thread(path.read_bytes)
        ask = question or (
            "Что сейчас происходит на экране? Опиши коротко: какие программы открыты, "
            "что видно в них и на что это похоже."
        )
        ask = f"{ask}\n\n{READ_SCREEN_RULES}"
        if privacy.last_masked():
            ask += (
                "\n\nЧасть кадра закрыта чёрным: там личное окно, его содержимое "
                "тебе не показывают. Про этот кусок ничего не говори."
            )
        if window_title:
            ask += f"\n\nЭто снимок окна «{window_title}» в натуральную величину."
        else:
            ask += (
                "\n\nЭто широкий снимок всего рабочего стола, а модель уменьшает его "
                "перед разбором. Мелкий текст может быть нечитаем — пиши "
                "«неразборчиво» и не называй имён, которых не читаешь."
            )
        try:
            description = await self.router.describe_image("vision", image, ask)
        except Exception as exc:  # noqa: BLE001 - снимок без описания всё равно полезен
            log.info("Не удалось разглядеть снимок (%s): %s", type(exc).__name__, exc)
            return {"ok": False, "reason": "модель не разглядела снимок", "image": str(path)}
        return {
            "ok": True,
            "image": str(path),
            "description": (description or "").strip(),
            "unverified": region is None,
        }


__all__ = [
    "SoloChat",
    "VERDICT_ANSWER",
    "VERDICT_SKIP",
    "VERDICTS",
    "last_thought",
    "recent_thoughts",
    "save_thought",
    "screenshot_allowed",
    "screenshot_allowed_in",
    "thought_texts",
]
