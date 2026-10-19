"""Диалог: сердце сервиса.

Порядок одного хода:
  реплика -> оценка события -> сдвиг эмоций -> что она помнит -> сборка промпта ->
  вызов модели (стрим) -> разбор возможного вызова инструмента -> исполнение ->
  финальный ответ -> запись её реплики вместе с состоянием.

Каждый шаг отдаёт событие в поток, поэтому веб-панель видит и паузу, и текст, и вызов
инструмента так же, как это делал бы живой собеседник.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import time
from datetime import datetime
from typing import Any

from .autonomy.activities import describe_activity, recent_notes
from .config import AppConfig
from .core.bus import DialogueStream
from .core.persona import Persona, load_persona
from .core.prompt_builder import (
    ContextBundle,
    build_messages,
    build_prompt_text,
    build_system_prompt,
    describe_absence,
)
from .core.session import SessionRegistry
from .db.db import transaction
from .emotions.appraisal import Appraiser
from .emotions.core import EmotionCore
from .emotions.expression import (
    anti_repeat,
    clean_chat_text,
    compute_delay,
    limit_length,
    style_for,
)
from .llm.client import LLMError
from .llm.router import Router
from .machine import sensors
from .memory.extract import FactExtractor
from .memory.retrieve import retrieve
from .memory.store import (
    add_fact,
    last_activity_ts,
    list_activities,
    recent_messages,
    record_activity,
    save_message,
)
from .tools.gateway import ToolGateway

log = logging.getLogger(__name__)

TOOL_CALL_PATTERN = re.compile(r"\{.*\}", re.DOTALL)
TOOL_SCHEMA_HINT = (
    "Если тебе нужно действие, верни ТОЛЬКО JSON: "
    '{"tool": "имя", "args": {...}}. Иначе просто ответь текстом.'
)


class Dialogue:
    """Один объект на весь сервис: держит личность, состояние и доступ к моделям."""

    def __init__(self, config: AppConfig, conn: sqlite3.Connection, router: Router) -> None:
        self.config = config
        self.conn = conn
        self.router = router
        self.persona: Persona = load_persona(config)
        self.system_prompt = build_system_prompt(self.persona)
        self.emotions = EmotionCore(config.emotions)
        self.appraiser = Appraiser(router)
        self.extractor = FactExtractor(router)
        self.sessions = SessionRegistry(conn)
        self.registry = None  # заполняется в setup_tools
        self.gateway: ToolGateway | None = None

    # --- контекст ------------------------------------------------------------

    def _machine_line(self) -> str:
        obs_policy = self.config.tool_policy.get("machine_observation") or {}
        data = sensors.snapshot(obs_policy)
        return data.get("summary", "")

    def _activity_line(self) -> str:
        rows = list_activities(self.conn, limit=3)
        if not rows:
            return ""
        bits = [describe_activity(row.get("target") or "", row.get("result") or "") for row in rows]
        return "; ".join(bits)[:300]

    def _absence_seconds(self, channel: str, chat_id: str) -> float:
        last = last_activity_ts(self.conn, channel, chat_id)
        if not last:
            return 0.0
        try:
            then = datetime.fromisoformat(str(last))
        except ValueError:
            return 0.0
        return max(0.0, (datetime.now() - then).total_seconds())

    def build_context(self, channel: str, chat_id: str, state, user_text: str) -> ContextBundle:
        memories = retrieve(
            self.conn,
            user_text,
            limit=self.config.memory.retrieval_items,
            channel=channel,
            chat_id=chat_id,
        )
        history = [
            {"role": row["role"], "text": row["text"], "ts": row["ts"]}
            for row in recent_messages(
                self.conn, channel, chat_id, limit=self.config.persona.history_window
            )
        ]
        absence_seconds = self._absence_seconds(channel, chat_id)
        return ContextBundle(
            channel=channel,
            now=datetime.now(),
            emotion=state,
            style=style_for(state, channel),
            memories=memories,
            history=history,
            machine=self._machine_line(),
            activity=self._activity_line(),
            absence=describe_absence(absence_seconds),
            diary=recent_notes(),
            episodes=self._episode_lines(),
            tools=self.tool_catalog(),
        )

    def _remember_reply(self, channel: str, chat_id: str, text: str, state) -> None:
        """Сохранить её реплику вместе с состоянием в момент произнесения.

        Отдельный метод, потому что реплика появляется в двух местах: обычный
        ответ и честный отказ, когда модель молчит. Обе должны остаться в
        истории, иначе диалог теряет собственную непрерывность.
        """
        with transaction(self.conn):
            save_message(
                self.conn,
                channel=channel,
                chat_id=chat_id,
                role="her",
                text=text,
                pad=state.pad(),
                emotion=state.label,
                intensity=state.intensity,
            )

    def _use_appraisal_model(self) -> bool:
        """Стоит ли тратить отдельный вызов модели на оценку эмоции.

        Пока модель отвечает быстро — да: оценка от неё тоньше. Когда апстрим
        уходит в медную полосу, лишний вызов удваивает ожидание, и мы считаем
        эмоцию эвристикой. Режим настраивается: auto | always | never.
        """
        mode = self.config.emotions.appraisal_model
        if mode == "never":
            return False
        if mode == "always":
            return True
        slow = self.router.in_slow_lane(self.config.emotions.appraisal_slow_ms)
        if slow:
            log.info("Модель вязнет — считаю эмоцию эвристикой, чтобы не тянуть ответ")
        return not slow

    def _episode_lines(self, limit: int = 3) -> list[str]:
        """Сводки её дней: короткая память о том, как прошла неделя."""
        from .memory.dream import Dreamer

        out: list[str] = []
        for episode in reversed(Dreamer(self.config, self.conn, None).episodes(limit=limit)):
            summary = (episode.get("summary") or "").strip()
            if summary:
                out.append(f"{episode.get('day', '')}: {summary[:160]}")
        return out

    async def maybe_extract_facts(self, channel: str, chat_id: str) -> list[dict[str, Any]]:
        """Раз в N ходов вычитываем последние реплики и достаём факты о человеке."""
        from .db.db import get_kv, set_kv

        counter_key = f"facts:counter:{channel}:{chat_id}"
        raw = get_kv(self.conn, counter_key, "0")
        try:
            counter = int(raw or 0)
        except ValueError:
            counter = 0
        counter += 1
        set_kv(self.conn, counter_key, str(counter))

        every = max(1, int(self.config.memory.fact_extract_every))
        if counter % every:
            return []
        rows = recent_messages(self.conn, channel, chat_id, limit=12)
        payload = [{"role": row["role"], "text": row["text"]} for row in rows]
        saved = await self.extractor.extract(self.conn, payload)
        if saved:
            log.info("Извлечено фактов: %s", len(saved))
        return saved

    # --- разбор вызова инструмента ------------------------------------------

    @staticmethod
    def parse_tool_call(text: str) -> tuple[str, dict[str, Any]] | None:
        match = TOOL_CALL_PATTERN.search(text or "")
        if not match:
            return None
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
        if not isinstance(data, dict):
            return None
        name = data.get("tool")
        if not isinstance(name, str) or not name:
            return None
        args = data.get("args") or {}
        if not isinstance(args, dict):
            args = {}
        return name, args

    def tool_catalog(self) -> str:
        """Каталог действий в промпте: без него она имитирует действия словами."""
        if not self.registry:
            return ""
        return (
            "Если тебе нужно действие (запомнить, найти в памяти, узнать время, "
            "сыграть, посмотреть, что происходит на компьютере) — ответь ОДНИМ JSON "
            'вида {"tool": "имя", "args": {...}} и ничего больше. '
            f"Доступно:\n{self.registry.catalog()}\n"
            "Никогда не выдумывай, что сделала действие: если нужно действие — вызови его."
        )

    # --- основной ход --------------------------------------------------------

    @staticmethod
    def _unavailable_text(exc: Exception) -> str:
        """Что она скажет, когда модель молчит: правда вместо выдумки."""
        reason = str(exc).lower()
        if "quota" in reason or "rate limit" in reason or "429" in reason:
            return "у меня сейчас не отвечает ни одна модель — лимит бесплатных запросов исчерпан"
        if "timeout" in reason or "timed out" in reason:
            return "модель не успела ответить, я зависла на этом"
        if "key" in reason or "auth" in reason or "401" in reason or "403" in reason:
            return "у меня сломался ключ, я не могу говорить, пока его не починят"
        return "модель недоступна, я не смогла ответить"

    async def handle(self, channel: str, chat_id: str, user_text: str) -> DialogueStream:
        stream = DialogueStream()
        user_text = (user_text or "").strip()
        if not user_text:
            await stream.fail("пустое сообщение")
            return stream

        session = self.sessions.register_turn(
            channel, chat_id, datetime.now().isoformat(timespec="seconds")
        )
        conversation = session.conversation or f"{channel}:{chat_id}"

        with transaction(self.conn):
            save_message(self.conn, channel=channel, chat_id=chat_id, role="user", text=user_text)

        # 1. оценка события и сдвиг состояния
        state = self.emotions.load(self.conn)
        appraisal = await self.appraiser.evaluate(
            user_text,
            context=self._activity_line(),
            state_hint=state.describe(),
            use_model=self._use_appraisal_model(),
        )
        now = time.time()
        state = self.emotions.apply_event(
            state,
            appraisal.deltas,
            appraisal.label,
            appraisal.significance,
            appraisal.reason,
            now,
        )
        state = self.emotions.mirror(state, appraisal.user_arousal, appraisal.user_valence, now)
        state = self.emotions.maybe_ruminate(state, now)
        self.emotions.save(self.conn, state)
        self.emotions.log(self.conn, state, context=user_text[:40])
        await stream.emit(
            "state",
            emotion=state.as_dict(),
            appraisal=appraisal.to_dict(),
        )

        # 2. контекст и промпт
        context = self.build_context(channel, chat_id, state, user_text)
        await stream.emit("context", context=context.to_dict())

        delay = compute_delay(state, user_text, self.config.latency)
        await stream.emit("delay", ms=delay)
        if delay:
            await asyncio_sleep(delay / 1000)

        use_opencode = self._prefers_opencode()
        if use_opencode:
            prompt = build_prompt_text(self.system_prompt, context, user_text)
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt},
            ]
        else:
            messages = build_messages(
                self.system_prompt, context, user_text, self.config.persona.history_window
            )

        # 3. модель (до двух кругов: текст -> инструмент -> финальный текст)
        tool_notes: list[str] = []
        text = ""
        for _attempt in range(2):
            try:
                text = await self._stream_text(messages, conversation)
            except LLMError as exc:
                # Модель недоступна — это не повод ронять запрос: она честно говорит,
                # что не смогла ответить, вместо выдуманной реплики.
                log.warning("Диалог без ответа модели: %s", exc)
                reply = self._unavailable_text(exc)
                await stream.fail(reply)
                # И это тоже её реплика: значит, дальше она помнит, что уже
                # сказала «молчу», и не начинает каждый раз заново объяснять.
                self._remember_reply(channel, chat_id, reply, state)
                return stream
            call = self.parse_tool_call(text)
            if not call or self.gateway is None:
                break
            name, args = call
            await stream.emit("tool_call", tool=name, args=args)
            result = await self.gateway.execute(name, args, channel=channel)
            await stream.emit("tool_result", tool=name, result=result.to_dict())
            tool_notes.append(f"{name}: {json.dumps(result.to_dict(), ensure_ascii=False)[:400]}")
            if result.needs_approval:
                text = ""
                break
            tool_hint = (
                "Результат действия:\n"
                + "\n".join(tool_notes)
                + "\n\nТеперь ответь ему текстом, опираясь на результат."
                + TOOL_SCHEMA_HINT
            )
            messages = [*messages, {"role": "user", "content": tool_hint}]

        if not text:
            text = "…"

        # 4. выражение: убираем повторы, режем длину
        recent = [
            row["text"]
            for row in recent_messages(self.conn, channel, chat_id, limit=12)
            if row["role"] == "her"
        ]
        text = anti_repeat(limit_length(clean_chat_text(text), state), recent)

        # 5. сохраняем её реплику вместе с состоянием в момент произнесения
        self._remember_reply(channel, chat_id, text, state)
        await stream.finish(text=text, emotion=state.as_dict())

        # факты достаём после ответа: диалог не должен ждать модельную обработку
        facts = await self.maybe_extract_facts(channel, chat_id)
        if facts:
            await stream.emit("facts", facts=facts)
        return stream

    def _prefers_opencode(self) -> bool:
        """Транспорт OpenCode отдаёт одно сообщение, поэтому промпт склеивается в текст."""
        try:
            chain = self.router.chain("dialog", personal=True)
        except Exception:  # noqa: BLE001
            return False
        return bool(chain) and chain[0].transport == "opencode_cli"

    async def _stream_text(self, messages: list[dict[str, Any]], conversation: str) -> str:
        """Собирает ответ из потока. Стрим OpenCode приходит целиком и режется в клиенте."""
        params = {"conversation": conversation}
        chunks: list[str] = []
        async for piece in self.router.stream("dialog", messages, params):
            chunks.append(piece)
        return "".join(chunks).strip()


async def asyncio_sleep(seconds: float) -> None:
    import asyncio

    await asyncio.sleep(seconds)


__all__ = ["Dialogue", "add_fact", "record_activity"]
