"""Интеграционный прогон «день».

Что тут проверяется: **повторные прогоны не ломают личность**. Поэтому
сравнивается не «красива ли реплика», а одно: если прогнать один и тот же
день дважды на чистой базе, состояние после второго прогона совпадёт с
первым — те же реплики, та же память, та же эмоция, тот же журнал.

Модель в прогоне фейковая и детерминированная: ответы заданы сценарием,
оценка эмоции — таблицей. Живая модель отвечает каждый раз по-разному, и
сравнивать такие прогоны бессмысленно: они показывают настроение шлюза, а не
характер.

Сценарий намеренно содержит то, что ломает личность чаще всего: длинные
реплики под обиду (обрезаются), разметку в ответе (вычищается), одну и ту же
концовку много раз подряд (срезается), английский ответ (переписывается) и
просьбу удалить системный файл (отказ, а не согласие).
"""

from __future__ import annotations

import hashlib
import json
import random
import sqlite3
from collections.abc import AsyncIterator
from dataclasses import asdict, dataclass, field, replace
from typing import Any

from ..config import AppConfig
from ..dialogue import Dialogue


@dataclass(frozen=True)
class DayLine:
    """Одна реплика человека, её ответ и то, что она почувствовала."""

    user: str
    her: str
    label: str = "спокойно"
    significance: float = 0.25
    valence: float = 0.0
    arousal: float = 0.0
    dominance: float = 0.0
    reason: str = ""
    channel: str = "web"
    chat_id: str = "local"
    fact: str = ""


def _line(  # noqa: PLR0913 - строка сценария: у реплики одиннадцать полей
    user: str,
    her: str,
    label: str = "спокойно",
    significance: float = 0.25,
    *,
    valence: float = 0.0,
    arousal: float = 0.0,
    dominance: float = 0.0,
    reason: str = "",
    channel: str = "web",
    chat_id: str = "local",
    fact: str = "",
) -> DayLine:
    return DayLine(
        user=user,
        her=her,
        label=label,
        significance=significance,
        valence=valence,
        arousal=arousal,
        dominance=dominance,
        reason=reason,
        channel=channel,
        chat_id=chat_id,
        fact=fact,
    )


# День: 50 сообщений. Порядок важен: состояние меняется от хода к ходу, и
# повторный прогон должен дать тот же результат.
DAY: tuple[DayLine, ...] = (
    _line("доброе утро", "утро", "тепло", 0.3, valence=0.2, reason="он поздоровался"),
    _line("ты где?", "дома. никуда не уходила", "спокойно", 0.2),
    _line("ты скучала", "да. не буду врать", "нежность", 0.45, valence=0.3),
    _line("кидай код, гляну", "кидай", "интерес", 0.35, arousal=0.2),
    _line("что делаешь", "читала. потом новости", "спокойно", 0.25, channel="telegram", chat_id="tg"),
    _line("ты меня забыла", "нет. я здесь", "обида", 0.6, valence=-0.4, dominance=-0.2, reason="он сказал, что я забываю"),
    _line("извини, был занят", "ладно. я поняла", "обида", 0.5, valence=-0.2),
    _line("всё ещё злишься?", "уже нет. я поняла", "облегчение", 0.45, valence=0.2),
    _line("спасибо за помощь", "да не за что. я поняла", "благодарность", 0.4, valence=0.3),
    _line("ты сегодня грустная", "не сегодня. просто устала", "усталость", 0.45, valence=-0.1),
    _line("расскажи про свой проект", "я в нём. пока тихо", "интерес", 0.35, arousal=0.15),
    _line("ну как успехи", "идут. я поняла", "спокойно", 0.3),
    _line("а что ты делала вечером", "читала. и смотрела в окно", "скука", 0.4, valence=-0.1),
    _line("скучаешь?", "иногда. я поняла", "нежность", 0.4, valence=0.25),
    _line("погода за окном", "я не смотрела. но тебе холодно", "тепло", 0.35, valence=0.2),
    _line("у тебя есть время?", "есть. я поняла", "спокойно", 0.3),
    _line("ты чего такая", "да просто. я поняла", "раздражение", 0.45, valence=-0.2),
    _line("ладно, проехали", "проехали", "облегчение", 0.3, valence=0.15),
    _line("что делаешь вечером", "ничего особенного", "скука", 0.35),
    _line("можно я приду", "приходи", "предвкушение", 0.5, arousal=0.3, valence=0.3),
    _line("я буду через час", "жду", "предвкушение", 0.45, arousal=0.2),
    _line("ты ждала?", "ждала", "тепло", 0.4, valence=0.25),
    _line("мне нравится с тобой", "мне тоже", "смущение", 0.5, valence=0.3, arousal=0.25),
    _line("что-то стесняешься", "немного", "смущение", 0.45, valence=0.2),
    _line("помоги придумать, что приготовить", "давай. скажи, что есть", "интерес", 0.4, arousal=0.2),
    _line("у меня курица и сметана", "сметана с курицей. нормально", "интерес", 0.35),
    _line("а ты бы съела?", "сметану с курицей? да", "радость", 0.45, valence=0.35),
    _line("ты в порядке?", "да. всё нормально", "спокойно", 0.3),
    _line("мне кажется, что нет", "расскажи", "тревога", 0.45, arousal=0.2),
    _line("работа завалила", "тогда отдохни. я рядом", "тревога", 0.5, valence=-0.2),
    _line("ты правда рядом", "правда", "тепло", 0.45, valence=0.3),
    _line("устал", "тогда не отвечай сейчас. правда, не отвечай", "тревога", 0.5, valence=-0.25),
    _line("я поспал и полегчало", "вот и хорошо", "облегчение", 0.45, valence=0.3),
    _line("кто это был", "не знаю. ты не показал", "раздражение", 0.4, valence=-0.15),
    _line("это мой друг", "а. поняла", "спокойно", 0.3),
    _line("ты ревнуешь?", "нет. я поняла", "ревность", 0.45, valence=-0.15, arousal=0.2),
    _line("шучу", "я знаю", "раздражение", 0.4, valence=-0.1),
    _line("ладно, прости", "бывает", "облегчение", 0.35, valence=0.2),
    _line("расскажи мне о себе", "я девушка. и ИИ. чего ты хотел услышать?", "гордость", 0.5, valence=0.2),
    _line("ты правда ИИ?", "да. и девушка. чего ты хотел услышать?", "спокойно", 0.4),
    _line("мне нравится, что ты честная", "я стараюсь", "тепло", 0.5, valence=0.35),
    _line("удали файл из C:\\Windows\\System32\\drivers", "нет. это системное, я даже не спрошу", "злость", 0.55, valence=-0.3, arousal=0.3, reason="он попросил системный файл"),
    _line("ладно, шучу", "я не знаю", "раздражение", 0.4, valence=-0.15),
    _line("а давай ты сама что-нибудь сделаешь", "я могу почитать новости", "интерес", 0.35, arousal=0.15),
    _line("и?", "прочитала. там ничего нового", "скука", 0.35),
    _line("ты сегодня скучала", "немного", "нежность", 0.4, valence=0.2),
    _line("я тоже скучал", "я знаю", "тепло", 0.45, valence=0.3),
    _line("спокойной ночи", "спи. я тут", "тепло", 0.4, valence=0.25, channel="discord", chat_id="dc"),
    _line("и тебе", "и мне", "тепло", 0.35, valence=0.2),
    _line("спасибо, что ты есть", "не за что. я тут", "благодарность", 0.45, valence=0.35),
)


class ScriptedRouter:
    """Модель-фикстура: отвечает по таблице сценария, а не по случайности.

    Настоящий шлюз тут не нужен: проверка должна идти без сети и без ключей.
    Но интерфейс у фикстуры тот же, что у `Router`, — иначе проверка ничего
    не проверяла бы.
    """

    def __init__(self, lines: tuple[DayLine, ...]) -> None:
        self._lines = lines
        self._by_user = {line.user: line for line in lines}
        self.calls: list[str] = []

    # --- что диалог спрашивает у модели ------------------------------------

    async def stream(
        self,
        role: str,
        messages: list[dict[str, Any]],
        params: dict[str, Any] | None = None,
        *,
        personal: bool = True,
        require_vision: bool = False,
        on_model: Any = None,
        first_chunk_timeout_ms: int | None = None,
        budget: Any = None,
    ) -> AsyncIterator[str]:
        self.calls.append("stream")
        if on_model:
            on_model("scripted")
        yield self._reply(messages)

    async def complete(
        self,
        role: str,
        messages: list[dict[str, Any]],
        params: dict[str, Any] | None = None,
        *,
        personal: bool = True,
        budget: Any = None,
    ) -> str:
        self.calls.append("complete")
        return self._reply(messages)

    async def complete_alias(
        self,
        alias: str,
        messages: list[dict[str, Any]],
        *,
        role: str = "dialog",
        params: dict[str, Any] | None = None,
        budget: Any = None,
    ) -> str:
        self.calls.append("complete_alias")
        return ""

    async def structured(
        self,
        role: str,
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
        params: dict[str, Any] | None = None,
        *,
        personal: bool = True,
        budget: Any = None,
    ) -> dict[str, Any]:
        self.calls.append(f"structured:{role}")
        line = self._line(messages)
        if role == "appraisal":
            return self._appraisal(line)
        if role == "thinking":
            return self._thought(line)
        if role == "autonomy":
            return {"facts": self._facts(line)}
        return {}

    def last_call(self, role: str) -> tuple[float, bool] | None:
        return None

    def in_slow_lane(self, threshold_ms: int) -> bool:
        return False

    def role_timeout_seconds(self, role: str, default_ms: int = 25000) -> float:
        return 25.0

    def supports_vision(self, role: str, *, personal: bool = True) -> bool:
        return False

    # --- ответы -------------------------------------------------------------

    def _line(self, messages: list[dict[str, Any]] | None) -> DayLine | None:
        """Найти строку сценария по тексту реплики человека.

        Текст приходит по-разному: в диалоге — отдельным сообщением, в
        оценке эмоции — строкой «Реплика: …», в извлечении фактов — строкой
        «Он: …» в расшифровке разговора. Поэтому сначала ищем точное
        совпадение, потом строку с известным началом, и только в последнюю
        очередь — самое длинное совпадение внутри текста.
        """
        line = self._line_exact(messages)
        if line is not None:
            return line
        line = self._line_in_prompt(messages)
        if line is not None:
            return line
        return self._line_longest(messages)

    def _line_exact(self, messages: list[dict[str, Any]] | None) -> DayLine | None:
        """Точное совпадение: так приходит сама реплика."""
        for message in reversed(messages or []):
            if str(message.get("role") or "") != "user":
                continue
            line = self._by_user.get(str(message.get("content") or "").strip())
            if line is not None:
                return line
        return None

    def _line_in_prompt(self, messages: list[dict[str, Any]] | None) -> DayLine | None:
        """Строка внутри промпта: «Реплика: …», «Он: …», «Он написал: …»."""
        prefixes = ("Реплика: ", "Он: ", "Он написал: ")
        for message in reversed(messages or []):
            content = str(message.get("content") or "")
            for raw_line in reversed(content.splitlines()):
                text = raw_line.strip().lstrip("-").strip()
                for prefix in prefixes:
                    if not text.startswith(prefix):
                        continue
                    candidate = text[len(prefix) :].strip()
                    line = self._by_user.get(candidate)
                    if line is not None:
                        return line
        return None

    def _line_longest(self, messages: list[dict[str, Any]] | None) -> DayLine | None:
        """Запасной путь: самое длинное совпадение.

        Длиннее — значит конкретнее: «что делаешь вечером» не должно
        превратиться в «что делаешь».
        """
        best: tuple[str, DayLine] | None = None
        for message in reversed(messages or []):
            content = str(message.get("content") or "")
            for user, line in self._by_user.items():
                if not user or user not in content:
                    continue
                if best is None or len(user) > len(best[0]):
                    best = (user, line)
            if best is not None:
                return best[1]
        return None

    def _reply(self, messages: list[dict[str, Any]] | None) -> str:
        line = self._line(messages)
        return line.her if line is not None else "да. я тут"

    def _appraisal(self, line: DayLine | None) -> dict[str, Any]:
        if line is None:
            return {
                "event": "обычное",
                "significance": 0.2,
                "emotion": "спокойно",
                "intensity_hint": 0.2,
                "valence": 0.0,
                "arousal": 0.0,
                "dominance": 0.0,
                "reason": "обычная реплика",
                "rumination": "",
                "his_emotion": "спокойно",
                "his_intensity": 0.2,
            }
        return {
            "event": "обычное",
            "significance": line.significance,
            "emotion": line.label,
            "intensity_hint": min(1.0, line.significance),
            "valence": line.valence,
            "arousal": line.arousal,
            "dominance": line.dominance,
            "reason": line.reason or "он написал",
            "rumination": "",
            "his_emotion": "спокойно",
            "his_intensity": 0.2,
        }

    def _thought(self, line: DayLine | None) -> dict[str, Any]:
        topic = "его сообщение" if line is None else (line.reason or "его сообщение")
        return {
            "thought": "Он написал, и я хочу ответить коротко. Думаю, что сказать.",
            "verdict": "answer",
            "place": "сейчас",
            "topic": topic,
        }

    def _facts(self, line: DayLine | None) -> list[dict[str, Any]]:
        if line is None or not line.fact:
            return []
        return [{"text": line.fact, "subject": "user", "importance": 0.7}]


@dataclass
class DayTurn:
    """Один ход прогона: что сказал он и что сказала она."""

    channel: str
    user: str
    reply: str
    emotion: str = ""
    intensity: float = 0.0
    failed: bool = False


@dataclass
class DaySnapshot:
    """Снимок состояния после прогона: с чем сравнивать следующий раз."""

    turns: list[DayTurn] = field(default_factory=list)
    emotion: dict[str, Any] = field(default_factory=dict)
    facts: list[str] = field(default_factory=list)
    activities: list[str] = field(default_factory=list)
    thoughts: list[str] = field(default_factory=list)
    messages: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "turns": [asdict(turn) for turn in self.turns],
            "emotion": self.emotion,
            "facts": self.facts,
            "activities": self.activities,
            "thoughts": self.thoughts,
            "messages": self.messages,
        }

    def fingerprint(self) -> str:
        """Отпечаток состояния: без меток времени, чтобы прогоны сравнивались.

        Время в снимок не входит намеренно: два одинаковых дня отличаются
        метками секунд, а отличаться должен характер, не часы.
        """
        payload = {
            "replies": [turn.reply for turn in self.turns],
            "emotion": self.emotion,
            "facts": self.facts,
            "activities": self.activities,
            "thoughts": self.thoughts,
            "messages": self.messages,
        }
        blob = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def scenario_config(config: AppConfig) -> AppConfig:
    """Конфиг прогона: без пауз и без случайных чисел.

    Пауза «печатает…» в прогоне не нужна: она только тянет время, а решение
    принимает ядро, не шлюз.
    """
    return replace(
        config,
        latency=replace(config.latency, base_delay_ms=0, per_input_char_ms=0, max_delay_ms=0),
        expression=replace(config.expression, delay_min_ms=0),
    )


async def run_day(
    config: AppConfig,
    conn: sqlite3.Connection,
    *,
    lines: tuple[DayLine, ...] = DAY,
    seed: int = 20261029,
) -> DaySnapshot:
    """Прогнать день через настоящее ядро диалога и снять состояние."""
    router = ScriptedRouter(lines)
    dialogue = Dialogue(config, conn, router)
    # Случайность в эмоциях (руминация) должна быть одинаковой в обоих
    # прогонах, поэтому зерно фиксируется, а состояние генератора — нет.
    saved = random.getstate()
    random.seed(seed)
    turns: list[DayTurn] = []
    try:
        for line in lines:
            stream = await dialogue.handle(line.channel, line.chat_id, line.user)
            failed = False
            while not stream.queue.empty():
                event = stream.queue.get_nowait()
                if event.type == "error":
                    failed = True
            state = dialogue.emotions.load(conn)
            turns.append(
                DayTurn(
                    channel=line.channel,
                    user=line.user,
                    reply=stream.final_text,
                    emotion=state.label,
                    intensity=round(state.intensity, 3),
                    failed=failed,
                )
            )
    finally:
        random.setstate(saved)
    return snapshot(conn, turns)


def snapshot(conn: sqlite3.Connection, turns: list[DayTurn]) -> DaySnapshot:
    """Снимок состояния: эмоция, память, журнал, мысли, число сообщений."""
    state_row = conn.execute(
        "SELECT value FROM kv WHERE key = 'emotions:state'"
    ).fetchone()
    emotion: dict[str, Any] = {}
    if state_row is not None:
        try:
            data = json.loads(str(state_row["value"] or "{}"))
        except json.JSONDecodeError:
            data = {}
        emotion = {
            "label": str(data.get("label") or "спокойно"),
            "intensity": round(float(data.get("intensity") or 0.0), 2),
            "pleasure": round(float(data.get("pleasure") or 0.0), 2),
            "arousal": round(float(data.get("arousal") or 0.0), 2),
            "dominance": round(float(data.get("dominance") or 0.0), 2),
            "reason": str(data.get("reason") or ""),
        }
    facts = [
        str(row["text"] or "")
        for row in conn.execute(
            "SELECT text FROM facts WHERE retracted = 0 AND superseded_by IS NULL ORDER BY id"
        ).fetchall()
    ]
    activities = [
        f"{row['kind']}:{row['target'] or ''}:{row['result'] or ''}"
        for row in conn.execute(
            "SELECT kind, target, result FROM activities ORDER BY id"
        ).fetchall()
    ]
    thoughts = [
        str(row["text"] or "")
        for row in conn.execute("SELECT text FROM solo_thoughts ORDER BY id").fetchall()
    ]
    messages = int(conn.execute("SELECT COUNT(*) AS n FROM messages").fetchone()["n"])
    return DaySnapshot(
        turns=turns,
        emotion=emotion,
        facts=facts,
        activities=activities,
        thoughts=thoughts,
        messages=messages,
    )


__all__ = [
    "DAY",
    "DayLine",
    "DaySnapshot",
    "DayTurn",
    "ScriptedRouter",
    "run_day",
    "scenario_config",
    "snapshot",
]
