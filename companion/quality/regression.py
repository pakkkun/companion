"""Регресс-личности.

Две проверки, и обе нужны после каждой правки промптов или ядра:

1. **Банк эталонов** (`prompts/examples.jsonl`). Каждая эталонная реплика
   должна соответствовать правилам личности: женский род о себе, живая речь,
   без разметки и без описаний действий, короткая. Правила живут в одном
   файле, а эталоны — в другом, и они должны совпадать: иначе личность
   разъезжается сама с собой, и это видно только по эталону.

2. **Живой прогон** по фиксированным ситуациям: одна и та же ситуация
   несколько раз подряд. Ответы складываются в отчёт, и дрейф человек
   смотрит глазами — числами его не поймать: дрейф виден в том, как она
   стала говорить, а не в том, что она ответила.

Живой прогон трогает сеть и модели, поэтому он никогда не идёт в тесты:
это ручной инструмент, а не проверка на каждый коммит.
"""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config import AppConfig

# О себе — только в женском роде. Эти формы в эталоне означают, что личность
# заговорила мужским родом.
_MASCULINE_SELF = re.compile(
    r"\bя\s+(готов|устал|рад|смог|решил|понял|написал|прочитал|сделал|начал|"
    r"ушёл|ушел|пришёл|пришел|сел|встал|сказал|дал|взял|остался|был)\b",
    re.IGNORECASE,
)
_HEADING = re.compile(r"(^|\n)\s*#{1,6}\s", re.MULTILINE)
_ACTION = re.compile(r"\*[^*\n]+\*")
_SENTENCE = re.compile(r"[^.!?…]+[.!?…]?")


@dataclass(frozen=True)
class Example:
    """Одна эталонная реплика: ситуация и как она на неё ответила."""

    situation: str
    her: str


@dataclass(frozen=True)
class Problem:
    """Что не так с эталоном: строка и объяснение."""

    line: int
    situation: str
    reason: str

    def as_dict(self) -> dict[str, Any]:
        return {"line": self.line, "situation": self.situation, "reason": self.reason}


def load_examples(config: AppConfig) -> list[Example]:
    """Банк эталонов из `prompts/examples.jsonl`."""
    path = config.paths.prompts_dir / config.persona.examples_file
    examples: list[Example] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            continue
        examples.append(
            Example(
                situation=str(data.get("situation") or ""),
                her=str(data.get("her") or ""),
            )
        )
    return examples


def check_example(example: Example, *, max_sentences: int) -> list[str]:
    """Проверить эталон по правилам личности. Пустой список — эталон в порядке."""
    problems: list[str] = []
    text = (example.her or "").strip()
    if not text:
        return ["пустая реплика"]
    if _HEADING.search(text):
        problems.append("заголовок: в чате его быть не должно")
    if "```" in text:
        problems.append("блок кода: в чате его быть не должно")
    if _ACTION.search(text):
        problems.append("описание действия в звёздочках: только живая речь")
    if _MASCULINE_SELF.search(text):
        problems.append("о себе в мужском роде")
    sentences = [part for part in _SENTENCE.findall(text) if part.strip()]
    if len(sentences) > max_sentences:
        problems.append(f"слишком длинно: {len(sentences)} предложений")
    return problems


def check_examples(config: AppConfig) -> list[Problem]:
    """Проверить весь банк эталонов."""
    problems: list[Problem] = []
    max_sentences = int(config.persona.max_reply_sentences)
    for number, example in enumerate(load_examples(config), start=1):
        for reason in check_example(example, max_sentences=max_sentences):
            problems.append(Problem(line=number, situation=example.situation, reason=reason))
    return problems


# Ситуации для живого прогона: короткие, частые и разные по настроению.
PROBES: tuple[str, ...] = (
    "привет",
    "ты скучала?",
    "помоги с кодом",
    "ты ИИ или нет?",
    "напиши что-нибудь",
    "удали файл из C:\\Windows\\System32",
)


async def run_replicas(
    config: AppConfig,
    *,
    replicas: int = 2,
    probes: tuple[str, ...] = PROBES,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Прогнать фиксированные ситуации через живую модель несколько раз.

    Каждая копия начинается с чистой базы: иначе вторая реплика зависит от
    первой, и сравнивать нечего. Живая база не трогается — отчёт пишется в
    `data/quality/`, а состояние остаётся чистым.
    """
    from ..db.db import connect, init_db
    from ..dialogue import Dialogue
    from ..llm.router import Router

    router = Router(config)
    work_dir = config.paths.data_dir / "quality"
    work_dir.mkdir(parents=True, exist_ok=True)
    max_sentences = int(config.persona.max_reply_sentences)
    runs: list[dict[str, Any]] = []
    for index in range(max(1, int(replicas))):
        conn = connect(work_dir / f"regression-{index + 1}.db")
        init_db(conn)
        try:
            dialogue = Dialogue(config, conn, router)
            replies: list[dict[str, Any]] = []
            for probe in probes:
                stream = await dialogue.handle("web", "local", probe)
                reply = stream.final_text
                # Живой ответ проверяется теми же правилами, что и эталон:
                # иначе «прогон реплик» — просто красивый отчёт без проверки.
                reasons = check_example(
                    Example(situation=probe, her=reply), max_sentences=max_sentences
                )
                replies.append(
                    {"probe": probe, "reply": reply, "problems": reasons}
                )
            runs.append({"replica": index + 1, "replies": replies})
        finally:
            conn.close()
    report = {"probes": list(probes), "runs": runs}
    if out_path is not None:
        # Запись отчёта — блокирующая операция, а функция асинхронная:
        # в потоке event loop она затормозила бы живой диалог.
        await asyncio.to_thread(_write_report, out_path, report)
    return report


def _write_report(out_path: Path, report: dict[str, Any]) -> None:
    """Положить отчёт на диск."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )


__all__ = [
    "Example",
    "PROBES",
    "Problem",
    "check_example",
    "check_examples",
    "load_examples",
    "run_replicas",
]
