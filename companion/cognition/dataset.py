"""Данные для обучения appraisal: свои наблюдения и внешний корпус.

Здесь нет правил и ключевых слов. Модуль только собирает пары «реплика →
эмоция/значимость» из того, что уже произошло в жизни сервиса, и из корпуса,
сгенерированного локальной моделью. Разметка не фильтруется по содержанию:
классификатор должен видеть и грубое, и пошлое, иначе он узнает только
вежливый русский.
"""

from __future__ import annotations

import json
import random
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path

from ..emotions.core import EMOTIONS

MIN_TEXT = 3
MAX_TEXT = 500


@dataclass
class AppraisalExample:
    text: str
    label: str
    significance: float | None = None
    source: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def clean_text(text: str) -> str:
    return " ".join(str(text or "").split())[:MAX_TEXT]


def valid_text(text: str) -> bool:
    return MIN_TEXT <= len(text) <= MAX_TEXT


def collect_from_db(
    conn: sqlite3.Connection, *, include_legacy_emotions: bool = False
) -> list[AppraisalExample]:
    """Собрать размеченные appraisal-события из локальной истории.

    Основной источник — `machine_observations(kind='appraisal')`: это оценка
    реплики, а не итоговое настроение. Старые `kind='emotion'` содержат эмоцию
    после контекста, поэтому по умолчанию не участвуют: иначе классификатор
    учится шуму. Их можно вернуть флагом для экспериментов.
    """
    kinds = ("emotion", "appraisal") if include_legacy_emotions else ("appraisal",)
    placeholders = ", ".join("?" for _ in kinds)
    out: list[AppraisalExample] = []
    rows = conn.execute(
        "SELECT payload FROM machine_observations "
        f"WHERE kind IN ({placeholders}) ORDER BY rowid",
        kinds,
    )
    for (payload,) in rows:
        try:
            data = json.loads(payload)
        except (TypeError, ValueError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        label = str(data.get("label") or "")
        if label not in EMOTIONS:
            continue
        text = clean_text(
            data.get("text")
            or data.get("context")
            or data.get("user_text")
            or ""
        )
        if not valid_text(text):
            continue
        significance = data.get("significance")
        try:
            significance_value = (
                None
                if significance is None
                else max(0.0, min(1.0, float(significance)))
            )
        except (TypeError, ValueError):
            significance_value = None
        out.append(
            AppraisalExample(
                text=text,
                label=label,
                significance=significance_value,
                source=str(data.get("source") or "history"),
            )
        )
    return out


def load_jsonl(path: Path) -> list[AppraisalExample]:
    out: list[AppraisalExample] = []
    if not path.exists():
        return out
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            label = str(data.get("label") or "")
            if label not in EMOTIONS:
                continue
            text = clean_text(data.get("text") or "")
            if not valid_text(text):
                continue
            significance = data.get("significance")
            try:
                value = (
                    None
                    if significance is None
                    else max(0.0, min(1.0, float(significance)))
                )
            except (TypeError, ValueError):
                value = None
            out.append(
                AppraisalExample(
                    text=text,
                    label=label,
                    significance=value,
                    source=str(data.get("source") or path.name),
                )
            )
    return out


def collect(
    paths: list[Path],
    conn: sqlite3.Connection | None = None,
    *,
    include_legacy_emotions: bool = False,
) -> list[AppraisalExample]:
    """Объединить источники и убрать буквальные повторы текста."""
    items: list[AppraisalExample] = []
    if conn is not None:
        items.extend(
            collect_from_db(conn, include_legacy_emotions=include_legacy_emotions)
        )
    for path in paths:
        items.extend(load_jsonl(path))
    seen: dict[str, AppraisalExample] = {}
    for item in items:
        key = (item.text.casefold(), item.label)
        seen.setdefault(key, item)
    return list(seen.values())


def split(
    items: list[AppraisalExample], *, val_share: float = 0.2, seed: int = 13
) -> tuple[list[AppraisalExample], list[AppraisalExample]]:
    """Разделить по меткам, чтобы редкая эмоция была и в обучении, и в проверке."""
    by_label: dict[str, list[AppraisalExample]] = {}
    for item in items:
        by_label.setdefault(item.label, []).append(item)
    rnd = random.Random(seed)
    train: list[AppraisalExample] = []
    val: list[AppraisalExample] = []
    for label_items in by_label.values():
        rnd.shuffle(label_items)
        if len(label_items) <= 2:
            train.extend(label_items)
            continue
        cut = max(1, int(round(len(label_items) * val_share)))
        val.extend(label_items[:cut])
        train.extend(label_items[cut:])
    rnd.shuffle(train)
    rnd.shuffle(val)
    return train, val


def write_jsonl(path: Path, items: list[AppraisalExample]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item.to_dict(), ensure_ascii=False) + "\n")


def log_appraisal(
    conn: sqlite3.Connection,
    *,
    text: str,
    label: str,
    significance: float,
    reason: str = "",
    source: str = "",
) -> None:
    """Записать размеченное событие для будущего обучения."""
    if label not in EMOTIONS:
        return
    clean = clean_text(text)
    if not valid_text(clean):
        return
    payload = json.dumps(
        {
            "text": clean,
            "label": label,
            "significance": round(max(0.0, min(1.0, float(significance))), 4),
            "reason": str(reason or "")[:160],
            "source": str(source or ""),
        },
        ensure_ascii=False,
    )
    conn.execute(
        "INSERT INTO machine_observations(ts, kind, payload) "
        "VALUES (datetime('now'), 'appraisal', ?)",
        (payload,),
    )
