"""Учебник по его словам: проверка, что память всё ещё учится правильно.

Набор — его настоящие реплики и факты, которые она из них вывела. Лежит в
`data/` (вне git: это личное). В репозитории лежит обезличенный образец,
чтобы механизм проверялся обычными тестами.

Проверка отвечает на один вопрос: если она перечитает эти слова сейчас,
выведет ли она те же факты. Если нет — значит, что-то в памяти изменилось
и надо разбираться, а не радоваться.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..db.db import fetch_all_async
from .audit import similarity

log = logging.getLogger(__name__)

# Набор лежит рядом с базой, а не в git.
DATASET_NAME = "memory_check.jsonl"
# Порог похожести: факт засчитан, если найденный говорит о том же.
MATCH_THRESHOLD = 0.42
# Какая доля прежних фактов должна находиться: извлечение недетерминировано,
# и полное совпадение не бывает никогда.
MIN_SHARE = 0.6


@dataclass
class Case:
    """Один случай: слова и то, что из них должно получиться."""

    messages: list[dict[str, str]] = field(default_factory=list)
    expected: list[dict[str, str]] = field(default_factory=list)
    name: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "messages": self.messages, "expected": self.expected}


def dataset_path(root: Path) -> Path:
    """Где лежит набор: рядом с базой, вне git."""
    return Path(root) / "data" / DATASET_NAME


def load_cases(path: Path) -> list[Case]:
    """Прочитать набор."""
    cases: list[Case] = []
    if not Path(path).exists():
        return cases
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        data = json.loads(line)
        cases.append(
            Case(
                messages=list(data.get("messages") or []),
                expected=list(data.get("expected") or []),
                name=str(data.get("name") or f"случай {len(cases) + 1}"),
            )
        )
    return cases


def save_cases(path: Path, cases: list[Case]) -> None:
    """Записать набор."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(case.to_dict(), ensure_ascii=False) for case in cases]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def compare(
    found: list[dict[str, Any]], expected: list[dict[str, Any]], threshold: float = MATCH_THRESHOLD
) -> dict[str, Any]:
    """Что нашлось, чего не хватает и что лишнее."""
    missing: list[str] = []
    extra: list[str] = []
    matched: list[str] = []
    used: set[int] = set()
    for want in expected:
        want_text = str(want.get("text") or "")
        best = -1.0
        best_index = -1
        for index, got in enumerate(found):
            if index in used:
                continue
            score = similarity(want_text, str(got.get("text") or ""))
            if score > best:
                best = score
                best_index = index
        if best >= threshold and best_index >= 0:
            used.add(best_index)
            matched.append(want_text)
        else:
            missing.append(want_text)
    for index, got in enumerate(found):
        if index not in used:
            extra.append(str(got.get("text") or ""))
    return {
        "ok": not missing,
        "matched": matched,
        "missing": missing,
        "extra": extra,
    }


async def compare_by_model(
    router: Any, found: list[dict[str, Any]], expected: list[dict[str, Any]]
) -> dict[str, Any]:
    """Сравнить два списка фактов по смыслу, а не по словам.

    Одни и те же факты выходят разными словами («известен под ником "пак"» и
    «подпись в дискорде — "пак"»), и лексическая мера тут бессильна. Поэтому
    вопрос «это тот же факт?» решает модель — одним звонком на весь список.
    """
    if not found or not expected:
        return {
            "ok": not expected,
            "matched": [],
            "missing": [str(e.get("text") or "") for e in expected],
            "extra": [],
        }
    prompt = (
        "Вот факты, которые были выведены раньше:\n"
        + "\n".join(f"- {e.get('text')}" for e in expected)
        + "\n\nВот факты, которые выведены сейчас:\n"
        + "\n".join(f"- {f.get('text')}" for f in found)
        + "\n\nОтветь одним JSON: {\"missing\": [тексты фактов, которых больше нет, "
        "теми же словами], \"extra\": [тексты новых фактов, которых раньше не было]}. "
        "Один и тот же факт, сказанный иначе, — это не missing и не extra."
    )
    schema = {
        "type": "object",
        "properties": {
            "missing": {"type": "array", "items": {"type": "string"}},
            "extra": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["missing", "extra"],
    }
    try:
        data = await router.structured(
            "autonomy",
            [
                {"role": "system", "content": "Отвечай по-русски, только JSON."},
                {"role": "user", "content": prompt},
            ],
            schema,
            {"conversation": "memory-check"},
        )
    except Exception as exc:  # noqa: BLE001 - проверка не должна падать
        log.info("Сверка по смыслу не вышла: %s", exc)
        return compare(found, expected)
    missing = [str(text) for text in (data.get("missing") or [])]
    extra = [str(text) for text in (data.get("extra") or [])]
    return {
        "ok": not missing,
        "matched": [],
        "missing": missing,
        "extra": extra,
        "expected_count": len(expected),
        "missing_count": len(missing),
    }


async def run_case(router: Any, case: Case, tmp_root: Path) -> dict[str, Any]:  # noqa: ANN401
    """Прогнать извлечение по словам случая и сравнить с ожидаемым."""
    from ..db.db import connect, init_db
    from .extract import FactExtractor

    db_file = Path(tmp_root) / "check.db"
    conn = connect(db_file)
    init_db(conn)
    try:
        extractor = FactExtractor(router)
        found = await extractor.extract(conn, case.messages)
    finally:
        conn.close()
        for suffix in ("", "-wal", "-shm"):
            leftover = Path(str(db_file) + suffix)
            await asyncio.to_thread(leftover.unlink, True)
    # Смысловая сверка — через модель; лексическая остаётся запасным путём.
    report = await compare_by_model(router, found, case.expected)
    # Извлечение недетерминировано: из одних и тех же слов модель каждый раз
    # выбирает немного разные факты. Поэтому проверка терпит к разнице, а
    # ловит настоящую регрессию — когда пропала половина фактов.
    expected_count = int(report.get("expected_count") or len(case.expected))
    missing_count = int(report.get("missing_count") or len(report.get("missing") or []))
    share = 1.0 - (missing_count / expected_count if expected_count else 1.0)
    report["share"] = round(share, 2)
    report["ok"] = share >= MIN_SHARE
    return {"name": case.name, **report}


async def build_from_db(
    conn: sqlite3.Connection, router: Any, *, messages: int = 60, tmp_root: Path | None = None
) -> Case:
    """Собрать случай из живой базы: его реплики и то, что извлечение выдаёт.

    Эталон — не «как должно быть», а «как выходит сейчас»: проверка нужна,
    чтобы ловить регрессии (сломался промпт, сменилась модель, испортилась
    рубрика). Ожидаемое, чего знать нельзя, — это уже работа для человека.
    """
    import tempfile

    from ..db.db import connect, init_db
    from .extract import FactExtractor

    rows = await fetch_all_async(
        conn,
        "SELECT role, text FROM messages WHERE role = 'user' AND text != '' "
        "ORDER BY id DESC LIMIT ?",
        (int(messages),),
    )
    chat = [{"role": row["role"], "text": row["text"]} for row in reversed(rows)]

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp_root or tmp)
        db_file = root / "build.db"
        conn2 = connect(db_file)
        init_db(conn2)
        try:
            found = await FactExtractor(router).extract(conn2, chat)
        finally:
            conn2.close()
    expected = [
        {"text": str(item.get("text") or ""), "subject": str(item.get("subject") or "user")}
        for item in found
        if str(item.get("text") or "").strip()
    ]
    return Case(messages=chat, expected=expected, name="живая база")


__all__ = [
    "Case",
    "DATASET_NAME",
    "MATCH_THRESHOLD",
    "build_from_db",
    "compare",
    "compare_by_model",
    "dataset_path",
    "load_cases",
    "run_case",
    "save_cases",
]
