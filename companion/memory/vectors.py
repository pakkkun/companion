"""Отпечатки картинок в базе: что похоже, а что — тот же самый кадр.

Сам отпечаток считает ``clip.py``; здесь он лежит и ищется. Хранится он как
float32 в BLOB — без numpy и без внешних векторных баз: картинок у неё сотни,
и честного перебора на 512 чисел более чем достаточно.
"""

from __future__ import annotations

import logging
import sqlite3
import struct
from array import array
from typing import Any

from ..channels.attachments import absolute_path
from . import clip

log = logging.getLogger(__name__)

# Формат хранения отпечатка. Меняется вместе с моделью — тогда старые
# отпечатки просто не читаются, а не дают тихую чушь.
FORMAT = "f32"


def _pack(vector: list[float]) -> bytes:
    return array("f", [float(value) for value in vector]).tobytes()


def _unpack(blob: bytes) -> list[float]:
    if not blob:
        return []
    count = len(blob) // struct.calcsize("f")
    return list(struct.unpack(f"<{count}f", blob))


def decode(blob: bytes) -> list[float]:
    """Разобрать отпечаток из BLOB. Public — им пользуются другие модули."""
    return _unpack(blob)


def save(conn: sqlite3.Connection, image_id: int, vector: list[float]) -> None:
    """Положить отпечаток картинки (старый заменяется)."""
    if not image_id or not vector:
        return
    conn.execute(
        "INSERT INTO image_vectors(image_id, model, dim, vector, ts) "
        "VALUES (?, ?, ?, ?, datetime('now')) "
        "ON CONFLICT(image_id) DO UPDATE SET model = excluded.model, "
        "dim = excluded.dim, vector = excluded.vector, ts = excluded.ts",
        (int(image_id), clip.model_key(), len(vector), _pack(vector)),
    )


def get(conn: sqlite3.Connection, image_id: int) -> list[float] | None:
    row = conn.execute(
        "SELECT model, vector FROM image_vectors WHERE image_id = ?", (int(image_id),)
    ).fetchone()
    if row is None or str(row["model"]) != clip.model_key():
        return None
    vector = _unpack(row["vector"])
    return vector or None


def embed_file(conn: sqlite3.Connection, image_id: int, data: bytes) -> list[float] | None:
    """Посчитать отпечаток и сразу сохранить. None — CLIP недоступен или кадр не разобрался."""
    vector = clip.embed_image(data)
    if vector:
        save(conn, image_id, vector)
    return vector


def nearest(
    conn: sqlite3.Connection,
    vector: list[float],
    *,
    limit: int = 3,
    exclude: int = 0,
    min_score: float = 0.0,
) -> list[dict[str, Any]]:
    """Самые похожие картинки: id, описание, путь и близость.

    Сравниваются только отпечатки той же модели: у другой модели своя система
    координат, и косинус между ними — случайное число.
    """
    if not vector:
        return []
    rows = conn.execute(
        "SELECT v.image_id, v.vector, a.description, a.path, a.importance "
        "FROM image_vectors v JOIN attachments a ON a.id = v.image_id "
        "WHERE v.model = ?",
        (clip.model_key(),),
    ).fetchall()
    scored: list[tuple[float, dict[str, Any]]] = []
    for row in rows:
        image_id = int(row["image_id"])
        if exclude and image_id == int(exclude):
            continue
        score = clip.similarity(vector, _unpack(row["vector"]))
        if score < float(min_score):
            continue
        scored.append(
            (
                score,
                {
                    "id": image_id,
                    "score": round(score, 3),
                    "description": str(row["description"] or ""),
                    "path": str(row["path"] or ""),
                    "importance": float(row["importance"] or 0.0),
                },
            )
        )
    scored.sort(key=lambda pair: -pair[0])
    return [item for _, item in scored[: int(limit)]]


def missing(conn: sqlite3.Connection, *, limit: int = 20) -> list[dict[str, Any]]:
    """Картинки, у которых ещё нет отпечатка: их можно досчитать потихоньку.

    Пропускаются две беды: отпечаток, посчитанный другой моделью (после
    смены весов его надо пересчитать), и запись, чей файл исчез — иначе
    досчёт бился бы об одну и ту же битую картинку и не доходил до живых.
    """
    rows = conn.execute(
        "SELECT a.id, a.path, a.description FROM attachments a "
        "LEFT JOIN image_vectors v ON v.image_id = a.id "
        "WHERE (v.image_id IS NULL OR v.model != ?) AND a.path != '' "
        "ORDER BY a.importance DESC, a.id DESC LIMIT ?",
        (clip.model_key(), max(int(limit) * 4, int(limit))),
    ).fetchall()
    out: list[dict[str, Any]] = []
    for row in rows:
        if not absolute_path(str(row["path"])).exists():
            continue
        out.append(dict(row))
        if len(out) >= int(limit):
            break
    return out


__all__ = ["FORMAT", "decode", "embed_file", "get", "missing", "nearest", "save"]
