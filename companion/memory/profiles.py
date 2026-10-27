"""Образ персонажа: набор опорных картинок, по которым она узнаёт его снова.

Правило одно: **картинка принадлежит образу, если она ближе к образу, чем к
любой другой картинке, которую она знает**. Не «похожа», а именно ближе.

Что показал замер (CLIP ViT-B/32, 13 артов 2B против 12 чужих картинок, протокол
leave-one-out, «остальное» = чужие плюс те арты 2B, что в памяти, но не в образе):

    опор в образе   верно узнала   ложных срабатываний
         12             12/13              1/12
          9             10/13              1/12
          5              8/13              0/12
          3              3/13              0/12

Итого 52 проверки верных картинок — узнана 31; 48 проверок чужих — ложных 2.
Правило работает консервативно: оно лучше промолчит, чем припишет чужое.

Два вывода, которые определили устройство:

**Разделяет не близость, а разрыв.** Абсолютная близость к образу не
отделяет 2B от чужих картинок вовсе: свои 0.40–0.87, чужие 0.59–0.80 —
перекрытие полное. А вот разрыв «близость к образу минус близость к лучшей
из остальных» разделяет: свои не ниже −0.04, чужие не выше −0.20.

**Близость надо считать к центроиду, а не к лучшей опоре.** «Максимум по
опорам» в том же замере даёт 12/13, когда в памяти нет других картинок этого
персонажа, и 0/13, когда есть: лучшая одиночная опора проигрывает другой
той же картинке. Центроид усредняет позы и не сдаётся: 10–12/13 в обоих
случаях.

Отсюда и честное ограничение: образ должен набрать опоры. Три — мало, девять
уже надёжно, двенадцать — отлично. Поэтому образ пополняется по мере
обучения: узнанную картинку стоит добавить в образ, и тогда следующая будет
узнана лучше.

Чего CLIP не умеет: отвечать на вопрос «кто это». Он отвечает на вопрос
«тот же ли это персонаж». Имя, внешность и характер она узнаёт сама — по
описанию картинки, по подписи, по тому, что ей сказали. Поэтому образ — это
фильтр, а не узнавание.

Профиль хранит ссылки на картинки, которые она и так помнит: отдельные
отпечатки дублировать незачем, а картинка, удалённая из памяти, исчезает и из
образа.
"""

from __future__ import annotations

import logging
import sqlite3
from typing import Any

from . import vectors

log = logging.getLogger(__name__)


# --- настройки ---------------------------------------------------------------


def _thresholds() -> tuple[float, float]:
    """(минимальная близость к образу, запас перед «остальными»).

    Минимальная близость — это пол, а не разделитель: абсолютная близость к
    образу не отделяет персонажа от чужих картинок (замер: свои 0.40–0.87,
    чужие 0.59–0.80), поэтому порог стоит низко и отсекает только совсем
    далёкое. Запас — то, насколько образ должен быть ближе к опорам, чем к
    любой другой известной картинке. Разделяет именно запас, а не порог.
    """
    from ..config import load_memory

    cfg = load_memory()
    return float(cfg.image_profile_min_score), float(cfg.image_profile_margin)


# --- профили -----------------------------------------------------------------


def create_profile(conn: sqlite3.Connection, name: str, note: str = "") -> dict[str, Any]:
    """Создать образ. Имя — как она его называет: «2B», «девочка с PureRef»."""
    clean = str(name or "").strip()[:80]
    if not clean:
        return {"ok": False, "reason": "образу нужно имя"}
    existing = conn.execute(
        "SELECT id FROM character_profiles WHERE name = ?", (clean,)
    ).fetchone()
    if existing is not None:
        return {
            "ok": False,
            "reason": "образ с таким именем уже есть",
            "id": int(existing["id"]),
        }
    cur = conn.execute(
        "INSERT INTO character_profiles(name, note, ts, updated_at) "
        "VALUES (?, ?, datetime('now'), datetime('now'))",
        (clean, str(note or "").strip()[:400]),
    )
    profile_id = int(cur.lastrowid or 0)
    log.info("Создан образ персонажа «%s» (#%s)", clean, profile_id)
    return {"ok": True, "id": profile_id, "name": clean}


def delete_profile(conn: sqlite3.Connection, profile_id: int) -> bool:
    """Убрать образ вместе с его опорными картинками."""
    cur = conn.execute(
        "DELETE FROM character_profiles WHERE id = ?", (int(profile_id),)
    )
    return bool(cur.rowcount)


def list_profiles(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Все образы с их опорами."""
    rows = conn.execute(
        "SELECT id, name, note, ts, updated_at FROM character_profiles ORDER BY name"
    ).fetchall()
    result = []
    for row in rows:
        profile_id = int(row["id"])
        result.append(
            {
                "id": profile_id,
                "name": str(row["name"] or ""),
                "note": str(row["note"] or ""),
                "ts": str(row["ts"] or ""),
                "updated_at": str(row["updated_at"] or ""),
                "references": profile_references(conn, profile_id),
            }
        )
    return result


def get_profile(conn: sqlite3.Connection, profile_id: int) -> dict[str, Any] | None:
    """Один образ с опорами."""
    row = conn.execute(
        "SELECT id, name, note, ts, updated_at FROM character_profiles WHERE id = ?",
        (int(profile_id),),
    ).fetchone()
    if row is None:
        return None
    profile_id = int(row["id"])
    return {
        "id": profile_id,
        "name": str(row["name"] or ""),
        "note": str(row["note"] or ""),
        "ts": str(row["ts"] or ""),
        "updated_at": str(row["updated_at"] or ""),
        "references": profile_references(conn, profile_id),
    }


# --- опорные картинки --------------------------------------------------------


def profile_references(conn: sqlite3.Connection, profile_id: int) -> list[dict[str, Any]]:
    """Опорные картинки образа."""
    rows = conn.execute(
        "SELECT r.image_id, r.ts, a.description, a.path, a.importance, "
        "(v.image_id IS NOT NULL) AS has_vector "
        "FROM character_profile_images r "
        "JOIN attachments a ON a.id = r.image_id "
        "LEFT JOIN image_vectors v ON v.image_id = r.image_id "
        "WHERE r.profile_id = ? ORDER BY r.image_id",
        (int(profile_id),),
    ).fetchall()
    return [
        {
            "image_id": int(row["image_id"]),
            "description": str(row["description"] or ""),
            "path": str(row["path"] or ""),
            "importance": float(row["importance"] or 0.0),
            "has_vector": bool(row["has_vector"]),
            "ts": str(row["ts"] or ""),
        }
        for row in rows
    ]


def add_reference(
    conn: sqlite3.Connection, profile_id: int, image_id: int
) -> dict[str, Any]:
    """Добавить картинку в опоры образа.

    Отпечаток нужен сразу: без него образ ничего не сможет узнавать. Если его
    ещё нет (картинку только что прислали), считаем сейчас — это и есть тот
    случай, ради которого образ и создаётся.
    """
    profile = get_profile(conn, profile_id)
    if profile is None:
        return {"ok": False, "reason": "образа с таким id нет"}
    row = conn.execute(
        "SELECT id, path FROM attachments WHERE id = ?", (int(image_id),)
    ).fetchone()
    if row is None:
        return {"ok": False, "reason": "картинки с таким id нет в памяти"}
    image_id = int(row["id"])
    if vectors.get(conn, image_id) is None:
        if not _embed_from_file(conn, image_id, str(row["path"] or "")):
            return {
                "ok": False,
                "reason": "у картинки не получилось посчитать отпечаток (CLIP недоступен?)",
            }
    conn.execute(
        "INSERT OR IGNORE INTO character_profile_images(profile_id, image_id, ts) "
        "VALUES (?, ?, datetime('now'))",
        (int(profile_id), image_id),
    )
    conn.execute(
        "UPDATE character_profiles SET updated_at = datetime('now') WHERE id = ?",
        (int(profile_id),),
    )
    log.info("Картинка #%s добавлена в образ «%s»", image_id, profile["name"])
    return {
        "ok": True,
        "profile_id": int(profile_id),
        "image_id": image_id,
        "references": len(profile_references(conn, profile_id)),
    }


def remove_reference(conn: sqlite3.Connection, profile_id: int, image_id: int) -> bool:
    """Убрать картинку из опор образа."""
    cur = conn.execute(
        "DELETE FROM character_profile_images WHERE profile_id = ? AND image_id = ?",
        (int(profile_id), int(image_id)),
    )
    if cur.rowcount:
        conn.execute(
            "UPDATE character_profiles SET updated_at = datetime('now') WHERE id = ?",
            (int(profile_id),),
        )
        return True
    return False


def _embed_from_file(conn: sqlite3.Connection, image_id: int, path: str) -> bool:
    """Посчитать отпечаток картинки по сохранённому файлу."""
    if not path:
        return False
    from ..channels.attachments import read_saved_image

    saved = read_saved_image(path)
    if not saved:
        log.info("Файл картинки #%s не читается: %s", image_id, path)
        return False
    payload = saved[0]
    vector = vectors.embed_file(conn, image_id, payload)
    return bool(vector)


# --- узнавание ---------------------------------------------------------------


def _reference_vectors(
    conn: sqlite3.Connection, profile_id: int
) -> tuple[list[list[float]], list[int]]:
    """Отпечатки опор образа и id картинок, которые в него входят."""
    rows = conn.execute(
        "SELECT r.image_id, v.vector FROM character_profile_images r "
        "JOIN image_vectors v ON v.image_id = r.image_id "
        "WHERE r.profile_id = ?",
        (int(profile_id),),
    ).fetchall()
    vectors_out: list[list[float]] = []
    image_ids: list[int] = []
    for row in rows:
        unpacked = vectors.decode(row["vector"])
        if unpacked:
            vectors_out.append(unpacked)
            image_ids.append(int(row["image_id"]))
    return vectors_out, image_ids


def _centroid(refs: list[list[float]]) -> list[float]:
    """Среднее по опорам, нормированное: направление «этот персонаж».

    Именно центроид, а не лучшая опора: одна опора — это одна поза, и новый
    арт того же персонажа с другой позой оказывается к ней дальше, чем
    чужой персонаж в похожей позе. Среднее усредняет позы.
    """
    if not refs:
        return []
    size = len(refs[0])
    mean = [sum(ref[i] for ref in refs) / len(refs) for i in range(size)]
    norm = sum(value * value for value in mean) ** 0.5
    if norm <= 0:
        return []
    return [value / norm for value in mean]


def match_vector(
    conn: sqlite3.Connection,
    profile_id: int,
    vector: list[float],
    *,
    exclude_image: int = 0,
) -> dict[str, Any]:
    """Отнести отпечаток к образу или нет.

    Правило: картинка принадлежит образу, если она ближе к его опорам, чем к
    любой другой картинке, которую она знает, — и при этом не слишком далеко
    от опор в абсолютном смысле.
    """
    min_score, margin = _thresholds()
    refs, ref_ids = _reference_vectors(conn, profile_id)
    if not vector or not refs:
        return {
            "ok": False,
            "matched": False,
            "reason": "у образа нет опор с отпечатками",
        }
    from . import clip

    center = _centroid(refs)
    profile_score = clip.similarity(vector, center)
    excluded = set(ref_ids)
    if exclude_image:
        excluded.add(int(exclude_image))
    others = conn.execute(
        "SELECT image_id, vector FROM image_vectors WHERE model = ?", (clip.model_key(),)
    ).fetchall()
    best_other = -1.0
    best_other_id = 0
    for row in others:
        image_id = int(row["image_id"])
        if image_id in excluded:
            continue
        unpacked = vectors.decode(row["vector"])
        if not unpacked:
            continue
        score = clip.similarity(vector, unpacked)
        if score > best_other:
            best_other = score
            best_other_id = image_id
    gap = profile_score - best_other if best_other >= 0 else profile_score
    matched = profile_score >= min_score and gap > margin
    return {
        "ok": True,
        "matched": bool(matched),
        "score": round(float(profile_score), 3),
        "other_score": round(float(best_other), 3) if best_other >= 0 else None,
        "gap": round(float(gap), 3),
        "other_image_id": best_other_id or None,
        "references": len(refs),
        "min_score": min_score,
        "margin": margin,
    }


def check_image(
    conn: sqlite3.Connection, image_id: int, profile_id: int | None = None
) -> dict[str, Any]:
    """Проверить картинку из памяти: чей это образ?

    Если профиль не указан, проверяются все: возвращается тот, к которому
    картинка ближе всего.
    """
    image_id = int(image_id)
    vector = vectors.get(conn, image_id)
    if vector is None:
        row = conn.execute(
            "SELECT path FROM attachments WHERE id = ?", (image_id,)
        ).fetchone()
        if row is None:
            return {"ok": False, "reason": "картинки с таким id нет в памяти"}
        if not _embed_from_file(conn, image_id, str(row["path"] or "")):
            return {
                "ok": False,
                "reason": "у картинки нет отпечатка (CLIP недоступен?)",
            }
        vector = vectors.get(conn, image_id)
    if vector is None:
        return {"ok": False, "reason": "у картинки нет отпечатка (CLIP недоступен?)"}

    if profile_id is not None:
        profile = get_profile(conn, profile_id)
        if profile is None:
            return {"ok": False, "reason": "образа с таким id нет"}
        result = match_vector(conn, profile_id, vector, exclude_image=image_id)
        return {
            **result,
            "image_id": image_id,
            "profile_id": int(profile_id),
            "profile_name": profile["name"],
        }

    checks = []
    for row in conn.execute("SELECT id, name FROM character_profiles ORDER BY name"):
        result = match_vector(
            conn, int(row["id"]), vector, exclude_image=image_id
        )
        if result.get("ok"):
            checks.append(
                {
                    "profile_id": int(row["id"]),
                    "profile_name": str(row["name"] or ""),
                    "matched": bool(result["matched"]),
                    "score": result["score"],
                    "other_score": result["other_score"],
                }
            )
    if not checks:
        return {"ok": True, "image_id": image_id, "matched": False, "reason": "образов нет"}
    checks.sort(key=lambda item: -float(item["score"]))
    best = checks[0]
    return {
        "ok": True,
        "image_id": image_id,
        "matched": any(item["matched"] for item in checks),
        "profile_id": best["profile_id"],
        "profile_name": best["profile_name"],
        "score": best["score"],
        "other_score": best["other_score"],
        "checks": checks,
    }


__all__ = [
    "add_reference",
    "check_image",
    "create_profile",
    "delete_profile",
    "get_profile",
    "list_profiles",
    "match_vector",
    "profile_references",
    "remove_reference",
]
