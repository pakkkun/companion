"""Части кадра как отдельные картинки: из одной картинки — много образов.

Вырезанный кусок сохраняется в память как обычная картинка: у него свой
отпечаток CLIP, своя палитра и свои теги. Дальше с ним работает тот же
механизм, что и с присланными картинками, — в том числе авто-привязка к
образам: кусок сам узнаёт, чей он, и ложится в опоры. Поэтому одна картинка
может дать несколько образов сразу: персонаж, его одежда и место за окном
становятся тремя разными кусками, и каждый узнаётся отдельно.

Связь с исходным кадром не теряется: по ней видно, из чего вырезан кусок.
"""

from __future__ import annotations

import hashlib
import logging
import sqlite3
from pathlib import Path
from typing import Any

from . import images

log = logging.getLogger(__name__)


def remember_source(
    conn: sqlite3.Connection,
    *,
    data: bytes,
    path: str = "",
    description: str = "",
    source: str = "",
    importance: float = 0.5,
) -> int:
    """Запись об исходном кадре: её id нужен, чтобы связать с ней части.

    Если такая картинка уже в памяти, берётся та же запись: повтор не
    должен плодить копии одного и того же кадра.
    """
    payload = bytes(data or b"")
    if not payload:
        return 0
    digest = hashlib.sha256(payload).hexdigest()
    row = conn.execute(
        "SELECT id FROM attachments WHERE sha256 = ? ORDER BY id DESC LIMIT 1",
        (digest,),
    ).fetchone()
    if row is not None:
        return int(row["id"])
    pictures = images.remember_pictures(
        conn,
        [
            {
                "path": path,
                "data": payload,
                "description": description or "кадр, разобранный на части",
                "label": Path(path).name or "image.png",
            }
        ],
        source=source or "vision-parts",
        importance=importance,
    )
    return int(pictures[0]["id"]) if pictures else 0


def _profile_of(conn: sqlite3.Connection, image_id: int) -> dict[str, Any]:
    """В какой образ кусок попал сам — по авто-привязке."""
    row = conn.execute(
        "SELECT p.id, p.name, p.kind FROM character_profile_images r "
        "JOIN character_profiles p ON p.id = r.profile_id WHERE r.image_id = ? "
        "ORDER BY r.ts DESC LIMIT 1",
        (int(image_id),),
    ).fetchone()
    if row is None:
        return {}
    return {
        "profile_id": int(row["id"]),
        "profile_name": str(row["name"] or ""),
        "profile_kind": str(row["kind"] or ""),
    }


def remember_parts(
    conn: sqlite3.Connection,
    *,
    data: bytes,
    parts: list[Any],
    source: str = "",
    source_image_id: int | None = None,
    importance: float = 0.5,
    min_side: int = 128,
) -> dict[str, Any]:
    """Сохранить части кадра как отдельные картинки.

    ``parts`` — список частей из :mod:`companion.machine.parts`. Часть без
    границ пропускается: вырезать нечего, а выдумывать рамку вместо модели
    нельзя.

    Возвращает список сохранённых кусков и список пропущенных — с причинами,
    чтобы вызывающий мог сказать, что именно не вышло.
    """
    from ..channels.attachments import save_image
    from ..machine.parts import crop_part

    saved: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for index, part in enumerate(parts or [], start=1):
        box = getattr(part, "box", None)
        if not box:
            skipped.append({"reason": "модель не указала границы", "name": getattr(part, "name", "")})
            continue
        crop = crop_part(data, tuple(box), min_side=min_side)
        if not crop:
            skipped.append({"reason": "кусок слишком мелкий", "name": getattr(part, "name", "")})
            continue
        kind = str(getattr(part, "kind", "") or "thing")
        kind_word = str(getattr(part, "kind_word", "") or kind)
        name = str(getattr(part, "name", "") or "").strip()
        description = str(getattr(part, "description", "") or "").strip()
        text = f"{kind_word}: {description}"
        if name:
            text = f"{kind_word} «{name}»: {description}"
        filename = f"part-{kind}-{index}.png"
        path = save_image(crop, filename)
        pictures = images.remember_pictures(
            conn,
            [
                {
                    "path": path,
                    "data": crop,
                    "description": text,
                    "label": filename,
                    "mime": "image/png",
                }
            ],
            source=source or "vision-parts",
            importance=importance,
        )
        for picture in pictures:
            image_id = int(picture.get("id") or 0)
            if not image_id:
                continue
            if source_image_id:
                # Связь с исходным кадром: без неё не видно, из чего вырезан
                # этот кусок.
                images.link_image(
                    conn,
                    image_id,
                    "part",
                    int(source_image_id),
                    note=description[:200],
                )
            entry = {
                "kind": kind,
                "name": name,
                "description": description,
                "image_id": image_id,
                "path": str(picture.get("path") or path),
                "seen_count": int(picture.get("seen_count") or 1),
            }
            entry.update(_profile_of(conn, image_id))
            saved.append(entry)
    if saved or skipped:
        log.info(
            "Части кадра: сохранено %d, пропущено %d", len(saved), len(skipped)
        )
    return {"saved": saved, "skipped": skipped}


__all__ = ["remember_parts", "remember_source"]
