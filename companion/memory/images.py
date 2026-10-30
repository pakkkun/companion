"""Память о картинках: описание, теги, важность и повторные показы.

Сырые файлы остаются в ``data/attachments``, а здесь — то, что она запомнила.
Одна и та же картинка не задваивается: повтор только увеличивает ``seen_count``
и слегка подкрепляет важность. По важности картинки живут по тем же ярусам,
что и факты: ниже порога забывания уходят в мусорку, выше незабываемого
порога не тускнеют вовсе.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..channels.attachments import ATTACHMENT_DIR, absolute_path
from ..db.db import get_kv, set_kv, transaction
from . import clip, palette, profiles, vectors
from .store import MemoryFragment

log = logging.getLogger(__name__)

IMAGE_KIND = "image"
DEFAULT_IMPORTANCE = 0.55
# Слова, которые не помогают искать картинку: без них теги — это шум.
_TAG_STOP = {
    "это",
    "как",
    "что",
    "где",
    "когда",
    "очень",
    "ещё",
    "уже",
    "если",
    "или",
    "для",
    "при",
    "над",
    "под",
    "без",
    "есть",
    "быть",
    "был",
    "была",
    "было",
    "были",
    "она",
    "оно",
    "они",
    "его",
    "её",
    "их",
    "на",
    "в",
    "с",
    "и",
    "а",
    "но",
    "не",
    "по",
    "из",
    "от",
    "до",
    "же",
    "ли",
    "то",
    "там",
    "тут",
}
_TAG_RE = re.compile(r"[A-Za-zА-Яа-яЁё0-9][A-Za-zА-Яа-яЁё0-9_-]{2,}")
_FILE_NOTE_RE = re.compile(r"\s*\(файл:\s*[^)]+\)\s*$")

_SEXUAL_MARKERS = (
    "эрот",
    "секс",
    "обнаж",
    "голый",
    "голая",
    "голое",
    "груд",
    "сосок",
    "поп",
    "ягод",
    "трус",
    "бель",
    "купальник",
    "интим",
    "поцел",
    "возбужд",
    "соблазн",
    "страст",
    "порн",
    "ню",
    "нижн",
    "откровен",
)
_CUTE_MARKERS = (
    "кот",
    "кош",
    "щен",
    "собак",
    "мил",
    "улыб",
    "смеш",
    "красив",
    "люб",
    "нежн",
    "обним",
    "цвет",
    "зай",
    "плюш",
)
_SCARY_MARKERS = (
    "кров",
    "труп",
    "рана",
    "ран",
    "насил",
    "ужас",
    "страш",
    "смерт",
    "боль",
    "плач",
    "монстр",
)


def parse_tags(raw: Any) -> list[str]:
    """Теги из базы: JSON-массив, но старые записи могут быть строкой."""
    if isinstance(raw, list):
        return [str(item).strip() for item in raw if str(item).strip()]
    text = str(raw or "").strip()
    if not text:
        return []
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        data = None
    if isinstance(data, list):
        return [str(item).strip() for item in data if str(item).strip()]
    return [item.strip() for item in text.split(",") if item.strip()]


def tags_from_description(text: str, *, limit: int = 12) -> list[str]:
    """Простые теги из описания: слова длиной от четырёх букв, без стоп-слов.

    Это не замена CLIP: теги помогают найти картинку по слову «эльф» или
    «кухня», а узнавание образов пока держится на описании.
    """
    counts: dict[str, int] = {}
    for match in _TAG_RE.findall((text or "").lower()):
        if match in _TAG_STOP:
            continue
        counts[match] = counts.get(match, 0) + 1
    ordered = sorted(counts, key=lambda word: (-counts[word], -len(word), word))
    return ordered[:limit]


def description_from_note(note: str) -> str:
    """Вытащить описание из строки истории «[картинка x: ...] (файл: ...)»."""
    text = _FILE_NOTE_RE.sub("", str(note or "").strip())
    if text.startswith("[картинка") and text.endswith("]"):
        inner = text[len("[картинка") : -1].strip()
        if ":" in inner:
            return inner.split(":", 1)[1].strip()
    return text


def _read_bytes(path: str) -> bytes:
    if not path:
        return b""
    try:
        return absolute_path(path).read_bytes()
    except OSError:
        return b""


def file_on_disk(path: str) -> bool:
    """Лежит ли файл картинки на диске.

    Путь в базе может вести в никуда: файл уехал в мусорку, а строка осталась.
    Панель должна говорить об этом прямо, а не показывать битую картинку.
    """
    if not path:
        return False
    try:
        return absolute_path(path).is_file()
    except OSError:
        return False


def _digest(data: bytes, path: str) -> str:
    if not data:
        data = _read_bytes(path)
    return hashlib.sha256(data).hexdigest() if data else ""


def _file_size(data: bytes, path: str) -> int:
    if data:
        return len(data)
    try:
        return int(absolute_path(path).stat().st_size)
    except OSError:
        return 0


def _merge_tags(existing: Any, fresh: list[str]) -> list[str]:
    merged = list(dict.fromkeys([*parse_tags(existing), *fresh]))
    return merged[:16]


def link_image(
    conn: sqlite3.Connection,
    image_id: int,
    kind: str,
    target_id: int | None,
    note: str = "",
) -> None:
    """Связать картинку с сообщением, фактом или проектом — без дублей.

    Дубли защищает уникальный индекс: две одновременные записи проходят
    мимо «сначала посмотри, потом вставь» иначе.
    """
    conn.execute(
        "INSERT OR IGNORE INTO image_links(image_id, kind, target_id, note) "
        "VALUES (?, ?, ?, ?)",
        (int(image_id), kind, target_id, str(note or "")[:300]),
    )


def record_images(
    conn: sqlite3.Connection, record_ids: list[int], *, limit: int = 4
) -> dict[int, list[dict[str, Any]]]:
    """Картинки, привязанные к записям знаний: для панели и для промпта.

    Одна запись может держать несколько картинок (кадр экрана и присланный
    файл), но в списке они не должны занимать весь экран — поэтому лимит.
    """
    ids = [int(item) for item in record_ids if item]
    if not ids:
        return {}
    marks = ",".join("?" * len(ids))
    rows = conn.execute(
        "SELECT l.target_id AS record_id, a.id, a.path, a.filename, a.description, "
        "a.importance, a.tags, a.pinned, a.sha256, a.last_seen_ts "
        f"FROM image_links l JOIN attachments a ON a.id = l.image_id "
        f"WHERE l.kind = 'knowledge' AND l.target_id IN ({marks}) "
        "ORDER BY a.pinned DESC, a.importance DESC, a.id DESC",
        ids,
    ).fetchall()
    out: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        record_id = int(row["record_id"])
        bucket = out.setdefault(record_id, [])
        if len(bucket) >= int(limit):
            continue
        bucket.append(
            {
                "id": int(row["id"]),
                "path": str(row["path"] or ""),
                "filename": str(row["filename"] or ""),
                "description": str(row["description"] or ""),
                "importance": float(row["importance"] or 0.0),
                "tags": parse_tags(row["tags"]),
                "pinned": bool(row["pinned"]),
                # Отпечаток файла: кадр у записи перезаписывается, и без
                # версии панель показывала бы старый кадр из кэша браузера.
                "sha256": str(row["sha256"] or ""),
                "last_seen_ts": str(row["last_seen_ts"] or ""),
            }
        )
    return out


def _write_record_frame(record_id: int, data: bytes, suffix: str) -> Path | None:
    """Сохранить кадр на диск: один файл на запись, старый формат убираем."""
    folder = Path(ATTACHMENT_DIR)
    try:
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"watch-{int(record_id)}{suffix}"
        # Кадр мог сохраниться в другом формате — старый файл иначе останется
        # сиротой и будет занимать место вечно.
        for old in folder.glob(f"watch-{int(record_id)}.*"):
            if old.suffix.lower() != suffix:
                old.unlink(missing_ok=True)
        path.write_bytes(data)
    except OSError as exc:
        log.info("Кадр к записи #%s не сохранился: %s", record_id, exc)
        return None
    return path


def _embed_frame_vector(payload: bytes, record_id: int) -> list[float] | None:
    """Отпечаток CLIP для кадра; не посчитался — значит None."""
    try:
        return clip.embed_image(payload)
    except Exception as exc:  # noqa: BLE001 - отпечаток не важнее кадра
        log.info("Отпечаток кадра #%s не посчитался: %s", record_id, exc)
        return None


def _update_record_frame(
    conn: sqlite3.Connection,
    image_id: int,
    *,
    path: Path,
    kind: str,
    digest: str,
    size: int,
    text: str,
    tags: list[str],
    phash_val: str,
) -> None:
    """Обновить карточку существующего кадра: файл свежий, карточка та же."""
    conn.execute(
        "UPDATE attachments SET path = ?, filename = ?, mime = ?, sha256 = ?, "
        "size = ?, description = ?, tags = ?, last_seen_ts = datetime('now'), "
        "seen_count = seen_count + 1, phash = ? WHERE id = ?",
        (
            str(path),
            path.name,
            kind,
            digest,
            size,
            text,
            json.dumps(tags, ensure_ascii=False),
            phash_val,
            image_id,
        ),
    )


def _insert_record_frame(
    conn: sqlite3.Connection,
    *,
    path: Path,
    kind: str,
    digest: str,
    size: int,
    text: str,
    tags: list[str],
    source: str,
    phash_val: str,
) -> int:
    """Создать карточку кадра и вернуть её id."""
    cur = conn.execute(
        "INSERT INTO attachments(ts, path, filename, mime, sha256, size, description, "
        "tags, source, importance, last_seen_ts, phash) "
        "VALUES (datetime('now'), ?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'), ?)",
        (
            str(path),
            path.name,
            kind,
            digest,
            size,
            text,
            json.dumps(tags, ensure_ascii=False),
            str(source or "watch"),
            DEFAULT_IMPORTANCE,
            phash_val,
        ),
    )
    return int(cur.lastrowid or 0)


def remember_record_frame(
    conn: sqlite3.Connection,
    record_id: int,
    *,
    data: bytes,
    description: str = "",
    source: str = "watch",
) -> dict[str, Any] | None:
    """Кадр к записи знаний: один файл на запись, свежий заменяет старый.

    Слежение идёт каждые пол-минуты, и складывать каждый кадр отдельной
    картинкой — значит забить память снимками одного и того же окна. Поэтому
    файл у записи один: он перезаписывается, а карточка остаётся та же.
    """
    if not data or not int(record_id or 0):
        return None
    from ..channels.attachments import _SUFFIX_BY_KIND, sniff_image_kind

    kind = sniff_image_kind(data)
    if not kind:
        return None
    suffix = _SUFFIX_BY_KIND.get(kind, ".png")
    path = _write_record_frame(int(record_id), data, suffix)
    if path is None:
        return None

    digest = hashlib.sha256(data).hexdigest()
    text = str(description or "").strip()
    tags = tags_from_description(f"{text} {path.name}")
    payload = _read_bytes(path)
    phash_val = phash(payload) if payload else ""
    if phash_val is None:
        phash_val = ""
    row = conn.execute(
        "SELECT a.id, a.sha256 FROM image_links l JOIN attachments a ON a.id = l.image_id "
        "WHERE l.kind = 'knowledge' AND l.target_id = ? ORDER BY a.id DESC LIMIT 1",
        (int(record_id),),
    ).fetchone()
    # Отпечаток CLIP считаем до записи в базу: это единственное дорогое
    # место, и держать ради него запись всей базы нельзя.
    # Считаем только когда кадр действительно изменился: слежка бьёт
    # одинаковый кадр каждые пол-минуты, а платить за это CLIP-ом незачем.
    stale = row is None or str(row["sha256"] or "") != digest
    vector: list[float] | None = None
    if stale and payload:
        vector = _embed_frame_vector(payload, int(record_id))
    if row is not None:
        image_id = int(row["id"])
        _update_record_frame(
            conn,
            image_id,
            path=path,
            kind=kind,
            digest=digest,
            size=len(data),
            text=text,
            tags=tags,
            phash_val=phash_val,
        )
        # Кадр сменился — старый отпечаток описывал бы прежнюю картинку.
        if vector:
            vectors.save(conn, image_id, vector)
            _link_similar(conn, image_id, vector)
    else:
        image_id = _insert_record_frame(
            conn,
            path=path,
            kind=kind,
            digest=digest,
            size=len(data),
            text=text,
            tags=tags,
            source=source,
            phash_val=phash_val,
        )
        link_image(conn, image_id, "knowledge", int(record_id), note=text[:200])
        # Отпечаток нужен только у первого кадра записи: окно и сцена те же,
        # а каждый новый кадр считается заново только ради смены сцены.
        if vector:
            vectors.save(conn, image_id, vector)
            _link_similar(conn, image_id, vector)
    # Кадр может быть чьим-то знакомым: авто-привязка сама доложит его в
    # опоры образа. Раньше это происходило только с присланными картинками,
    # а кадры слежения в образы не попадали.
    try:
        current = vectors.get(conn, image_id)
        if current:
            profiles.auto_assign(
                conn, image_id, current, palette_values=palette.get(conn, image_id)
            )
    except Exception as exc:  # noqa: BLE001 - авто-привязка не обязательна
        log.info("Авто-привязка кадра #%s не вышла: %s", image_id, exc)
    return {"id": image_id, "path": str(path), "description": text}


CLIP_THRESHOLD_KV = "clip:similar_threshold"
CLIP_CHARACTER_KV = "clip:character_threshold"


def get_similar_threshold(conn: sqlite3.Connection) -> float:
    """Порог «тот же кадр»: runtime-значение из kv, иначе из конфига.

    Можно менять из панели настроек без перезапуска сервиса.
    """
    val = get_kv(conn, CLIP_THRESHOLD_KV)
    if val is not None:
        try:
            return max(0.0, min(1.0, float(val)))
        except ValueError:
            pass
    from ..config import load_memory

    return float(getattr(load_memory(), "image_similar_threshold", 0.9))


def set_similar_threshold(conn: sqlite3.Connection, value: float) -> None:
    """Сохранить порог «тот же кадр» в kv (держатся между перезапусками)."""
    set_kv(
        conn, CLIP_THRESHOLD_KV, str(max(0.0, min(1.0, float(value))))
    )


def get_character_threshold(conn: sqlite3.Connection) -> float:
    """Порог «тот же образ»: когда разные арты считаются одним персонажем.

    Строгий порог «тот же кадр» для этого не годится: два арта одного
    персонажа дают по CLIP 0.60–0.81, а тот же кадр после сжатия — 0.96+.
    """
    val = get_kv(conn, CLIP_CHARACTER_KV)
    if val is not None:
        try:
            return max(0.0, min(1.0, float(val)))
        except ValueError:
            pass
    from ..config import load_memory

    return float(getattr(load_memory(), "image_character_threshold", 0.62))


def set_character_threshold(conn: sqlite3.Connection, value: float) -> None:
    """Сохранить порог «тот же образ» в kv."""
    set_kv(conn, CLIP_CHARACTER_KV, str(max(0.0, min(1.0, float(value)))))


def _similar_threshold(conn: sqlite3.Connection) -> float:
    return get_similar_threshold(conn)


def _character_threshold(conn: sqlite3.Connection) -> float:
    return get_character_threshold(conn)


def _relation(score: float, frame_threshold: float) -> str:
    """Что это за совпадение: тот же кадр или тот же образ.

    Разница видна невооружённым глазом: у одного кадра меняется только
    сжатие, у образа — поза, ракурс и художник.
    """
    return "тот же кадр" if score >= frame_threshold else "тот же образ"


# --- pHash / dHash: быстрая предфильтрация перед CLIP ----------------------


def _image_to_gray_8x8(data: bytes) -> list[int] | None:
    """Уменьшить картинку до 8x8 grayscale (для pHash)."""
    try:
        import io

        from PIL import Image

        with Image.open(io.BytesIO(data)) as img:
            small = img.convert("L").resize((8, 8))
            return list(small.getdata())
    except Exception:  # noqa: BLE001 - битая картинка просто не читается
        return None


def phash(data: bytes) -> str | None:
    """pHash картинки: 64-битная строка (шестнадцатерично).

    Картинка уменьшается до 8x8 grayscale, вычисляется среднее значение,
    каждый пиксель кодируется битом: 1 — выше среднего, 0 — ниже.
    """
    pixels = _image_to_gray_8x8(data)
    if pixels is None:
        return None
    mean = sum(pixels) / len(pixels)
    bits = 0
    for i, pixel in enumerate(pixels):
        if pixel > mean:
            bits |= 1 << i
    return f"{bits:016x}"


def dhash(data: bytes) -> str | None:
    """dHash картинки: 64-битная строка (шестнадцатерично).

    Картинка уменьшается до 9x8 grayscale, соседние пиксели сравниваются
    по горизонтали: 1 — левый ярче правого, 0 — иначе.
    """
    try:
        import io

        from PIL import Image

        with Image.open(io.BytesIO(data)) as img:
            small = img.convert("L").resize((9, 8))
            pixels = list(small.getdata())
    except Exception:  # noqa: BLE001 - битая картинка просто не читается
        return None
    bits = 0
    for row in range(8):
        for col in range(8):
            left = pixels[row * 9 + col]
            right = pixels[row * 9 + col + 1]
            if left > right:
                bits |= 1 << (row * 8 + col)
    return f"{bits:016x}"


def hamming_distance(hash_a: str, hash_b: str) -> int:
    """Расстояние Хэмминга между двумя хэшами (шестнадцатеричные строки)."""
    try:
        a = int(hash_a, 16)
        b = int(hash_b, 16)
    except (ValueError, TypeError):
        return 64
    return bin(a ^ b).count("1")


def phash_similar(hash_a: str, hash_b: str, max_distance: int = 5) -> bool:
    """Две картинки похожи по pHash, если расстояние Хэмминга <= max_distance."""
    return hamming_distance(hash_a, hash_b) <= max_distance


def _payload(data: bytes, path: str) -> bytes:
    return bytes(data) if data else _read_bytes(path)


def _remember_vector(
    conn: sqlite3.Connection, image_id: int, payload: bytes
) -> list[float] | None:
    """Отпечаток картинки — если CLIP есть; если нет, память живёт на словах."""
    if not payload or not image_id:
        return None
    try:
        return vectors.embed_file(conn, int(image_id), payload)
    except Exception as exc:  # noqa: BLE001 - отпечаток не важнее самой картинки
        log.info("Отпечаток для картинки #%s не посчитался: %s", image_id, exc)
        return None


def _remember_palette(
    conn: sqlite3.Connection, image_id: int, payload: bytes
) -> list[float] | None:
    """Цветовая гамма картинки.

    Считается всегда, даже когда CLIP выключен: палитра — второй признак
    образа, и для локаций и стилей она обязательна.
    """
    if not payload or not image_id:
        return None
    try:
        values = palette.histogram(payload)
    except Exception as exc:  # noqa: BLE001 - палитра не важнее самой картинки
        log.info("Палитра для картинки #%s не посчиталась: %s", image_id, exc)
        return None
    if not values:
        return None
    try:
        palette.save(conn, int(image_id), values)
    except Exception as exc:  # noqa: BLE001 - без палитры память живёт и дальше
        log.info("Палитра для картинки #%s не сохранилась: %s", image_id, exc)
        return None
    return values


def _link_similar(conn: sqlite3.Connection, image_id: int, vector: list[float]) -> None:
    """Отметить, на что это похоже: «я такое уже видела».

    Связь идёт от новой картинки к старой: так видно, что образ повторился, а
    старая запись не обрастает десятком обратных ссылок.
    """
    frame_threshold = _similar_threshold(conn)
    matches = vectors.nearest(
        conn,
        vector,
        limit=2,
        exclude=int(image_id),
        min_score=_character_threshold(conn),
    )
    for match in matches:
        relation = _relation(float(match["score"]), frame_threshold)
        link_image(
            conn,
            int(image_id),
            "similar",
            int(match["id"]),
            note=f"{relation}: #{match['id']} ({match['score']:.2f})",
        )


def similar_images(
    conn: sqlite3.Connection,
    image_id: int,
    *,
    limit: int = 3,
    min_score: float = 0.0,
) -> list[dict[str, Any]]:
    """На что похожа эта картинка: ближайшие по смыслу, а не по словам.

    По умолчанию ищется «тот же образ» — разные арты одного персонажа.
    В каждой находке про relation: «тот же кадр» (то же фото, сжатое или
    обрезанное) или «тот же образ» (персонаж тот же, картинка другая).
    """
    vector = vectors.get(conn, int(image_id))
    if not vector:
        return []
    frame_threshold = _similar_threshold(conn)
    matches = vectors.nearest(
        conn,
        vector,
        limit=int(limit),
        exclude=int(image_id),
        min_score=float(min_score) if min_score else _character_threshold(conn),
    )
    for match in matches:
        match["relation"] = _relation(float(match["score"]), frame_threshold)
    return matches


def embed_missing_images(conn: sqlite3.Connection, *, limit: int = 10) -> int:
    """Досчитать отпечатки у старых картинок: они появились до CLIP.

    Возвращает, сколько получилось. Медленно и понемногу — это фоновая работа,
    а не то, ради чего стоит задерживать ответ.
    """
    done = 0
    for row in vectors.missing(conn, limit=int(limit)):
        payload = _read_bytes(str(row.get("path") or ""))
        if not payload:
            continue
        if _remember_vector(conn, int(row["id"]), payload):
            done += 1
    return done


def remember_missing_palettes(conn: sqlite3.Connection, *, limit: int = 10) -> int:
    """Досчитать палитры у старых картинок: они появились до палитры.

    Возвращает, сколько получилось. Как и отпечатки, это фоновая работа.
    """
    done = 0
    for row in palette.missing(conn, limit=int(limit)):
        payload = _read_bytes(str(row.get("path") or ""))
        if not payload:
            continue
        if _remember_palette(conn, int(row["id"]), payload):
            done += 1
    return done


@dataclass
class PicturePlan:
    """Картинка, разобранная заранее — до записи в базу.

    Отпечаток CLIP и палитра считаются отдельным шагом (``fill_fingerprints``):
    это единственное дорогое место во всей операции, и держать ради него
    запись базы нельзя.
    """

    path: str
    payload: bytes
    filename: str
    description: str
    digest: str
    size: int
    mime: str
    phash: str
    weak: bool
    importance: float
    tags: list[str] = field(default_factory=list)
    known: bool = False
    vector: list[float] | None = None
    palette: list[float] | None = None


def plan_pictures(
    conn: sqlite3.Connection,
    pictures: list[dict[str, Any]],
    *,
    importance: float = DEFAULT_IMPORTANCE,
) -> list[PicturePlan]:
    """Разобрать присланные картинки — без единой записи в базу.

    Здесь только дешёвые вычисления и чтение: отпечаток файла, pHash, вид
    картинки и проверка «видели ли мы её раньше». Дорогие отпечатки CLIP
    считаются после — этот шаг можно унести в отдельный поток.
    """
    plans: list[PicturePlan] = []
    base = max(0.0, min(1.0, float(importance)))
    for item in pictures or []:
        if not isinstance(item, dict):
            continue
        path = str(item.get("path") or "").strip()
        data = bytes(item.get("data") or b"")
        if not path and not data:
            continue
        description = str(item.get("description") or "").strip()
        if not description:
            description = description_from_note(str(item.get("note") or ""))
        filename = str(
            item.get("label") or item.get("filename") or Path(path).name or "картинка"
        )
        digest = _digest(data, path)
        if not digest:
            continue
        payload = data or _read_bytes(path)
        mime = str(item.get("mime") or "").strip()
        if not mime:
            from ..channels.attachments import sniff_image_kind

            mime = sniff_image_kind(payload) or ""
        # «Не разглядела» — это не полноценное воспоминание: важность ниже,
        # но путь и факт показа остаются, чтобы картинку можно было открыть.
        weak = (
            not description
            or "не разглядела" in description
            or "не получилось" in description
        )
        initial = min(base, 0.35) if weak else base
        phash_val = phash(payload) if payload else ""
        if phash_val is None:
            phash_val = ""
        known = (
            conn.execute(
                "SELECT 1 FROM attachments WHERE sha256 = ? LIMIT 1", (digest,)
            ).fetchone()
            is not None
        )
        plans.append(
            PicturePlan(
                path=path,
                payload=payload,
                filename=filename,
                description=description,
                digest=digest,
                size=_file_size(data, path),
                mime=mime,
                phash=phash_val,
                weak=weak,
                importance=initial,
                tags=tags_from_description(f"{description} {filename}"),
                known=known,
            )
        )
    return plans


def fill_fingerprints(plans: list[PicturePlan]) -> None:
    """Посчитать палитру и отпечаток CLIP — самая дорогая часть операции.

    Ни базы, ни файлов здесь нет: только вычисления. Поэтому шаг можно
    выполнить в отдельном потоке и не держать запись базы.

    CLIP считается только для новых картинок: у повтора отпечаток уже есть,
    а считать его снова — значит платить временем за то же самое.
    """
    for plan in plans:
        if not plan.payload:
            continue
        try:
            values = palette.histogram(plan.payload)
        except Exception as exc:  # noqa: BLE001 - палитра не важнее картинки
            log.info("Палитра не посчиталась: %s", exc)
            values = None
        plan.palette = values
        if plan.known:
            continue
        try:
            plan.vector = clip.embed_image(plan.payload)
        except Exception as exc:  # noqa: BLE001 - отпечаток не важнее картинки
            log.info("Отпечаток не посчитался: %s", exc)
            plan.vector = None


def store_pictures(
    conn: sqlite3.Connection,
    plans: list[PicturePlan],
    *,
    source: str = "",
    channel: str = "",
    chat_id: str = "",
    message_id: int | None = None,
) -> list[dict[str, Any]]:
    """Записать разобранные картинки в память.

    Вызывается внутри транзакции: записи, связи и отпечатки должны
    появиться вместе или не появиться вовсе.
    """
    out: list[dict[str, Any]] = []
    for plan in plans:
        existing = conn.execute(
            "SELECT id, importance, seen_count, path, description, tags, phash FROM attachments "
            "WHERE sha256 = ? ORDER BY id DESC LIMIT 1",
            (plan.digest,),
        ).fetchone()
        if existing is not None:
            seen = int(existing["seen_count"] or 1) + 1
            # Повтор — слабое подкрепление. Он не воскрешает специально
            # забытую картинку, но и не даёт важной угаснуть от одного показа.
            old_importance = float(existing["importance"] or plan.importance)
            new_importance = min(1.0, max(old_importance, old_importance + 0.02))
            old_description = str(existing["description"] or "").strip()
            new_description = (
                plan.description
                if len(plan.description) > len(old_description)
                else old_description
            )
            merged_tags = _merge_tags(existing["tags"], plan.tags)
            conn.execute(
                "UPDATE attachments SET seen_count = ?, last_seen_ts = datetime('now'), "
                "message_id = COALESCE(?, message_id), "
                "path = CASE WHEN path = '' THEN ? ELSE path END, "
                "description = ?, tags = ?, importance = ? WHERE id = ?",
                (
                    seen,
                    message_id if message_id is not None else None,
                    plan.path,
                    new_description,
                    json.dumps(merged_tags, ensure_ascii=False),
                    new_importance,
                    int(existing["id"]),
                ),
            )
            image_id = int(existing["id"])
            result = {
                "id": image_id,
                "description": new_description,
                "tags": merged_tags,
                "importance": new_importance,
                "seen_count": seen,
                "path": str(existing["path"] or plan.path),
                "weak": plan.weak,
            }
        else:
            cur = conn.execute(
                "INSERT INTO attachments(ts, path, filename, mime, sha256, size, "
                "description, tags, source, channel, chat_id, message_id, importance, "
                "phash, last_seen_ts) "
                "VALUES (datetime('now'), ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))",
                (
                    plan.path,
                    plan.filename,
                    plan.mime,
                    plan.digest,
                    plan.size,
                    plan.description,
                    json.dumps(plan.tags, ensure_ascii=False),
                    str(source or channel or ""),
                    str(channel or ""),
                    str(chat_id or ""),
                    message_id,
                    plan.importance,
                    plan.phash,
                ),
            )
            image_id = int(cur.lastrowid or 0)
            result = {
                "id": image_id,
                "description": plan.description,
                "tags": plan.tags,
                "importance": plan.importance,
                "seen_count": 1,
                "path": plan.path,
                "weak": plan.weak,
            }
        if not image_id:
            continue
        if message_id is not None:
            link_image(conn, image_id, "message", int(message_id))
        # Отпечаток — только у новой картинки: у повтора он уже есть, а
        # считать его снова значит платить временем за то же самое.
        if existing is None:
            if plan.vector:
                vectors.save(conn, image_id, plan.vector)
            if plan.palette:
                palette.save(conn, image_id, plan.palette)
            if plan.vector:
                _link_similar(conn, image_id, plan.vector)
                # Картинка может быть частью образа сама: узнать её и положить
                # в опоры дешевле, чем просить об этом модель.
                profiles.auto_assign(
                    conn, image_id, plan.vector, palette_values=plan.palette
                )
        else:
            # Повтор: отпечаток уже есть, но образ мог появиться позже —
            # тогда картинка сама в него вернётся.
            vector = vectors.get(conn, image_id)
            if vector:
                values = palette.get(conn, image_id)
                if values is None and plan.palette:
                    palette.save(conn, image_id, plan.palette)
                    values = plan.palette
                profiles.auto_assign(
                    conn, image_id, vector, palette_values=values
                )
        out.append(result)
    return out


def remember_pictures(
    conn: sqlite3.Connection,
    pictures: list[dict[str, Any]],
    *,
    source: str = "",
    channel: str = "",
    chat_id: str = "",
    message_id: int | None = None,
    importance: float = DEFAULT_IMPORTANCE,
) -> list[dict[str, Any]]:
    """Запомнить картинки хода. Возвращает записи с текущим ``seen_count``.

    Повтор узнаётся по sha256: файл мог быть сохранён под другим именем, но
    это та же картинка. Повтор не создаёт вторую запись, а подкрепляет старую.

    Отпечатки считаются до транзакции: CLIP работает в отдельном процессе и
    может занять секунды, а транзакция держит запись всей базы.
    """
    plans = plan_pictures(conn, pictures, importance=importance)
    fill_fingerprints(plans)
    with transaction(conn):
        return store_pictures(
            conn,
            plans,
            source=source,
            channel=channel,
            chat_id=chat_id,
            message_id=message_id,
        )


def link_recent_images_to_facts(
    conn: sqlite3.Connection,
    *,
    channel: str,
    chat_id: str,
    fact_ids: list[int],
    limit: int = 4,
) -> int:
    """Связать свежие факты с недавними картинками беседы.

    Точную привязку «этот факт родился из этой картинки» модель не отдаёт,
    поэтому связываем с последними картинками разговора: для памяти важнее,
    что связь есть и её можно показать, чем идеальная точность.
    """
    if not fact_ids:
        return 0
    rows = conn.execute(
        "SELECT id FROM attachments WHERE channel = ? AND chat_id = ? "
        "ORDER BY id DESC LIMIT ?",
        (str(channel or ""), str(chat_id or ""), int(limit)),
    ).fetchall()
    for image in rows:
        for fact_id in fact_ids:
            link_image(conn, int(image["id"]), "fact", int(fact_id))
    return len(rows) * len(fact_ids)


def image_fragment(row: Any, score: float = 0.5) -> MemoryFragment:
    """Фрагмент памяти для промпта: описание, теги и путь к файлу."""
    data = dict(row)
    description = str(data.get("description") or "").strip() or "без описания"
    tags = parse_tags(data.get("tags"))
    pinned = bool(data.get("pinned"))
    parts = [f"[картинка #{data.get('id')}" + (" 📌" if pinned else "") + f": {description[:500]}]"]
    if tags:
        parts.append("теги: " + ", ".join(tags[:8]))
    seen = int(data.get("seen_count") or 1)
    if seen > 1:
        parts.append(f"показана {seen} раз")
    path = str(data.get("path") or "").strip()
    if path:
        parts.append(f"файл: {path}")
    return MemoryFragment(
        kind=IMAGE_KIND,
        text="; ".join(parts),
        score=float(score),
        ts=str(data.get("last_seen_ts") or data.get("ts") or ""),
        source_id=data.get("id"),
    )


def list_images(
    conn: sqlite3.Connection,
    query: str = "",
    *,
    limit: int = 60,
    min_importance: float = 0.0,
) -> list[dict[str, Any]]:
    """Картинки в памяти: для панели и для инструмента recall."""
    sql = "SELECT * FROM attachments WHERE importance >= ?"
    params: list[Any] = [float(min_importance)]
    query = (query or "").strip()
    if query:
        like = f"%{query[:80]}%"
        sql += " AND (description LIKE ? OR tags LIKE ? OR filename LIKE ?)"
        params += [like, like, like]
    sql += " ORDER BY pinned DESC, importance DESC, last_seen_ts DESC, id DESC LIMIT ?"
    params.append(int(limit))
    rows = conn.execute(sql, params).fetchall()
    result: list[dict[str, Any]] = []
    for row in rows:
        data = dict(row)
        data["tags"] = parse_tags(data.get("tags"))
        data["tier"] = "pinned" if data.get("pinned") else ""
        data["seen"] = f"видел(а) {int(data.get('seen_count') or 1)} раз"
        # Файл на месте или нет: панель показывает «нет файла», а не битую
        # картинку, если файл куда-то делся.
        data["exists"] = file_on_disk(str(data.get("path") or ""))
        data["links"] = [
            dict(link)
            for link in conn.execute(
                "SELECT kind, target_id, note, ts FROM image_links "
                "WHERE image_id = ? ORDER BY id DESC LIMIT 20",
                (int(data["id"]),),
            ).fetchall()
        ]
        result.append(data)
    return result


def search_images(
    conn: sqlite3.Connection,
    terms: list[str],
    *,
    limit: int = 3,
    min_importance: float = 0.15,
) -> list[dict[str, Any]]:
    if not terms:
        return []
    where = " OR ".join(["(description LIKE ? OR tags LIKE ? OR filename LIKE ?)"] * len(terms))
    params: list[Any] = [float(min_importance)]
    for term in terms:
        like = f"%{term}%"
        params += [like, like, like]
    params.append(int(limit))
    rows = conn.execute(
        f"SELECT * FROM attachments WHERE importance >= ? AND ({where}) "
        "ORDER BY pinned DESC, importance DESC, last_seen_ts DESC LIMIT ?",
        params,
    ).fetchall()
    return [dict(row) for row in rows]


def always_images(
    conn: sqlite3.Connection, threshold: float, limit: int = 2
) -> list[dict[str, Any]]:
    rows = conn.execute(
        "SELECT * FROM attachments WHERE pinned = 1 OR importance >= ? "
        "ORDER BY pinned DESC, importance DESC, last_seen_ts DESC LIMIT ?",
        (float(threshold), int(limit)),
    ).fetchall()
    return [dict(row) for row in rows]


def set_image_importance(
    conn: sqlite3.Connection,
    image_id: int,
    *,
    importance: float | None = None,
    pinned: bool | None = None,
) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM attachments WHERE id = ?", (int(image_id),)).fetchone()
    if row is None:
        return None
    updates: list[str] = []
    params: list[Any] = []
    if importance is not None:
        updates.append("importance = ?")
        params.append(max(0.0, min(1.0, float(importance))))
    if pinned is not None:
        updates.append("pinned = ?")
        params.append(int(bool(pinned)))
    if updates:
        params.append(int(image_id))
        conn.execute(f"UPDATE attachments SET {', '.join(updates)} WHERE id = ?", params)
    fresh = conn.execute("SELECT * FROM attachments WHERE id = ?", (int(image_id),)).fetchone()
    return dict(fresh) if fresh is not None else None


def _move_to_trash(path: str, trash_dir: str) -> bool:
    """Убрать файл из рабочей папки, не выходя за её пределы.

    True — файл убран. False — он остался на месте: его нет, он лежит вне
    папки вложений или перенос не удался.
    """
    if not path:
        return False
    target = absolute_path(path)
    try:
        target = target.resolve()
        root = absolute_path(ATTACHMENT_DIR).resolve()
    except OSError:
        return False
    if root not in target.parents or not target.exists():
        return False
    try:
        folder = absolute_path(trash_dir)
        folder.mkdir(parents=True, exist_ok=True)
        dest = folder / target.name
        index = 1
        while dest.exists():
            dest = folder / f"{target.stem}_{index}{target.suffix}"
            index += 1
        shutil.move(str(target), str(dest))
    except OSError as exc:
        log.info("Картинку не убрала в мусорку: %s", exc)
        return False
    return True


def forget_image(conn: sqlite3.Connection, image_id: int, trash_dir: str) -> bool:
    """Забыть картинку: сначала запись, потом файл.

    Обратный порядок оставлял после сбоя строку, указывающую на уже
    удалённый файл. Поэтому запись убирают целиком (вместе со связями), и
    только потом отправляют файл в мусорку. Если файл перенести не удалось,
    он остаётся сиротой — заберёт ночная сверка.
    """
    row = conn.execute("SELECT id, path FROM attachments WHERE id = ?", (int(image_id),)).fetchone()
    if row is None:
        return False
    with transaction(conn):
        conn.execute("DELETE FROM attachments WHERE id = ?", (int(image_id),))
    _move_to_trash(str(row["path"] or ""), trash_dir)
    return True


def decay_images(
    conn: sqlite3.Connection,
    *,
    factor: float,
    unforgettable: float,
    forget: float,
    trash_dir: str,
) -> int:
    """Ночное затухание картинок. Возвращает, сколько ушло в мусорку.

    Незабываемые и закреплённые не тускнеют. Остальные медленно сползают;
    ниже порога забывания запись и файл уходят в мусорку, но не стираются
    молча из истории чата.
    """
    with transaction(conn):
        conn.execute(
            "UPDATE attachments SET importance = ROUND(importance * ?, 3) "
            "WHERE pinned = 0 AND importance < ?",
            (float(factor), float(unforgettable)),
        )
        rows = conn.execute(
            "SELECT id, path FROM attachments WHERE pinned = 0 AND importance < ?",
            (float(forget),),
        ).fetchall()
        for row in rows:
            conn.execute("DELETE FROM attachments WHERE id = ?", (int(row["id"]),))
    # Файлы — после commit: оборванная уборка не должна оставить запись,
    # указывающую на уже нетронутый или уже исчезнувший файл.
    for row in rows:
        _move_to_trash(str(row["path"] or ""), trash_dir)
    return len(rows)


def reconcile_attachments(
    conn: sqlite3.Connection,
    trash_dir: str,
    *,
    grace_minutes: float = 60.0,
    max_orphans: int = 25,
) -> dict[str, int]:
    """Сверить файлы на диске с записями в базе.

    Файл без записи — сирота: он занимает место, но память о нём ничего не
    знает (так бывает, когда запись откатилась, а файл уже сохранили).
    Запись без файла — битая ссылка: картинку не открыть, и досчёт
    отпечатков бьётся об неё снова и снова.

    Уборка опасна тем, что файлы уезжают, а строки в базе остаются: картинки
    перестают открываться. Поэтому здесь два предохранителя. Первый: если база
    не знает ни одного файла, значит, это не та база, в которой живут картинки
    (чужой прогон, пустая копия), и трогать папку нельзя. Второй: за один
    проход уносится не больше max_orphans файлов — массовая потеря не
    «уборка», а беда, и о ней лучше написать в лог, чем сделать молча.

    Возвращает: сколько сирот убрали, сколько битых ссылок нашли и сколько
    проходов пропустили из-за предохранителей.
    """
    known = _known_attachment_paths(conn)
    if not known:
        # База ничего не знает о картинках: файлы ей не принадлежат, а унести
        # их всё равно можно. Так тестовый прогон однажды унёс весь архив.
        log.warning("Сверка картинок пропущена: база не знает ни одного файла")
        return {"orphans": 0, "missing": 0, "skipped": 1}
    candidates = _orphan_candidates(known, float(grace_minutes))
    orphans = 0
    skipped = 0
    if len(candidates) > int(max_orphans):
        log.warning(
            "Сверка картинок пропущена: сирот %d больше, чем можно унести за раз (%d)",
            len(candidates),
            int(max_orphans),
        )
        skipped = 1
    else:
        for item in candidates:
            if _move_to_trash(str(item), trash_dir):
                orphans += 1
                # Без записи в логе не видно, куда делись файлы: уборка
                # обязана оставлять след.
                log.info("Сирота убрана в мусорку: %s", item.name)
    missing = _count_missing_files(conn)
    return {"orphans": orphans, "missing": missing, "skipped": skipped}


def _known_attachment_paths(conn: sqlite3.Connection) -> set[str]:
    """Пути файлов, о которых база знает (в нижнем регистре, как на диске)."""
    known: set[str] = set()
    for row in conn.execute("SELECT path FROM attachments WHERE path != ''").fetchall():
        try:
            known.add(str(absolute_path(str(row["path"])).resolve()).lower())
        except OSError:
            continue
    return known


def _orphan_candidates(known: set[str], grace_minutes: float) -> list[Path]:
    """Файлы в папке вложений, которых нет в базе и которые уже не свежие."""
    candidates: list[Path] = []
    root = absolute_path(ATTACHMENT_DIR)
    if not root.is_dir():
        return candidates
    now = time.time()
    for item in sorted(root.iterdir()):
        if not item.is_file():
            continue
        try:
            resolved = str(item.resolve()).lower()
            age_minutes = (now - item.stat().st_mtime) / 60.0
        except OSError:
            continue
        if resolved in known:
            continue
        # Свежий файл мог ещё не попасть в базу: не спешим.
        if age_minutes < float(grace_minutes):
            continue
        candidates.append(item)
    return candidates


def _count_missing_files(conn: sqlite3.Connection) -> int:
    """Сколько записей ссылается на файл, которого уже нет."""
    missing = 0
    for row in conn.execute("SELECT id, path FROM attachments WHERE path != ''").fetchall():
        if not absolute_path(str(row["path"])).exists():
            missing += 1
    return missing


def prune_dangling_links(conn: sqlite3.Connection) -> int:
    """Убрать связи картинок на то, чего больше нет.

    Связи живут своей таблицей, и удаление факта или записи знаний не
    трогало их: со временем в таблице копились ссылки в никуда.
    """
    removed = 0
    cur = conn.execute(
        "DELETE FROM image_links WHERE kind = 'fact' AND target_id IS NOT NULL "
        "AND target_id NOT IN (SELECT id FROM facts)"
    )
    removed += int(cur.rowcount or 0)
    cur = conn.execute(
        "DELETE FROM image_links WHERE kind = 'knowledge' AND target_id IS NOT NULL "
        "AND target_id NOT IN (SELECT id FROM knowledge)"
    )
    removed += int(cur.rowcount or 0)
    cur = conn.execute(
        "DELETE FROM image_links WHERE kind = 'project' AND target_id IS NOT NULL "
        "AND target_id NOT IN (SELECT id FROM projects)"
    )
    removed += int(cur.rowcount or 0)
    cur = conn.execute(
        "DELETE FROM image_links WHERE kind = 'profile' AND target_id IS NOT NULL "
        "AND target_id NOT IN (SELECT id FROM character_profiles)"
    )
    removed += int(cur.rowcount or 0)
    return removed


def apply_image_emotion(
    appraisal: Any,
    images: list[dict[str, Any]],
    *,
    attenuation: float = 0.55,
) -> Any:
    """Картинка может задеть сильнее слов. Повторная — слабее.

    Это не подмена оценки модели, а добавка к ней: если модель уже назвала
    сильное чувство, её метка сохраняется. Если она промолчала, картинка
    говорит за себя.
    """
    if not images:
        return appraisal
    strongest: tuple[float, str, tuple[float, float, float], str] | None = None
    for image in images:
        text = " ".join(
            [
                str(image.get("description") or ""),
                " ".join(parse_tags(image.get("tags"))),
            ]
        ).lower()
        if any(marker in text for marker in _SEXUAL_MARKERS):
            candidate = (
                0.42,
                "смущение",
                (0.12, 0.28, -0.08),
                "на картинке слишком личное",
            )
        elif any(marker in text for marker in _SCARY_MARKERS):
            candidate = (
                0.36,
                "тревога",
                (-0.16, 0.18, -0.10),
                "на картинке что-то тяжёлое",
            )
        elif any(marker in text for marker in _CUTE_MARKERS):
            candidate = (
                0.26,
                "тепло",
                (0.20, 0.04, 0.04),
                "на картинке что-то милое",
            )
        else:
            continue
        if strongest is None or candidate[0] > strongest[0]:
            strongest = candidate
    if strongest is None:
        return appraisal

    significance, label, deltas, reason = strongest
    seen = max(int(image.get("seen_count") or 1) for image in images)
    repeat = max(0.15, 1.0 / (1.0 + float(attenuation) * max(0, seen - 1)))
    significance *= repeat
    deltas = tuple(value * repeat for value in deltas)
    appraisal.deltas = tuple(
        current + extra for current, extra in zip(appraisal.deltas, deltas, strict=False)
    )
    if significance > float(appraisal.significance or 0.0):
        appraisal.significance = significance
        appraisal.label = label
        appraisal.reason = reason
        if not appraisal.rumination and significance >= 0.35:
            appraisal.rumination = reason
    return appraisal


__all__ = [
    "IMAGE_KIND",
    "always_images",
    "apply_image_emotion",
    "decay_images",
    "description_from_note",
    "embed_missing_images",
    "file_on_disk",
    "remember_missing_palettes",
    "forget_image",
    "get_character_threshold",
    "get_similar_threshold",
    "image_fragment",
    "link_image",
    "link_recent_images_to_facts",
    "list_images",
    "parse_tags",
    "record_images",
    "remember_pictures",
    "remember_record_frame",
    "search_images",
    "set_character_threshold",
    "set_image_importance",
    "set_similar_threshold",
    "similar_images",
    "tags_from_description",
]
