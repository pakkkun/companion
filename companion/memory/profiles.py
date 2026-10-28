"""Образ: набор опорных картинок, по которым она узнаёт этот вид снова.

Образ — не только персонаж. Это может быть локация, постройка, стиль, предмет,
и даже безымянный образ: увидела аниме-девушку, решила, что это важно, и
запомнила; имя узнала через месяц. Признаки образа зависят от его вида.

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

**Локация, стиль, предмет** (``place``, ``style``, ``thing``) — смысл кадра
плюс цветовая гамма. CLIP для таких видов один не работает: две фотографии
одной улицы с разных ракурсов он считает разными, а две разные улицы в одном
городе — похожими. Палитра ведёт себя наоборот: у персонажа она меняется
(позы, костюмы, свет), а у места — устойчива.

Замер палитры (гистограмма HSV 12x3x3, сравнение — пересечение гистограмм):
персонаж (13 артов против 12 чужих) — свои пары 0.07–0.90, пересечение с
чужими до 0.92, перекрытие полное, палитра бесполезна; сцены (лес, пустыня,
ночной город, закат, снег) — свои 0.95–1.00, чужие 0.001.

Замер совместного правила на шести синтетических местах (24 своих и 120 чужих
кадров): CLIP >= 0.92 и палитра >= 0.40 — свои 24/24, чужие 0/120; на 25
настоящих фотографиях (каждая — отдельное «место») чужих принято 0/600.
Настоящих локаций в выборке не было, пороги взяты с синтетики, поэтому они
строгие: лучше промолчать, чем приписать чужую улицу.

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
from pathlib import Path
from typing import Any

from . import palette, vectors

log = logging.getLogger(__name__)

# Виды образа. Вид решает, по каким признакам образ узнаётся:
#   person — смысл кадра (CLIP): тот же персонаж;
#   place  — смысл кадра и цветовая гамма: тот же дом, та же улица;
#   style  — смысл кадра и гамма: та же манера рисунка;
#   thing  — смысл кадра и гамма: тот же предмет или вид вещей.
KINDS = ("person", "place", "style", "thing")
KIND_NAMES = {
    "person": "персонаж",
    "place": "локация",
    "style": "стиль",
    "thing": "предмет",
}
# Виды, где цветовая гамма обязательна: у персонажа она бесполезна
# (замер: перекрытие с чужими картинками полное).
PALETTE_KINDS = {"place", "style", "thing"}
# Слова, которыми образ называют вслух: модель может сказать «локация»
# или «персонаж», а в базе лежит английский вид.
KIND_ALIASES = {
    "person": "person",
    "персонаж": "person",
    "персонажи": "person",
    "character": "person",
    "люди": "person",
    "persona": "person",
    "place": "place",
    "локация": "place",
    "локации": "place",
    "место": "place",
    "места": "place",
    "location": "place",
    "постройка": "place",
    "building": "place",
    "style": "style",
    "стиль": "style",
    "стилистика": "style",
    "манера": "style",
    "thing": "thing",
    "предмет": "thing",
    "предметы": "thing",
    "вещь": "thing",
    "вещи": "thing",
    "object": "thing",
}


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


def _auto_thresholds() -> tuple[bool, float, float]:
    """(добавлять ли сама, минимальная близость, минимальный запас).

    Автодобавление строже проверки: картинка должна не просто быть похожей,
    но и явно ближе к образу, чем ко всему остальному. Замер в живом протоколе
    (300+ проверок): score >= 0.80 и gap >= 0 дали 0 ложных добавлений.
    """
    from ..config import load_memory

    cfg = load_memory()
    return (
        bool(cfg.image_profile_auto_add),
        float(cfg.image_profile_auto_add_min_score),
        float(cfg.image_profile_auto_add_margin),
    )


def _place_thresholds() -> tuple[float, float, float]:
    """(порог CLIP, порог палитры, запас) для видов, где нужна цветовая гамма.

    Замер на шести синтетических местах (24 своих и 120 чужих кадров):
    CLIP >= 0.92 и палитра >= 0.40 — свои 24/24, чужие 0/120.
    """
    from ..config import load_memory

    cfg = load_memory()
    return (
        float(cfg.image_profile_place_clip_min),
        float(cfg.image_profile_place_palette_min),
        float(cfg.image_profile_place_margin),
    )


def _normalize_kind(kind: str) -> str:
    """Вид образа по-русски или по-английски. Пусто — персонаж."""
    text = str(kind or "").strip().lower()
    if not text:
        return "person"
    return KIND_ALIASES.get(text, "")


def display_name(name: str | None, profile_id: int) -> str:
    """Как показывать образ: имя, а у безымянного — номер."""
    clean = str(name or "").strip()
    return clean or f"Безымянный образ #{int(profile_id)}"


# --- профили -----------------------------------------------------------------


def create_profile(
    conn: sqlite3.Connection,
    name: str,
    note: str = "",
    kind: str = "person",
) -> dict[str, Any]:
    """Создать образ.

    Имя необязательно: бывает, что образ замечен раньше, чем назван (увидела
    аниме-девушку, имя узнала через месяц). Безымянных образов может быть
    сколько угодно — имя приходит позже.

    Вид (``kind``) решает, по каким признакам образ узнаётся: персонаж — по
    смыслу кадра, локация, стиль и предмет — по смыслу и по цветовой гамме.
    """
    clean = str(name or "").strip()[:80]
    kind_key = _normalize_kind(kind)
    if not kind_key:
        return {
            "ok": False,
            "reason": f"неизвестный вид образа: {kind}. Виды: {', '.join(KINDS)}",
        }
    if clean:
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
        "INSERT INTO character_profiles(name, kind, note, ts, updated_at) "
        "VALUES (?, ?, ?, datetime('now'), datetime('now'))",
        (clean or None, kind_key, str(note or "").strip()[:400]),
    )
    profile_id = int(cur.lastrowid or 0)
    log.info(
        "Создан образ «%s» (#%s, вид: %s)",
        display_name(clean, profile_id),
        profile_id,
        kind_key,
    )
    return {
        "ok": True,
        "id": profile_id,
        "name": clean,
        "display_name": display_name(clean, profile_id),
        "kind": kind_key,
    }


def rename_profile(conn: sqlite3.Connection, profile_id: int, name: str) -> dict[str, Any]:
    """Дать образу имя — или имя пришло позже, или переименовали.

    Пустое имя снова делает образ безымянным: имя может и отмениться.
    """
    profile = get_profile(conn, profile_id)
    if profile is None:
        return {"ok": False, "reason": "образа с таким id нет"}
    clean = str(name or "").strip()[:80]
    if clean:
        existing = conn.execute(
            "SELECT id FROM character_profiles WHERE name = ? AND id != ?",
            (clean, int(profile_id)),
        ).fetchone()
        if existing is not None:
            return {
                "ok": False,
                "reason": "образ с таким именем уже есть",
                "id": int(existing["id"]),
            }
    conn.execute(
        "UPDATE character_profiles SET name = ?, updated_at = datetime('now') WHERE id = ?",
        (clean or None, int(profile_id)),
    )
    log.info(
        "Образ #%s теперь «%s»", int(profile_id), display_name(clean, int(profile_id))
    )
    return {
        "ok": True,
        "id": int(profile_id),
        "name": clean,
        "display_name": display_name(clean, int(profile_id)),
    }


def set_kind(conn: sqlite3.Connection, profile_id: int, kind: str) -> dict[str, Any]:
    """Сменить вид образа: например, оказалось, что это локация, а не персонаж."""
    if get_profile(conn, profile_id) is None:
        return {"ok": False, "reason": "образа с таким id нет"}
    kind_key = _normalize_kind(kind)
    if not kind_key:
        return {
            "ok": False,
            "reason": f"неизвестный вид образа: {kind}. Виды: {', '.join(KINDS)}",
        }
    conn.execute(
        "UPDATE character_profiles SET kind = ?, updated_at = datetime('now') WHERE id = ?",
        (kind_key, int(profile_id)),
    )
    log.info("У образа #%s теперь вид: %s", int(profile_id), kind_key)
    return {"ok": True, "id": int(profile_id), "kind": kind_key}


def update_profile(
    conn: sqlite3.Connection,
    profile_id: int,
    *,
    name: str | None = None,
    kind: str | None = None,
    note: str | None = None,
) -> dict[str, Any]:
    """Изменить образ: имя, вид, заметка. None — не трогать.

    Пустая строка в имени означает «сделать безымянным», а не «не менять».
    """
    if get_profile(conn, profile_id) is None:
        return {"ok": False, "reason": "образа с таким id нет"}
    if name is not None:
        result = rename_profile(conn, profile_id, name)
        if not result.get("ok"):
            return result
    if kind is not None:
        result = set_kind(conn, profile_id, kind)
        if not result.get("ok"):
            return result
    if note is not None:
        conn.execute(
            "UPDATE character_profiles SET note = ?, updated_at = datetime('now') WHERE id = ?",
            (str(note or "").strip()[:400], int(profile_id)),
        )
    profile = get_profile(conn, profile_id) or {}
    return {"ok": True, "id": int(profile_id), "profile": profile}


def delete_profile(conn: sqlite3.Connection, profile_id: int) -> bool:
    """Убрать образ вместе с его опорными картинками.

    Связи картинок с образом уходят тоже: без образа они не значат ничего
    и только занимают место в памяти.
    """
    conn.execute(
        "DELETE FROM image_links WHERE kind = 'profile' AND target_id = ?",
        (int(profile_id),),
    )
    cur = conn.execute(
        "DELETE FROM character_profiles WHERE id = ?", (int(profile_id),)
    )
    return bool(cur.rowcount)


def list_profiles(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Все образы с их опорами."""
    rows = conn.execute(
        "SELECT id, name, kind, note, ts, updated_at FROM character_profiles "
        "ORDER BY name IS NULL, name, id"
    ).fetchall()
    return [_profile_view(conn, row) for row in rows]


def _profile_view(conn: sqlite3.Connection, row: Any) -> dict[str, Any]:
    """Карточка образа: имя, вид, заметка, опоры и цветовая гамма."""
    profile_id = int(row["id"])
    name = str(row["name"] or "")
    kind = str(row["kind"] or "person")
    return {
        "id": profile_id,
        "name": name,
        "display_name": display_name(name, profile_id),
        "kind": kind,
        "kind_name": KIND_NAMES.get(kind, kind),
        "note": str(row["note"] or ""),
        "ts": str(row["ts"] or ""),
        "updated_at": str(row["updated_at"] or ""),
        "references": profile_references(conn, profile_id),
        "palette": profile_palette_description(conn, profile_id),
    }


def get_profile(conn: sqlite3.Connection, profile_id: int) -> dict[str, Any] | None:
    """Один образ с опорами."""
    row = conn.execute(
        "SELECT id, name, kind, note, ts, updated_at FROM character_profiles WHERE id = ?",
        (int(profile_id),),
    ).fetchone()
    if row is None:
        return None
    return _profile_view(conn, row)


# --- опорные картинки --------------------------------------------------------


def profile_references(conn: sqlite3.Connection, profile_id: int) -> list[dict[str, Any]]:
    """Опорные картинки образа."""
    rows = conn.execute(
        "SELECT r.image_id, r.ts, a.description, a.path, a.importance, a.sha256, "
        "(v.image_id IS NOT NULL) AS has_vector, "
        "(p.image_id IS NOT NULL) AS has_palette "
        "FROM character_profile_images r "
        "JOIN attachments a ON a.id = r.image_id "
        "LEFT JOIN image_vectors v ON v.image_id = r.image_id "
        "LEFT JOIN image_palettes p ON p.image_id = r.image_id "
        "WHERE r.profile_id = ? ORDER BY r.image_id",
        (int(profile_id),),
    ).fetchall()
    return [
        {
            "image_id": int(row["image_id"]),
            "description": str(row["description"] or ""),
            "path": str(row["path"] or ""),
            # Отпечаток файла: по нему панель узнаёт, что файл перезаписан, и
            # перерисовывает превью — иначе в панели остаётся старый кадр.
            "sha256": str(row["sha256"] or ""),
            "importance": float(row["importance"] or 0.0),
            "has_vector": bool(row["has_vector"]),
            "has_palette": bool(row["has_palette"]),
            # Файл на месте или нет: без этого панель показывает битую
            # картинку вместо честного «нет файла».
            "exists": _file_on_disk(str(row["path"] or "")),
            "ts": str(row["ts"] or ""),
        }
        for row in rows
    ]


def _file_on_disk(path: str) -> bool:
    """Лежит ли файл картинки на диске."""
    from .images import file_on_disk

    return file_on_disk(path)


def _reference_palettes(
    conn: sqlite3.Connection, profile_id: int
) -> list[list[float]]:
    """Палитры опор образа: цветовая гамма, накопленная опорами."""
    rows = conn.execute(
        "SELECT p.palette FROM character_profile_images r "
        "JOIN image_palettes p ON p.image_id = r.image_id "
        "WHERE r.profile_id = ?",
        (int(profile_id),),
    ).fetchall()
    out: list[list[float]] = []
    for row in rows:
        values = palette.decode(row["palette"])
        if values:
            out.append(values)
    return out


def profile_palette(conn: sqlite3.Connection, profile_id: int) -> list[float]:
    """Центроид палитр образа: «гамма этого вида»."""
    return palette.centroid(_reference_palettes(conn, profile_id))


def profile_palette_description(conn: sqlite3.Connection, profile_id: int) -> str:
    """Гамма образа словами: «тёмно-зелёный, серый»."""
    return palette.describe(profile_palette(conn, profile_id))


def add_reference(
    conn: sqlite3.Connection, profile_id: int, image_id: int
) -> dict[str, Any]:
    """Добавить картинку в опоры образа.

    Отпечаток нужен сразу: без него образ ничего не сможет узнавать. Если его
    ещё нет (картинку только что прислали), считаем сейчас — это и есть тот
    случай, ради которого образ и создаётся. Палитра тоже досчитывается: для
    локаций и стилей она обязательна.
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
    if palette.get(conn, image_id) is None:
        _palette_from_file(conn, image_id, str(row["path"] or ""))
    conn.execute(
        "INSERT OR IGNORE INTO character_profile_images(profile_id, image_id, ts) "
        "VALUES (?, ?, datetime('now'))",
        (int(profile_id), image_id),
    )
    conn.execute(
        "UPDATE character_profiles SET updated_at = datetime('now') WHERE id = ?",
        (int(profile_id),),
    )
    _link_profile(conn, image_id, int(profile_id))
    log.info("Картинка #%s добавлена в образ «%s»", image_id, profile["display_name"])
    return {
        "ok": True,
        "profile_id": int(profile_id),
        "image_id": image_id,
        "references": len(profile_references(conn, profile_id)),
    }


def import_references(
    conn: sqlite3.Connection,
    profile_id: int,
    files: list[Path],
    *,
    source: str = "profile-import",
    descriptions: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Внести файлы с диска в память и сразу в опоры образа.

    Обычно опоры набирают из картинок, которые уже в памяти, но арты и
    скриншоты лежат на диске: без них в базе образу не с чем сравнивать.
    Файл сначала копируется в data/attachments (чтобы память не зависела от
    чужой папки), потом запоминается как обычная картинка и только после
    этого становится опорой.
    """
    import hashlib

    from ..channels.attachments import save_image
    from .images import remember_pictures

    if get_profile(conn, profile_id) is None:
        return {"ok": False, "reason": "образа с таким id нет"}
    added: list[int] = []
    reused: list[int] = []
    failed: list[str] = []
    for item in files or []:
        path = Path(item)
        try:
            data = path.read_bytes()
        except OSError as exc:
            failed.append(f"{path.name}: не прочитался ({exc})")
            continue
        if not data:
            failed.append(f"{path.name}: файл пустой")
            continue
        description = str((descriptions or {}).get(str(path), "")).strip()
        # Картинка может уже быть в памяти (тот же файл прислали ещё раз).
        # Тогда копировать её второй раз незачем: дедуп по отпечатку всё равно
        # оставил бы новую копию файла сиротой.
        digest = hashlib.sha256(data).hexdigest()
        known = conn.execute(
            "SELECT id FROM attachments WHERE sha256 = ? ORDER BY id LIMIT 1",
            (digest,),
        ).fetchone()
        if known is not None:
            image_id = int(known["id"])
            if description:
                conn.execute(
                    "UPDATE attachments SET description = ? WHERE id = ? "
                    "AND LENGTH(COALESCE(description, '')) < ?",
                    (description, image_id, len(description)),
                )
            reused.append(image_id)
        else:
            saved = save_image(data, path.name)
            if not saved:
                failed.append(f"{path.name}: не сохранился в память")
                continue
            remembered = remember_pictures(
                conn,
                [
                    {
                        "path": saved,
                        "data": data,
                        "description": description,
                        "label": path.name,
                    }
                ],
                source=str(source or "profile-import"),
            )
            if not remembered:
                failed.append(f"{path.name}: не запомнилась")
                continue
            image_id = int(remembered[0]["id"])
        result = add_reference(conn, profile_id, image_id)
        if not result.get("ok"):
            failed.append(f"{path.name}: {result.get('reason', 'в образ не попала')}")
            continue
        added.append(image_id)
    return {
        "ok": not failed,
        "profile_id": int(profile_id),
        "added": added,
        "reused": reused,
        "failed": failed,
        "references": len(profile_references(conn, profile_id)),
    }


def check_file(conn: sqlite3.Connection, path: Path) -> dict[str, Any]:
    """Кому из образов похож файл с диска — без добавления его в память.

    Отдельный путь для проверки: картинка может быть не в базе (например,
    новый скриншот игры), и показывать, кому она похожа, полезно до того,
    как она попадёт в память.
    """
    from . import clip, palette

    try:
        data = Path(path).read_bytes()
    except OSError as exc:
        return {"ok": False, "reason": f"файл не прочитался: {exc}"}
    if not data:
        return {"ok": False, "reason": "файл пустой"}
    vector = clip.embed_image(data)
    if not vector:
        return {"ok": False, "reason": "CLIP не посчитал отпечаток"}
    values = palette.histogram(data)
    checks: list[dict[str, Any]] = []
    for row in conn.execute("SELECT id, name, kind FROM character_profiles ORDER BY id"):
        result = match_vector(
            conn,
            int(row["id"]),
            vector,
            palette_values=values,
        )
        if not result.get("ok"):
            continue
        checks.append(
            {
                "profile_id": int(row["id"]),
                "profile_name": display_name(str(row["name"] or ""), int(row["id"])),
                "profile_kind": str(row["kind"] or "person"),
                "matched": bool(result.get("matched")),
                "score": result.get("score"),
                "gap": result.get("gap"),
                "palette_score": result.get("palette_score"),
            }
        )
    checks.sort(key=lambda item: -float(item.get("score") or 0.0))
    return {
        "ok": True,
        "path": str(path),
        "matched": any(bool(item["matched"]) for item in checks),
        "checks": checks,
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
        _unlink_profile(conn, int(image_id), int(profile_id))
        return True
    return False


def set_references(
    conn: sqlite3.Connection, profile_id: int, image_ids: list[int]
) -> dict[str, Any]:
    """Задать набор опор образа целиком: «переложить картинки».

    Старые опоры уходят, новые встают на их место. Так она чинит образ,
    перетасовывая картинки между образами, не оставляя лишних копий.
    """
    profile = get_profile(conn, profile_id)
    if profile is None:
        return {"ok": False, "reason": "образа с таким id нет"}
    wanted: list[int] = []
    for raw in image_ids or []:
        try:
            value = int(raw)
        except (TypeError, ValueError):
            continue
        if value > 0 and value not in wanted:
            wanted.append(value)
    old = [int(row["image_id"]) for row in profile_references(conn, profile_id)]
    for image_id in old:
        if image_id not in wanted:
            remove_reference(conn, profile_id, image_id)
    added = 0
    failed: list[int] = []
    for image_id in wanted:
        result = add_reference(conn, profile_id, image_id)
        if result.get("ok"):
            added += 1
        else:
            failed.append(image_id)
    return {
        "ok": not failed,
        "profile_id": int(profile_id),
        "added": added,
        "removed": len([i for i in old if i not in wanted]),
        "failed": failed,
        "references": len(profile_references(conn, profile_id)),
    }


def _link_profile(conn: sqlite3.Connection, image_id: int, profile_id: int) -> None:
    """Пометить связь картинки с образом: «это опора такого-то образа»."""
    from .images import link_image

    link_image(conn, int(image_id), "profile", int(profile_id))


def _unlink_profile(conn: sqlite3.Connection, image_id: int, profile_id: int) -> None:
    """Убрать связь картинки с образом."""
    conn.execute(
        "DELETE FROM image_links WHERE image_id = ? AND kind = 'profile' AND target_id = ?",
        (int(image_id), int(profile_id)),
    )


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


def _palette_from_file(conn: sqlite3.Connection, image_id: int, path: str) -> bool:
    """Посчитать палитру картинки по сохранённому файлу.

    Палитра не зависит от CLIP: она считается всегда, даже когда CLIP выключен.
    """
    if not path:
        return False
    from ..channels.attachments import read_saved_image

    saved = read_saved_image(path)
    if not saved:
        return False
    values = palette.histogram(saved[0])
    if not values:
        return False
    palette.save(conn, image_id, values)
    return True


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
    palette_values: list[float] | None = None,
    image_id: int = 0,
) -> dict[str, Any]:
    """Отнести отпечаток к образу или нет.

    Правило зависит от вида образа:

    * ``person`` — картинка принадлежит образу, если она ближе к его опорам,
      чем к любой другой картинке, которую она знает, — и не слишком далеко
      от опор в абсолютном смысле.
    * ``place`` / ``style`` / ``thing`` — похожа по смыслу (CLIP) **и** по
      цветовой гамме, и то же самое с запасом относительно остальных.

    Палитра передаётся отдельно (``palette_values``), когда она уже посчитана:
    при разборе новой картинки это дешевле, чем читать её из базы.
    """
    profile = get_profile(conn, profile_id)
    if profile is None:
        return {"ok": False, "matched": False, "reason": "образа с таким id нет"}
    kind = str(profile.get("kind") or "person")
    min_score, margin = _thresholds()
    clip_min, palette_min, place_margin = _place_thresholds()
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
    result: dict[str, Any] = {
        "ok": True,
        "matched": False,
        "kind": kind,
        "score": round(float(profile_score), 3),
        "other_score": round(float(best_other), 3) if best_other >= 0 else None,
        "gap": round(float(gap), 3),
        "other_image_id": best_other_id or None,
        "references": len(refs),
        "min_score": min_score,
        "margin": margin,
    }
    if kind in PALETTE_KINDS:
        values = palette_values
        if values is None and image_id:
            values = palette.get(conn, image_id)
        center_palette = profile_palette(conn, profile_id)
        if not values or not center_palette:
            return {
                **result,
                "ok": False,
                "matched": False,
                "reason": "у картинки или образа нет палитры",
            }
        palette_score = palette.similarity(values, center_palette)
        matched = (
            profile_score >= clip_min
            and palette_score >= palette_min
            and gap >= place_margin
        )
        return {
            **result,
            "matched": bool(matched),
            "palette_score": round(float(palette_score), 3),
            "clip_min": clip_min,
            "palette_min": palette_min,
            "place_margin": place_margin,
        }
    matched = profile_score >= min_score and gap > margin
    return {**result, "matched": bool(matched)}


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
        result = match_vector(conn, profile_id, vector, exclude_image=image_id, image_id=image_id)
        return {
            **result,
            "image_id": image_id,
            "profile_id": int(profile_id),
            "profile_name": profile["display_name"],
            "profile_kind": profile["kind"],
        }

    checks = []
    for row in conn.execute(
        "SELECT id, name, kind FROM character_profiles ORDER BY name IS NULL, name, id"
    ):
        result = match_vector(
            conn, int(row["id"]), vector, exclude_image=image_id, image_id=image_id
        )
        if result.get("ok"):
            checks.append(
                {
                    "profile_id": int(row["id"]),
                    "profile_name": display_name(str(row["name"] or ""), int(row["id"])),
                    "profile_kind": str(row["kind"] or "person"),
                    "matched": bool(result["matched"]),
                    "score": result["score"],
                    "other_score": result["other_score"],
                    "gap": result["gap"],
                    "palette_score": result.get("palette_score"),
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
        "profile_kind": best["profile_kind"],
        "score": best["score"],
        "other_score": best["other_score"],
        "gap": best["gap"],
        "palette_score": best.get("palette_score"),
        "checks": checks,
    }


def auto_assign(
    conn: sqlite3.Connection,
    image_id: int,
    vector: list[float],
    *,
    palette_values: list[float] | None = None,
) -> list[dict[str, Any]]:
    """Положить картинку в образы, которым она явно принадлежит.

    Правило строгое, потому что цена ошибки несимметрична: лишняя чужая
    картинка в опорах портит образ надолго, а забытая своя попадёт туда при
    следующем показе.

    Для персонажа: близость к образу не меньше порога **и** запас относительно
    всех остальных картинок. Замер в живом протоколе (300+ проверок): при
    score >= 0.80 и gap >= 0 ложных добавлений не было ни одного.

    Для локаций, стилей и предметов: похоже по смыслу и по цветовой гамме
    (замер: свои 24/24, чужие 0/120).
    """
    if not vector:
        return []
    enabled, auto_min, auto_margin = _auto_thresholds()
    if not enabled:
        return []
    clip_min, palette_min, place_margin = _place_thresholds()
    assigned: list[dict[str, Any]] = []
    for row in conn.execute(
        "SELECT id, name, kind FROM character_profiles ORDER BY id"
    ).fetchall():
        profile_id = int(row["id"])
        kind = str(row["kind"] or "person")
        already = conn.execute(
            "SELECT 1 FROM character_profile_images WHERE profile_id = ? AND image_id = ?",
            (profile_id, int(image_id)),
        ).fetchone()
        if already is not None:
            continue
        result = match_vector(
            conn,
            profile_id,
            vector,
            exclude_image=int(image_id),
            palette_values=palette_values,
            image_id=int(image_id),
        )
        if not result.get("ok"):
            continue
        score = float(result.get("score") or 0.0)
        gap = float(result.get("gap") or 0.0)
        if kind in PALETTE_KINDS:
            palette_score = float(result.get("palette_score") or 0.0)
            fits = (
                score >= clip_min
                and palette_score >= palette_min
                and gap >= place_margin
            )
        else:
            fits = score >= auto_min and gap >= auto_margin
        if not fits:
            continue
        added = add_reference(conn, profile_id, int(image_id))
        if not added.get("ok"):
            continue
        assigned.append(
            {
                "profile_id": profile_id,
                "profile_name": display_name(str(row["name"] or ""), profile_id),
                "kind": kind,
                "score": round(score, 3),
                "gap": round(gap, 3),
                "palette_score": result.get("palette_score"),
            }
        )
        log.info(
            "Картинка #%s сама попала в образ «%s» (вид: %s, близость %.3f)",
            int(image_id),
            display_name(str(row["name"] or ""), profile_id),
            kind,
            score,
        )
    return assigned


__all__ = [
    "KINDS",
    "KIND_NAMES",
    "PALETTE_KINDS",
    "add_reference",
    "auto_assign",
    "check_file",
    "check_image",
    "create_profile",
    "delete_profile",
    "display_name",
    "get_profile",
    "import_references",
    "list_profiles",
    "match_vector",
    "profile_palette",
    "profile_palette_description",
    "profile_references",
    "remove_reference",
    "rename_profile",
    "set_kind",
    "set_references",
    "update_profile",
]
