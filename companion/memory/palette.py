"""Цветовая гамма картинки: второй признак образа.

CLIP отвечает «тот же ли это персонаж». Он плохо отвечает «тот же ли это
мир»: две фотографии одной улицы с разных ракурсов CLIP считает разными, а
две разные улицы в одном городе — похожими. Цветовая гамма ведёт себя
наоборот: у персонажа она меняется (позы, костюмы, освещение), а у локации
и постройки — устойчива.

Замер на 13 артах одного персонажа против 12 чужих картинок: пересечение
палитр своих пар 0.07–0.90, пересечение с чужими — до 0.92. Полное
перекрытие: для персонажа палитра бесполезна. Замер на синтетических сценах
(лес, пустыня, ночной город, закат, снег): свои кадры одной сцены 0.95–1.00,
разные сцены — 0.001. Для локации палитра работает.

Поэтому палитра — признак **вида** образа, а не всего подряд: у образа
«локация» или «стиль» она обязательна, у образа «персонаж» — не учитывается.

Палитра — это гистограмма HSV: оттенок (12 корзин по 30 градусов),
насыщенность (3 корзины) и яркость (3 корзины). Сравнение — пересечение
гистограмм: sum(min(a, b)) по нормированным корзинам, от 0 до 1.
"""

from __future__ import annotations

import colorsys
import logging
import sqlite3
import struct
from array import array
from typing import Any

from ..channels.attachments import absolute_path

log = logging.getLogger(__name__)

# Разбиение гистограммы. Оттенок важнее: именно он отличает «зелёный лес»
# от «красного заката», а насыщенность и яркость дополняют.
H_BINS = 12
S_BINS = 3
V_BINS = 3
DIM = H_BINS * S_BINS * V_BINS
# Имя модели палитры: палитра не CLIP, и путать их нельзя.
MODEL = f"hsv{H_BINS}x{S_BINS}x{V_BINS}"

# Названия корзин по оттенку. Корзин двенадцать, по 30 градусов, и название
# берётся по центру корзины, а не по цвету «в среднем»: иначе чистый красный
# попадал бы в «оранжевый» — центр первой корзины это 15 градусов.
_BIN_NAMES = (
    "красный",
    "оранжевый",
    "жёлтый",
    "зелёный",
    "зелёный",
    "бирюзовый",
    "синий",
    "синий",
    "фиолетовый",
    "фиолетовый",
    "розовый",
    "красный",
)


def _pack(values: list[float]) -> bytes:
    return array("f", [float(value) for value in values]).tobytes()


def _unpack(blob: bytes) -> list[float]:
    if not blob:
        return []
    count = len(blob) // struct.calcsize("f")
    return list(struct.unpack(f"<{count}f", blob))


def histogram(data: bytes) -> list[float] | None:
    """Палитра картинки: 108 нормированных корзин. None — не разобралась."""
    if not data:
        return None
    try:
        import io

        from PIL import Image

        with Image.open(io.BytesIO(data)) as img:
            rgb = img.convert("RGB").resize((64, 64))
            pixels = list(rgb.get_flattened_data())
    except Exception as exc:  # noqa: BLE001 - палитра не важнее самой картинки
        log.info("Палитра не посчиталась: %s", exc)
        return None
    bins = [0.0] * DIM
    for r, g, b in pixels:
        hue, sat, val = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
        hi = min(H_BINS - 1, int(hue * H_BINS))
        si = min(S_BINS - 1, int(sat * S_BINS))
        vi = min(V_BINS - 1, int(val * V_BINS))
        bins[(hi * S_BINS + si) * V_BINS + vi] += 1.0
    total = sum(bins)
    if total <= 0:
        return None
    return [value / total for value in bins]


def similarity(left: list[float], right: list[float]) -> float:
    """Пересечение двух палитр: 0 — ничего общего, 1 — одна и та же гамма."""
    if not left or not right or len(left) != len(right):
        return 0.0
    return sum(min(a, b) for a, b in zip(left, right, strict=False))


def centroid(palettes: list[list[float]]) -> list[float]:
    """Средняя палитра по опорам образа: «цветовая гамма этого вида»."""
    if not palettes:
        return []
    size = len(palettes[0])
    mean = [sum(p[i] for p in palettes) / len(palettes) for i in range(size)]
    total = sum(mean)
    if total <= 0:
        return []
    return [value / total for value in mean]


def save(conn: sqlite3.Connection, image_id: int, palette: list[float]) -> None:
    """Положить палитру картинки в базу (старая заменяется)."""
    if not image_id or not palette:
        return
    conn.execute(
        "INSERT INTO image_palettes(image_id, model, dim, palette, ts) "
        "VALUES (?, ?, ?, ?, datetime('now')) "
        "ON CONFLICT(image_id) DO UPDATE SET model = excluded.model, "
        "dim = excluded.dim, palette = excluded.palette, ts = excluded.ts",
        (int(image_id), MODEL, len(palette), _pack(palette)),
    )


def decode(blob: bytes) -> list[float]:
    """Разобрать палитру из BLOB. Public — ею пользуются другие модули."""
    return _unpack(blob)


def get(conn: sqlite3.Connection, image_id: int) -> list[float] | None:
    """Палитра картинки из базы. None — её нет или она чужой модели."""
    row = conn.execute(
        "SELECT model, palette FROM image_palettes WHERE image_id = ?",
        (int(image_id),),
    ).fetchone()
    if row is None or str(row["model"]) != MODEL:
        return None
    values = _unpack(row["palette"])
    return values or None


def missing(conn: sqlite3.Connection, *, limit: int = 20) -> list[dict[str, Any]]:
    """Картинки без палитры: их можно досчитать потихоньку.

    Пропускаются палитры чужой модели (после смены гистограммы их надо
    пересчитать) и записи, чей файл исчез: считать нечего, иначе досчёт
    застревал бы на битой записи.
    """
    rows = conn.execute(
        "SELECT a.id, a.path FROM attachments a "
        "LEFT JOIN image_palettes p ON p.image_id = a.id "
        "WHERE (p.image_id IS NULL OR p.model != ?) AND a.path != '' "
        "ORDER BY a.importance DESC, a.id DESC LIMIT ?",
        (MODEL, max(int(limit) * 4, int(limit))),
    ).fetchall()
    out: list[dict[str, Any]] = []
    for row in rows:
        if not absolute_path(str(row["path"])).exists():
            continue
        out.append(dict(row))
        if len(out) >= int(limit):
            break
    return out


def dominant_bins(palette: list[float], count: int = 3) -> list[int]:
    """Номера главных корзин палитры: по убыванию веса.

    Пустые корзины отбрасываются: иначе в описание попадали бы цвета, которых
    на картинке нет вовсе.
    """
    if not palette:
        return []
    ranked = sorted(range(len(palette)), key=lambda i: -palette[i])
    filled = [index for index in ranked if palette[index] > 0]
    return filled[: max(1, int(count))]


def dominant(palette: list[float], count: int = 3) -> list[tuple[int, int, int]]:
    """Главные цвета палитры: корзины по убыванию веса."""
    out: list[tuple[int, int, int]] = []
    for index in dominant_bins(palette, count):
        vi = index % V_BINS
        si = (index // V_BINS) % S_BINS
        hi = index // (V_BINS * S_BINS)
        hue = (hi + 0.5) / H_BINS
        sat = (si + 0.5) / S_BINS
        val = (vi + 0.5) / V_BINS
        r, g, b = colorsys.hsv_to_rgb(hue, sat, val)
        out.append((int(r * 255), int(g * 255), int(b * 255)))
    return out


def _bin_name(index: int) -> str:
    """Название корзины: оттенок, а при плохом цвете — светлота и серость."""
    hi = index // (V_BINS * S_BINS)
    si = (index // V_BINS) % S_BINS
    vi = index % V_BINS
    if si == 0:
        # Почти серый цвет: важна только яркость.
        if vi == 0:
            return "чёрный"
        if vi == 2:
            return "белый"
        return "серый"
    name = _BIN_NAMES[hi % len(_BIN_NAMES)]
    if vi == 0:
        return f"тёмно-{name}"
    if vi == 2 and si == 1:
        return f"светло-{name}"
    return name


def describe(palette: list[float], count: int = 3) -> str:
    """Гамма словами: «тёмно-зелёный, серый» — так Зера может о ней говорить."""
    names: list[str] = []
    for index in dominant_bins(palette, count):
        name = _bin_name(index)
        if name not in names:
            names.append(name)
    return ", ".join(names)


__all__ = [
    "DIM",
    "MODEL",
    "centroid",
    "decode",
    "describe",
    "dominant",
    "dominant_bins",
    "get",
    "histogram",
    "missing",
    "save",
    "similarity",
]
