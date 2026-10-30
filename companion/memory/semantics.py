"""Смысловой слой памяти: эмбеддинги, индекс и поиск по смыслу.

Задача: найти в памяти не по совпадению слов, а по смыслу. На вопрос «что он
говорил про работу» должен найтись факт, где слова «работы» нет.

По умолчанию эмбеддинги считает лёгкий хеш-провайдер: слова и символьные
n-граммы раскладываются по корзинам, вектор нормализуется. Никаких весов на
диске и никаких тяжёлых зависимостей: локально в проекте ничего не переводится,
а тяжёлая модель эмбеддингов была бы лишним весом без пользы.

Индекс живёт в двух местах:
- `memory_vectors` — сами векторы (float32) и метаданные; по ним работает
  запасной поиск на Python-косинусе;
- `memory_vectors_vec` — виртуальная таблица sqlite-vec: быстрый поиск по
  ближайшим соседям, если расширение загрузилось.

Ключ записи: `record_id * 2 + offset`, где offset 0 — реплика, 1 — факт.
Идентификаторы в messages и facts пересекаются, поэтому одного id мало.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import sqlite3
import struct
from dataclasses import dataclass
from typing import Any, Protocol

from ..config import MemoryConfig, load_memory

log = logging.getLogger(__name__)

VEC_TABLE = "memory_vectors_vec"
INDEX_KEY = "memory:semantic_index"

OFFSET_MESSAGE = 0
OFFSET_FACT = 1


class EmbeddingProvider(Protocol):
    """Считает векторы для текстов."""

    name: str
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


@dataclass
class HashEmbeddingProvider:
    """Эмбеддинги без модели: стеммированные слова и их триграммы.

    Хеш считается через blake2b, а не встроенным hash(): встроенный хеш
    меняется от запуска к запуску, и индекс нельзя было бы сравнивать между
    сессиями.

    Стеммер нужен, чтобы «работает» и «работе» совпали: русская морфология
    богата, и слово в слово память не найдёт. Триграммы страхуют там, где
    стеммер промахнулся: «читает» и «читать» поделят кусок «чит».
    """

    dim: int = 1024
    name: str = "hash"
    model: str = "hash"

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._one(text) for text in texts]

    def _one(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for feature, weight in _features(str(text or "")):
            vector[_bucket(feature, self.dim)] += weight
        norm = math.sqrt(sum(value * value for value in vector))
        if norm <= 0.0:
            return vector
        return [value / norm for value in vector]


# Слова, которые ничего не различают: они есть в каждой фразе и только
# размывают сходство.
_STOP_WORDS = frozenset(
    {
        "это", "как", "что", "она", "они", "он", "ты", "вы", "мы", "все", "всё",
        "быть", "был", "была", "было", "есть", "нет", "да", "не", "ни", "но",
        "или", "же", "бы", "ли", "то", "за", "из", "по", "на", "в", "с", "до",
        "для", "под", "над", "при", "про", "без", "об", "от", "так", "уже",
        "ещё", "еще", "только", "тоже", "там", "тут", "здесь", "мне", "меня",
        "тебе", "тебя", "его", "её", "ее", "их", "им", "ими", "себя", "свой",
        "своя", "свои", "очень", "также", "просто", "если", "чтобы", "потому",
        "когда", "всегда", "никогда", "иногда", "часто", "редко", "много",
        "мало", "который", "которая", "которые", "которое", "этот", "эта",
        "эти", "даже", "наверное", "кажется", "значит", "потом", "сразу",
        "сама", "сами",
    }
)

# Окончания по убыванию длины: длинные проверяются первыми, иначе «работает»
# срезался бы раньше, чем «ает».
_SUFFIXES = (
    "ивши", "ившись", "ывши", "ывшись", "ую", "уя",
    "ать", "ять", "ить", "ыть", "еть", "ает", "яет", "ует",
    "ишь", "ешь", "ете", "ите", "ит", "ат", "ят", "ут", "ют",
    "ла", "ло", "ли", "ем", "им", "ым", "ом",
    "его", "ого", "ему", "ому", "ых", "их",
    "ой", "ей", "ый", "ий", "ая", "яя", "ое", "ее", "ые", "ие",
    "ов", "ев", "ам", "ям", "ах", "ях",
    "а", "я", "ы", "и", "о", "е", "у", "ю", "ь",
)

# Короче этого стем не режем: иначе от слов остаются огрызки вроде «чит».
_MIN_STEM = 3


def _stem(word: str) -> str:
    """Отрезать окончание: «работает» → «работ», «читать» → «чит»."""
    stem = word.replace("ё", "е")
    for suffix in _SUFFIXES:
        if len(stem) - len(suffix) >= _MIN_STEM and stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def _features(text: str) -> list[tuple[str, float]]:
    """Признаки текста: стеммированные слова и их триграммы."""
    features: list[tuple[str, float]] = []
    for word in _words(text):
        stem = _stem(word)
        features.append((f"w:{stem}", 1.0))
        for start in range(max(0, len(stem) - 2)):
            features.append((f"g:{stem[start : start + 3]}", 0.4))
    return features


def _words(text: str) -> list[str]:
    """Слова текста: только буквы и цифры, всё прочее — разделители."""
    cleaned = "".join(ch if ch.isalnum() else " " for ch in str(text or "").lower())
    return [word for word in cleaned.split() if len(word) >= 3 and word not in _STOP_WORDS]


def _bucket(feature: str, dim: int) -> int:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % dim


def get_provider(config: MemoryConfig | None = None) -> EmbeddingProvider | None:
    """Провайдер эмбеддингов по конфигу. None — смысловой слой выключен."""
    cfg = config or load_memory()
    if not cfg.semantic_enabled:
        return None
    return HashEmbeddingProvider(dim=max(16, int(cfg.semantic_dim or 0)))


def record_key(kind: str, record_id: int) -> int:
    """Ключ записи вектора: реплики и факты не должны делить один ключ."""
    offset = OFFSET_FACT if str(kind) == "fact" else OFFSET_MESSAGE
    return int(record_id) * 2 + offset


def _decode_key(key: int) -> tuple[int, str]:
    """Из ключа — id записи и её вид."""
    record_id, offset = divmod(int(key), 2)
    kind = "fact" if offset == OFFSET_FACT else "message"
    return record_id, kind


def _pack(vector: list[float]) -> bytes:
    return struct.pack(f"{len(vector)}f", *vector)


def _unpack(blob: bytes) -> list[float]:
    count = len(blob) // 4
    return list(struct.unpack(f"{count}f", blob[: count * 4]))


def index_text(
    conn: sqlite3.Connection,
    kind: str,
    record_id: int,
    text: str,
    provider: EmbeddingProvider | None = None,
) -> bool:
    """Посчитать вектор и положить в индекс.

    Ошибка здесь не должна ломать запись в память: индекс — ускоритель
    поиска, а не условие его работы.
    """
    provider = provider or get_provider()
    if provider is None or int(record_id) <= 0:
        return False
    body = str(text or "").strip()
    if not body:
        return False
    try:
        vector = provider.embed([body])[0]
    except Exception as exc:  # noqa: BLE001 - индекс не должен ронять запись
        log.warning("Эмбеддинг не посчитан: %s", exc)
        return False
    _store_vector(conn, kind, int(record_id), vector, provider)
    return True


def _store_vector(
    conn: sqlite3.Connection,
    kind: str,
    record_id: int,
    vector: list[float],
    provider: EmbeddingProvider,
) -> None:
    """Записать вектор в обе таблицы индекса."""
    key = record_key(kind, record_id)
    dim = len(vector)
    model = getattr(provider, "model", "") or provider.name
    conn.execute(
        "INSERT OR REPLACE INTO memory_vectors"
        "(vec_key, record_id, kind, dim, model, vector, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, datetime('now'))",
        (key, record_id, kind, dim, model, _pack(vector)),
    )
    if not _read_meta(conn):
        # Индекс начали заполнять: запомним, чьим провайдером он посчитан.
        _write_meta(conn, {"provider": provider.name, "model": model, "dim": dim})
    current = _vec_table_dim(conn)
    if current is None:
        _create_vec_table(conn, dim)
    elif current != dim:
        # Индекс собран под другую размерность: пересоберём его при старте.
        return
    _insert_vec(conn, key, vector)


def _insert_vec(conn: sqlite3.Connection, key: int, vector: list[float]) -> None:
    """Положить вектор в виртуальную таблицу sqlite-vec.

    Если расширение не загрузилось — тихо пропускаем: поиск пойдёт через
    Python-косинус по таблице memory_vectors.
    """
    try:
        import sqlite_vec

        blob = sqlite_vec.serialize_float32(list(vector))
    except ImportError:
        return
    try:
        conn.execute(f"DELETE FROM {VEC_TABLE} WHERE rowid = ?", (int(key),))
        conn.execute(
            f"INSERT INTO {VEC_TABLE}(rowid, embedding) VALUES (?, ?)",
            (int(key), blob),
        )
    except sqlite3.OperationalError as exc:
        log.debug("Вектор в sqlite-vec не записался: %s", exc)


def _vec_table_dim(conn: sqlite3.Connection) -> int | None:
    """Размерность векторов в виртуальной таблице (None — таблицы нет)."""
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name = ?", (VEC_TABLE,)
    ).fetchone()
    if row is None:
        return None
    sql = str(row["sql"] or "")
    marker = "float["
    start = sql.find(marker)
    if start < 0:
        return None
    end = sql.find("]", start)
    if end < 0:
        return None
    try:
        return int(sql[start + len(marker) : end])
    except ValueError:
        return None


def _create_vec_table(conn: sqlite3.Connection, dim: int) -> bool:
    """Создать виртуальную таблицу sqlite-vec нужной размерности.

    Размерность поменялась — таблицу приходится пересоздавать: vec0 хранит
    векторы фиксированной длины.
    """
    try:
        conn.execute(f"DROP TABLE IF EXISTS {VEC_TABLE}")
        conn.execute(f"CREATE VIRTUAL TABLE {VEC_TABLE} USING vec0(embedding float[{dim}])")
    except sqlite3.OperationalError as exc:
        log.debug("sqlite-vec не работает (%s) — ищем на Python-косинусе", exc)
        return False
    return True


def _read_meta(conn: sqlite3.Connection) -> dict[str, Any]:
    from ..db.db import get_kv

    try:
        raw = get_kv(conn, INDEX_KEY, "") or ""
    except sqlite3.Error:
        return {}
    try:
        payload = json.loads(raw)
    except ValueError:
        return {}
    return payload if isinstance(payload, dict) else {}


def _write_meta(conn: sqlite3.Connection, payload: dict[str, Any]) -> None:
    from ..db.db import set_kv

    set_kv(conn, INDEX_KEY, json.dumps(payload, ensure_ascii=False))


def _index_model(conn: sqlite3.Connection) -> str:
    return str(_read_meta(conn).get("model") or "")


def _has_vector(conn: sqlite3.Connection, kind: str, record_id: int, provider: Any) -> bool:
    row = conn.execute(
        "SELECT 1 FROM memory_vectors WHERE vec_key = ? AND model = ? AND dim = ?",
        (record_key(kind, record_id), _provider_model(provider), int(provider.dim)),
    ).fetchone()
    return row is not None


def _provider_model(provider: Any) -> str:
    return str(getattr(provider, "model", "") or getattr(provider, "name", ""))


def _probe_dim(provider: EmbeddingProvider) -> int:
    """Узнать размерность вектора: у модели она известна только после загрузки."""
    vectors = provider.embed([""])
    if vectors:
        return len(vectors[0])
    return int(getattr(provider, "dim", 0) or 0)


def ensure_index(
    conn: sqlite3.Connection, provider: EmbeddingProvider | None = None
) -> dict[str, Any]:
    """Привести индекс в порядок.

    Если провайдер или размерность поменялись, индекс пересобирается целиком;
    иначе досчитываются только те записи, которых в нём нет. Вызывается при
    старте сервиса: в разговоре индекс только пополняется.
    """
    provider = provider or get_provider()
    if provider is None:
        return {"enabled": False}
    dim = _probe_dim(provider)
    model = _provider_model(provider)
    meta = _read_meta(conn)
    stale = (
        str(meta.get("provider") or "") != provider.name
        or str(meta.get("model") or "") != model
        or int(meta.get("dim") or 0) != dim
    )
    if stale:
        conn.execute("DELETE FROM memory_vectors")
        _create_vec_table(conn, dim)
        _write_meta(conn, {"provider": provider.name, "model": model, "dim": dim})
    elif _vec_table_dim(conn) != dim:
        _create_vec_table(conn, dim)
        _refill_vec_table(conn)
    indexed = _index_missing(conn, provider)
    return {
        "enabled": True,
        "provider": provider.name,
        "model": model,
        "dim": dim,
        "indexed": indexed,
        "rebuilt": stale,
    }


def _refill_vec_table(conn: sqlite3.Connection) -> None:
    """Переложить сохранённые векторы в заново созданную таблицу sqlite-vec."""
    rows = conn.execute("SELECT vec_key, vector FROM memory_vectors").fetchall()
    for row in rows:
        _insert_vec(conn, int(row["vec_key"]), _unpack(bytes(row["vector"])))


def _index_missing(conn: sqlite3.Connection, provider: EmbeddingProvider) -> int:
    """Досчитать векторы для тех записей, которых в индексе ещё нет."""
    added = 0
    facts = conn.execute(
        "SELECT id, text FROM facts WHERE retracted = 0 AND text != '' ORDER BY id"
    ).fetchall()
    for row in facts:
        fact_id = int(row["id"])
        if _has_vector(conn, "fact", fact_id, provider):
            continue
        if index_text(conn, "fact", fact_id, str(row["text"]), provider):
            added += 1
    if load_memory().semantic_index_messages:
        messages = conn.execute(
            "SELECT id, text FROM messages WHERE text != '' ORDER BY id"
        ).fetchall()
        for row in messages:
            message_id = int(row["id"])
            if _has_vector(conn, "message", message_id, provider):
                continue
            if index_text(conn, "message", message_id, str(row["text"]), provider):
                added += 1
    return added


def search(
    conn: sqlite3.Connection,
    query: str,
    *,
    provider: EmbeddingProvider | None = None,
    limit: int = 6,
    min_similarity: float = 0.35,
    channel: str | None = None,
    chat_id: str | None = None,
) -> list[dict[str, Any]]:
    """Найти в памяти то, что близко по смыслу.

    Возвращает строки того же вида, что и обычный поиск: для фактов — как в
    facts, для реплик — как в messages. У каждой строки есть ключ `kind`.
    """
    provider = provider or get_provider()
    if provider is None:
        return []
    body = str(query or "").strip()
    if not body:
        return []
    try:
        vector = provider.embed([body])[0]
    except Exception as exc:  # noqa: BLE001 - поиск не должен ронять ход
        log.warning("Эмбеддинг запроса не посчитан: %s", exc)
        return []
    hits: list[dict[str, Any]] = []
    for key, score in _nearest(conn, vector, provider, int(limit)):
        if score < float(min_similarity):
            continue
        row = _load_record(conn, key)
        if row is None:
            continue
        # личные переписки не подмешиваются в другие каналы
        if (
            row.get("kind") == "message"
            and channel
            and chat_id
            and (row.get("channel") != channel or row.get("chat_id") != chat_id)
        ):
            continue
        row["similarity"] = round(float(score), 4)
        hits.append(row)
    return hits


def _nearest(
    conn: sqlite3.Connection, vector: list[float], provider: Any, limit: int
) -> list[tuple[int, float]]:
    """Ближайшие соседи: сначала sqlite-vec, потом Python-косинус."""
    dim = len(vector)
    model = _provider_model(provider)
    if _vec_table_dim(conn) == dim and _index_model(conn) == model:
        hits = _nearest_vec(conn, vector, limit)
        if hits:
            return hits
    return _nearest_python(conn, vector, model, dim, limit)


def _nearest_vec(
    conn: sqlite3.Connection, vector: list[float], limit: int
) -> list[tuple[int, float]]:
    try:
        import sqlite_vec

        blob = sqlite_vec.serialize_float32(list(vector))
    except ImportError:
        return []
    try:
        rows = conn.execute(
            f"SELECT rowid, distance FROM {VEC_TABLE} WHERE embedding MATCH ? AND k = ?",
            (blob, max(1, int(limit))),
        ).fetchall()
    except sqlite3.OperationalError as exc:
        log.debug("Поиск в sqlite-vec не получился: %s", exc)
        return []
    hits: list[tuple[int, float]] = []
    for row in rows:
        distance = float(row["distance"])
        # Для нормализованных векторов расстояние и косинус связаны:
        # cosine = 1 - distance^2 / 2.
        hits.append((int(row["rowid"]), 1.0 - (distance * distance) / 2.0))
    return hits


def _nearest_python(
    conn: sqlite3.Connection, vector: list[float], model: str, dim: int, limit: int
) -> list[tuple[int, float]]:
    rows = conn.execute(
        "SELECT vec_key, vector FROM memory_vectors WHERE model = ? AND dim = ?",
        (model, dim),
    ).fetchall()
    hits: list[tuple[int, float]] = []
    for row in rows:
        stored = _unpack(bytes(row["vector"]))
        if len(stored) != dim:
            continue
        score = sum(a * b for a, b in zip(vector, stored, strict=True))
        hits.append((int(row["vec_key"]), score))
    hits.sort(key=lambda item: item[1], reverse=True)
    return hits[: max(1, int(limit))]


def _load_record(conn: sqlite3.Connection, key: int) -> dict[str, Any] | None:
    """Запись по ключу вектора: факт или реплика."""
    record_id, kind = _decode_key(key)
    if kind == "fact":
        row = conn.execute(
            "SELECT id, ts, text, subject, importance, confidence, source, pinned "
            "FROM facts WHERE id = ? AND retracted = 0 AND superseded_by IS NULL "
            "AND subject != 'correction'",
            (record_id,),
        ).fetchone()
    else:
        row = conn.execute(
            "SELECT id, ts, role, text, meta, channel, chat_id FROM messages "
            "WHERE id = ? AND (meta IS NULL OR json_valid(meta) = 0 "
            "OR json_extract(meta, '$.probe') IS NOT 1)",
            (record_id,),
        ).fetchone()
    if row is None:
        return None
    data = dict(row)
    data["kind"] = kind
    return data
