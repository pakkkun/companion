-- Схема базы данных компаньона.
-- Личные данные живут здесь и НИКОГДА не коммитятся: файл БД в .gitignore.

PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

-- Версия схемы для будущих миграций
CREATE TABLE IF NOT EXISTS schema_version (
    version     INTEGER PRIMARY KEY,
    applied_at  TEXT NOT NULL DEFAULT (datetime('now'))
);

-- ---------------------------------------------------------------------------
-- Диалог
-- ---------------------------------------------------------------------------
-- role: user | her | system | tool
-- PAD — состояние в момент реплики (pleasure/arousal/dominance в диапазоне -1..1)
CREATE TABLE IF NOT EXISTS messages (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    ts            TEXT    NOT NULL,
    channel       TEXT    NOT NULL,
    chat_id       TEXT    NOT NULL,
    persona_id    TEXT    NOT NULL DEFAULT 'her',
    role          TEXT    NOT NULL,
    text          TEXT    NOT NULL,
    pad_p         REAL,
    pad_a         REAL,
    pad_d         REAL,
    emotion       TEXT,
    mood_intensity REAL,
    meta          TEXT
);

CREATE INDEX IF NOT EXISTS idx_messages_ts        ON messages(ts);
CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages(channel, chat_id, id);
CREATE INDEX IF NOT EXISTS idx_messages_role      ON messages(role);

-- Полнотекстовый индекс для поиска по словам (FTS5). Если сборка sqlite без FTS5 —
-- db.init_db логирует предупреждение и память работает только на векторном поиске.
CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
    text,
    content='messages',
    content_rowid='id',
    tokenize='unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS messages_fts_ai AFTER INSERT ON messages BEGIN
    INSERT INTO messages_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS messages_fts_ad AFTER DELETE ON messages BEGIN
    INSERT INTO messages_fts(messages_fts, rowid, text) VALUES ('delete', old.id, old.text);
END;
CREATE TRIGGER IF NOT EXISTS messages_fts_au AFTER UPDATE OF text ON messages BEGIN
    INSERT INTO messages_fts(messages_fts, rowid, text) VALUES ('delete', old.id, old.text);
    INSERT INTO messages_fts(rowid, text) VALUES (new.id, new.text);
END;

-- ---------------------------------------------------------------------------
-- Семантическая память: факты о пользователе и об отношениях
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS facts (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    ts                TEXT    NOT NULL,
    subject           TEXT    NOT NULL,          -- user | her | relationship | project
    text              TEXT    NOT NULL,
    source_message_id INTEGER REFERENCES messages(id) ON DELETE SET NULL,
    -- Откуда факт: '' (из разговора) | screen (прочитано с экрана) | self (её решение).
    -- Читала с экрана и слышала от него — разные вещи, и говорить о них надо по-разному.
    source            TEXT    NOT NULL DEFAULT '',
    confidence        REAL    NOT NULL DEFAULT 0.7,
    importance        REAL    NOT NULL DEFAULT 0.5,
    pinned            INTEGER NOT NULL DEFAULT 0,   -- не затухает
    superseded_by     INTEGER REFERENCES facts(id) ON DELETE SET NULL,
    -- Перекрыт по желанию человека: остаётся в базе, но в памяти его нет.
    -- Отличается от удаления насовсем (кнопка «удалить» в панели).
    retracted         INTEGER NOT NULL DEFAULT 0,
    -- Кто перекрыл: '' (человек) или 'nightly' (ночная уборка). Перекрытие
    -- человеком — его решение: ночная уборка его не отменяет и не возвращает.
    retracted_by      TEXT    NOT NULL DEFAULT '',
    expires_at        TEXT
);

CREATE INDEX IF NOT EXISTS idx_facts_subject ON facts(subject, ts);

-- ---------------------------------------------------------------------------
-- Картинки в памяти
-- ---------------------------------------------------------------------------
-- Сырые файлы лежат в data/attachments (вне git), а здесь — то, что она
-- запомнила: описание, теги, важность и сколько раз картинку присылали.
-- Один и тот же файл (sha256) не задваивается: повтор лишь подкрепляет запись.
CREATE TABLE IF NOT EXISTS attachments (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    ts            TEXT    NOT NULL,
    path          TEXT    NOT NULL DEFAULT '',
    filename      TEXT    NOT NULL DEFAULT '',
    mime          TEXT    NOT NULL DEFAULT '',
    sha256        TEXT    NOT NULL DEFAULT '',
    size          INTEGER NOT NULL DEFAULT 0,
    description   TEXT    NOT NULL DEFAULT '',
    tags          TEXT    NOT NULL DEFAULT '',   -- JSON-массив слов
    source        TEXT    NOT NULL DEFAULT '',   -- web | discord | screen
    channel       TEXT    NOT NULL DEFAULT '',
    chat_id       TEXT    NOT NULL DEFAULT '',
    message_id    INTEGER REFERENCES messages(id) ON DELETE SET NULL,
    importance    REAL    NOT NULL DEFAULT 0.55,
    pinned        INTEGER NOT NULL DEFAULT 0,
    seen_count    INTEGER NOT NULL DEFAULT 1,
    last_seen_ts  TEXT,
    phash         TEXT    NOT NULL DEFAULT '',
    created_at    TEXT    NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_attachments_hash ON attachments(sha256);
CREATE INDEX IF NOT EXISTS idx_attachments_importance
    ON attachments(pinned DESC, importance DESC, last_seen_ts DESC);
CREATE INDEX IF NOT EXISTS idx_attachments_message ON attachments(message_id);

-- Связи картинки с другими воспоминаниями: сообщением, фактом, проектом.
-- Таблица нужна, чтобы «эта картинка связана с тем событием» не оставалось
-- только фразой в описании.
CREATE TABLE IF NOT EXISTS image_links (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    image_id  INTEGER NOT NULL REFERENCES attachments(id) ON DELETE CASCADE,
    kind      TEXT    NOT NULL,                -- message | fact | project | knowledge | manual
    target_id INTEGER,
    note      TEXT    NOT NULL DEFAULT '',
    ts        TEXT    NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_image_links_image ON image_links(image_id, kind);
CREATE INDEX IF NOT EXISTS idx_image_links_target ON image_links(kind, target_id);

-- Отпечатки картинок: CLIP-вектор, по которому видно, что два кадра — про одно
-- и то же. Считается локально на процессоре, формат — float32 в BLOB.
CREATE TABLE IF NOT EXISTS image_vectors (
    image_id INTEGER PRIMARY KEY REFERENCES attachments(id) ON DELETE CASCADE,
    model    TEXT    NOT NULL DEFAULT '',
    dim      INTEGER NOT NULL DEFAULT 0,
    vector   BLOB    NOT NULL,
    ts       TEXT    NOT NULL DEFAULT (datetime('now'))
);

-- Образ: набор опорных картинок, по которым она узнаёт этот вид снова.
-- Образ — не только персонаж: ещё локация, постройка, стиль, предмет.
-- Вид (kind) решает, по каким признакам она узнаёт образ:
--   person — смысл кадра (CLIP): тот же персонаж;
--   place  — смысл кадра + цветовая гамма: тот же дом, та же улица;
--   style  — смысл кадра + гамма: та же манера рисунка;
--   thing  — смысл кадра + гамма: тот же предмет или вид вещей.
-- Имя необязательно: бывает, что образ замечен раньше, чем назван.
CREATE TABLE IF NOT EXISTS character_profiles (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    name       TEXT UNIQUE,                 -- NULL — образ безымянный, имя дадут позже
    kind       TEXT NOT NULL DEFAULT 'person',
    note       TEXT NOT NULL DEFAULT '',
    ts         TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS character_profile_images (
    profile_id INTEGER NOT NULL REFERENCES character_profiles(id) ON DELETE CASCADE,
    image_id   INTEGER NOT NULL REFERENCES attachments(id) ON DELETE CASCADE,
    ts         TEXT NOT NULL DEFAULT (datetime('now')),
    PRIMARY KEY (profile_id, image_id)
);

CREATE INDEX IF NOT EXISTS idx_profile_images_profile
    ON character_profile_images(profile_id);

-- Цветовая гамма картинки: второй признак образа. У персонажа она меняется
-- (позы, костюмы, свет), а у локации и постройки — устойчива, поэтому палитра
-- обязательна для вида place/style/thing и не учитывается для person.
CREATE TABLE IF NOT EXISTS image_palettes (
    image_id INTEGER PRIMARY KEY REFERENCES attachments(id) ON DELETE CASCADE,
    model    TEXT    NOT NULL DEFAULT '',
    dim      INTEGER NOT NULL DEFAULT 0,
    palette  BLOB    NOT NULL,
    ts       TEXT    NOT NULL DEFAULT (datetime('now'))
);

-- Профиль — короткие пары ключ/значение (имя, обращение, часовой пояс...)
CREATE TABLE IF NOT EXISTS profile (
    key        TEXT PRIMARY KEY,
    value      TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

-- Дневные сводки («сон»)
CREATE TABLE IF NOT EXISTS episodes (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    day        TEXT NOT NULL UNIQUE,
    summary    TEXT NOT NULL,
    mood_delta TEXT,
    topics     TEXT
);

-- ---------------------------------------------------------------------------
-- Реальная активность: её биография (ничего не выдумывается)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS activities (
    id     INTEGER PRIMARY KEY AUTOINCREMENT,
    ts     TEXT NOT NULL,
    kind   TEXT NOT NULL,     -- game | web.read | web.search | notes | project | machine
    target TEXT,
    result TEXT,
    note   TEXT
);
CREATE INDEX IF NOT EXISTS idx_activities_ts   ON activities(ts);
CREATE INDEX IF NOT EXISTS idx_activities_kind ON activities(kind, ts);

-- ---------------------------------------------------------------------------
-- База знаний: то, что она подметила сама.
-- Не то же, что факты о человеке: факт — «про него», знание — «про то, что
-- она увидела и записала». Вкладки (категории) — дерево: категория может
-- лежать в другой категории, как папка в папке.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS knowledge_categories (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    parent_id  INTEGER REFERENCES knowledge_categories(id) ON DELETE CASCADE,
    name       TEXT NOT NULL,
    ts         TEXT NOT NULL,
    updated_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_knowledge_categories_parent ON knowledge_categories(parent_id);

CREATE TABLE IF NOT EXISTS knowledge (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    category_id INTEGER REFERENCES knowledge_categories(id) ON DELETE SET NULL,
    title       TEXT NOT NULL,
    text        TEXT NOT NULL,
    source      TEXT NOT NULL DEFAULT '',   -- откуда узнала: экран, разговор, игра
    confidence  REAL    NOT NULL DEFAULT 0.6,
    checked_at  TEXT,                       -- когда в последний раз проверяла
    ts          TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_knowledge_category ON knowledge(category_id);

CREATE TABLE IF NOT EXISTS projects (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    title            TEXT NOT NULL,
    goal             TEXT,
    status           TEXT NOT NULL DEFAULT 'active',   -- active | paused | done | dropped
    created_at       TEXT NOT NULL,
    last_progress_ts TEXT,
    notes            TEXT,
    next_step        TEXT,                    -- что она планирует сделать дальше
    next_step_ts     TEXT,                    -- когда поставила себе этот план
    sources          TEXT                     -- JSON: материалы (url | query | file | text)
);

-- ---------------------------------------------------------------------------
-- Наблюдения за машиной (только чтение со стороны компаньона)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS machine_observations (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    ts      TEXT NOT NULL,
    kind    TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_machine_obs_ts ON machine_observations(ts, kind);

-- ---------------------------------------------------------------------------
-- Инструменты и безопасность
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS tool_audit (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    ts             TEXT NOT NULL,
    tool           TEXT NOT NULL,
    args           TEXT,
    result_summary TEXT,
    approved       INTEGER,        -- NULL = не требовалось, 1 = да, 0 = отказ
    outcome        TEXT NOT NULL,   -- ok | denied | timeout | error
    channel        TEXT,
    message_id     INTEGER REFERENCES messages(id) ON DELETE SET NULL
);
CREATE INDEX IF NOT EXISTS idx_tool_audit_ts ON tool_audit(ts);

-- ---------------------------------------------------------------------------
-- Одиночный чат: её собственные мысли
-- ---------------------------------------------------------------------------
-- Здесь то, что она думает наедине с собой: что поняла из сообщения, отвечать
-- ли, где и когда писать. Читает это только он (в панели) и она сама.
-- verdict: answer | skip — её решение по конкретному сообщению
-- image: путь к скриншоту, если она в этот момент смотрела на экран
CREATE TABLE IF NOT EXISTS solo_thoughts (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    ts        TEXT    NOT NULL,
    topic     TEXT    NOT NULL DEFAULT '',
    text      TEXT    NOT NULL,
    verdict   TEXT    NOT NULL DEFAULT '',
    place     TEXT    NOT NULL DEFAULT '',
    source    TEXT    NOT NULL DEFAULT '',
    channel   TEXT    NOT NULL DEFAULT '',
    chat_id   TEXT    NOT NULL DEFAULT '',
    image     TEXT    NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_solo_thoughts_ts ON solo_thoughts(ts);

-- ---------------------------------------------------------------------------
-- Шрамы
-- ---------------------------------------------------------------------------
-- Что её задело и помнит: тема, чем она это пережила и насколько сильно.
-- Не факт о нём, а её собственная отметина: на ту же тему она реагирует
-- острее.
CREATE TABLE IF NOT EXISTS scars (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    ts        TEXT NOT NULL,
    topic     TEXT NOT NULL,
    label     TEXT NOT NULL DEFAULT '',
    strength  REAL NOT NULL DEFAULT 0.5,
    detail    TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_scars_topic ON scars(topic);

-- ---------------------------------------------------------------------------
-- Служебное
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS kv (
    key        TEXT PRIMARY KEY,
    value      TEXT,
    updated_at TEXT NOT NULL
);

-- Результаты проб возможностей моделей (см. docs/model-routing.md)
CREATE TABLE IF NOT EXISTS model_probe (
    model_alias TEXT PRIMARY KEY,
    model_id    TEXT NOT NULL,
    probed_at   TEXT NOT NULL,
    ok          INTEGER NOT NULL,
    details     TEXT
);

-- ---------------------------------------------------------------------------
-- Векторная память: эмбеддинги реплик и фактов.
--
-- Ключ записи — vec_key = record_id * 2 + offset (0 — реплика, 1 — факт):
-- идентификаторы в messages и facts пересекаются, одного id мало.
-- Индекс по kind создаётся миграцией: у старых баз таблица была с другой
-- формой, и CREATE INDEX в схеме на них падал бы.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS memory_vectors (
    vec_key   INTEGER PRIMARY KEY,   -- record_id * 2 + offset
    record_id INTEGER NOT NULL,      -- id в messages или facts
    kind      TEXT NOT NULL,         -- message | fact
    dim       INTEGER NOT NULL,
    model     TEXT NOT NULL DEFAULT '',  -- каким провайдером посчитан вектор
    vector    BLOB NOT NULL,         -- float32[dim], нормализованный
    created_at TEXT NOT NULL
);