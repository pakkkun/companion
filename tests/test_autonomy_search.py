"""Поиск по теме проекта: короткие запросы, никаких повторов и круга.

Раньше запрос к поисковику был склейкой цели и следующего шага — длинным
предложением, которое повторялось от сессии к сессии. Теперь запрос короткий,
а память о запросах и прочитанных адресах не даёт вернуться к тому же.
"""

from __future__ import annotations

import pytest

from companion.autonomy import projects
from companion.autonomy.loop import AutonomyLoop
from companion.autonomy.queries import build_query_variants, shorten
from companion.autonomy.sleep import SleepController
from companion.config import load_config
from companion.db.db import connect, init_db

REPO_ROOT = load_config().root

LONG_GOAL = (
    "смотреть, как он играет, и записывать в базу знаний, что поняла: "
    "механики, билды, что в игре значимо"
)
LONG_STEP = (
    "Найти полное видео с доступным просмотром или транскрипт, выделить "
    "конкретные игровые решения и только после этого фиксировать механики, "
    "билды и значимые для него элементы."
)


@pytest.fixture()
def db(tmp_path):
    conn = connect(tmp_path / "a.db")
    init_db(conn)
    yield conn
    conn.close()


@pytest.fixture()
def cfg():
    return load_config(REPO_ROOT)


class FakeRouter:
    """Роутер-заглушка: новые формулировки запроса и заметки — из подмены."""

    def __init__(self, queries: list[str] | None = None) -> None:
        self.queries = queries or []
        self.calls: list[str] = []

    async def structured(self, role: str, messages, schema, params=None):  # noqa: ANN001
        self.calls.append("structured")
        properties = schema.get("properties") or {}
        if "queries" in properties:
            return {"queries": list(self.queries)}
        return {"note": "прочитала страницу про механики игр", "next_step": ""}

    async def complete(self, role: str, messages, params=None):  # noqa: ANN001
        self.calls.append("complete")
        return "обычный день"


class FakeSearch:
    """Поисковик и страницы из подмены: сеть решает не тест."""

    def __init__(self, items: list[dict], pages: dict[str, str] | None = None) -> None:
        self.items = items
        self.pages = pages or {}
        self.searches: list[str] = []
        self.reads: list[str] = []
        self.fail_search = False

    async def call(self, name: str, args: dict, ctx: dict) -> dict:  # noqa: ANN001
        if name == "web.search":
            query = str(args.get("query") or "")
            self.searches.append(query)
            if self.fail_search:
                return {"ok": False, "reason": "вкладка не найдена"}
            items = list(self.items)
            if not items:
                # Без заданной выдачи каждый запрос находит свою страницу.
                items = [{"url": f"https://example.org/{len(self.searches)}"}]
            return {
                "ok": True,
                "value": {"ok": True, "query": query, "items": items},
            }
        if name == "web.read_page":
            url = str(args.get("url") or "")
            self.reads.append(url)
            text = self.pages.get(url, f"страница {url}: механики игр и билды")
            return {"ok": True, "value": {"ok": True, "title": url, "text": text}}
        return {"ok": False, "reason": "инструмент не нужен"}


def make_loop(db, cfg, router=None, search=None):  # noqa: ANN001
    loop = AutonomyLoop(cfg, db, router or FakeRouter(), None, SleepController(cfg, db))
    fake = search or FakeSearch([])
    loop._call_tool = fake.call  # noqa: SLF001 - подмена сети в тесте
    return loop, fake


def make_project(db, title: str = "механики игр") -> dict:
    created = projects.create_project(db, title, LONG_GOAL)
    project_id = int(created["project"]["id"])
    projects.set_next_step(db, project_id, LONG_STEP)
    row = db.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
    return dict(row)


# --- запросы ------------------------------------------------------------------


def test_query_is_short_and_not_a_sentence(cfg):
    """Запрос — короткие слова, а не длинное предложение из плана."""
    project = {
        "title": "разбор его игр",
        "goal": LONG_GOAL,
        "next_step": LONG_STEP,
    }
    variants = build_query_variants(
        project,
        stopwords=cfg.autonomy.search_query_stopwords,
        terms=cfg.autonomy.search_query_terms,
        max_chars=cfg.autonomy.search_query_max_chars,
        variants=cfg.autonomy.search_query_variants,
    )
    assert variants
    for query in variants:
        assert len(query) <= cfg.autonomy.search_query_max_chars
        assert "Найти полное видео" not in query
        assert len(query.split()) <= cfg.autonomy.search_query_terms


def test_query_variants_are_different(cfg):
    """Вариантов должно быть несколько, и они не повторяют друг друга."""
    project = {"title": "Чтение людей", "goal": LONG_GOAL, "next_step": LONG_STEP}
    variants = build_query_variants(
        project,
        stopwords=cfg.autonomy.search_query_stopwords,
        terms=cfg.autonomy.search_query_terms,
        max_chars=cfg.autonomy.search_query_max_chars,
        variants=cfg.autonomy.search_query_variants,
    )
    assert len(variants) == len(set(variants))
    assert len(variants) > 1


def test_shorten_cuts_by_word():
    assert shorten("разбор его игр и билды", 10) == "разбор его"


# --- память о поисках ---------------------------------------------------------


def test_search_history_is_remembered(db):
    projects.create_project(db, "механики игр")
    project_id = int(projects.rotate(db)["id"])
    projects.remember_search(db, project_id, "разбор игр", "https://example.org/a")
    assert projects.used_search_queries(db, project_id) == {"разбор игр"}
    assert projects.read_urls(db, project_id) == {"https://example.org/a"}
    assert projects.url_attempts(db, project_id) == {"https://example.org/a": 1}


def test_failed_search_is_not_counted_as_used(db):
    """Поисковик не ответил: запрос надо повторить, когда браузер оживёт."""
    projects.create_project(db, "механики игр")
    project_id = int(projects.rotate(db)["id"])
    projects.remember_search(
        db, project_id, "разбор игр", "", search_ok=False, read_ok=False
    )
    assert projects.used_search_queries(db, project_id) == set()


# --- работа цикла ------------------------------------------------------------


async def test_search_does_not_repeat_the_same_query(db, cfg):
    """Вторая сессия берёт другой запрос: тот же уже отработал."""
    loop, fake = make_loop(db, cfg)
    project = make_project(db)
    first = await loop._read_material(project)  # noqa: SLF001
    assert first["ok"] is True
    second = await loop._read_material(project)  # noqa: SLF001
    assert second["ok"] is True
    assert fake.searches[0] != fake.searches[1]


async def test_search_skips_already_read_page(db, cfg):
    """Прочитанную страницу она второй раз не открывает."""
    items = [
        {"url": "https://example.org/one", "title": "Первая"},
        {"url": "https://example.org/two", "title": "Вторая"},
    ]
    loop, fake = make_loop(db, cfg, search=FakeSearch(items))
    project = make_project(db)
    await loop._read_material(project)  # noqa: SLF001
    await loop._read_material(project)  # noqa: SLF001
    assert fake.reads[0] == "https://example.org/one"
    assert fake.reads[1] == "https://example.org/two"
    assert len(fake.reads) == len(set(fake.reads))


async def test_search_stops_when_nothing_new_is_left(db, cfg):
    """Исчерпали источники — проект честно стоит, а не крутится по кругу."""
    items = [{"url": "https://example.org/one", "title": "Первая"}]
    loop, fake = make_loop(db, cfg, search=FakeSearch(items))
    project = make_project(db)
    for _ in range(cfg.autonomy.search_query_variants + 2):
        result = await loop._read_material(project)  # noqa: SLF001
    assert result["ok"] is False
    assert "новых источников нет" in result["reason"]
    searches = len(fake.searches)
    await loop._read_material(project)  # noqa: SLF001
    assert len(fake.searches) == searches


async def test_exhausted_keywords_ask_the_model_for_new_ones(db, cfg):
    """Когда слова исчерпаны, она просит у модели иную формулировку."""
    items = [{"url": "https://example.org/one", "title": "Первая"}]
    router = FakeRouter(["сравнение механик в разных играх"])
    loop, fake = make_loop(db, cfg, router=router, search=FakeSearch(items))
    project = make_project(db)
    for _ in range(cfg.autonomy.search_query_variants + 1):
        await loop._read_material(project)  # noqa: SLF001
    assert "сравнение механик в разных играх" in fake.searches


async def test_attached_query_source_is_used_once(db, cfg):
    """Прикреплённый запрос не должен тянуть проект за собой вечно."""
    items = [{"url": "https://example.org/one", "title": "Первая"}]
    loop, _ = make_loop(db, cfg, search=FakeSearch(items))
    created = projects.create_project(db, "механики игр", LONG_GOAL)
    project_id = int(created["project"]["id"])
    projects.add_source(db, project_id, "query", "разбор игр")
    project = dict(
        db.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
    )
    result = await loop._read_material(project)  # noqa: SLF001
    assert result["ok"] is True
    assert projects.next_source(db, project_id) is None


async def test_broken_search_is_retried_next_time(db, cfg):
    """Поисковик не ответил — в следующий раз она спросит снова."""
    loop, fake = make_loop(db, cfg)
    fake.fail_search = True
    project = make_project(db)
    result = await loop._read_material(project)  # noqa: SLF001
    assert result["ok"] is False
    fake.fail_search = False
    second = await loop._read_material(project)  # noqa: SLF001
    assert second["ok"] is True
    assert fake.searches[0] == fake.searches[1]
