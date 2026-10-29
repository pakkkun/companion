"""Свои образы: она заводит их сама, по тому что увидела.

Раньше инструменты image.profile_create и image.profile_add были, но автономия
до них не доходила: образы появлялись только вручную. Теперь у неё есть
сценарий: свежий кадр -> разбор на части -> имя от модели -> образ заведён, а
кусок кадра лежит в его опорах.
"""

from __future__ import annotations

import dataclasses

import pytest

from companion.autonomy import portraits
from companion.autonomy.activities import SELF_ACTIVITY
from companion.autonomy.loop import AutonomyLoop
from companion.autonomy.sleep import SleepController
from companion.config import load_config
from companion.db.db import connect, init_db, set_kv
from companion.memory import profiles as profile_memory

REPO_ROOT = load_config().root


@pytest.fixture()
def db(tmp_path):
    conn = connect(tmp_path / "a.db")
    init_db(conn)
    yield conn
    conn.close()


@pytest.fixture()
def cfg():
    return load_config(REPO_ROOT)


def add_picture(db, *, source: str = "watch", description: str = "", minutes_ago: int = 1) -> int:
    """Картинка в памяти: кадр слежения или кусок разобранного кадра."""
    cur = db.execute(
        "INSERT INTO attachments(ts, path, filename, mime, sha256, size, description, "
        "source, importance, last_seen_ts) VALUES (datetime('now'), ?, 'pic.png', "
        "'image/png', ?, 10, ?, ?, 0.5, datetime('now', ?))",
        (
            f"data/attachments/pic-{minutes_ago}-{source}.png",
            f"hash-{source}-{minutes_ago}-{description[:12]}",
            description,
            source,
            f"-{minutes_ago} minutes",
        ),
    )
    return int(cur.lastrowid or 0)


class FakeRouter:
    """Роутер-заглушка: имена для образов — из подмены."""

    def __init__(self, names: list[dict] | None = None) -> None:
        self.names = names or []
        self.prompts: list[str] = []

    async def structured(self, role, messages, schema, params=None):  # noqa: ANN001
        self.prompts.append(str(messages[-1].get("content") or ""))
        if "portraits" in (schema.get("properties") or {}):
            return {"portraits": list(self.names)}
        return {"action": "ничего", "detail": "", "mood": "скука"}

    async def complete(self, role, messages, params=None):  # noqa: ANN001
        return "день был обычный"


class FakeResult:
    def __init__(self, ok: bool, value: dict, reason: str = "") -> None:
        self.ok = ok
        self.value = value
        self.reason = reason

    def to_dict(self) -> dict:
        return {"ok": self.ok, "value": self.value, "reason": self.reason}


class FakeGateway:
    """Шлюз-заглушка: образы заводятся по-настоящему, CLIP не считается."""

    def __init__(self, conn, parts: list[dict] | None = None) -> None:
        self.conn = conn
        self.parts = parts or []
        self.calls: list[str] = []

    async def execute(self, name, args, channel="system", ctx=None):  # noqa: ANN001
        self.calls.append(name)
        if name == "image.parts":
            return FakeResult(True, {"ok": True, "parts": list(self.parts)})
        if name == "image.profile_create":
            created = profile_memory.create_profile(
                self.conn,
                str(args.get("name") or ""),
                str(args.get("note") or ""),
                str(args.get("kind") or "person"),
            )
            return FakeResult(True, created)
        if name == "image.profile_add":
            profile_id = int(args.get("profile") or 0)
            image_id = int(args.get("image_id") or 0)
            self.conn.execute(
                "INSERT OR IGNORE INTO character_profile_images(profile_id, image_id) "
                "VALUES (?, ?)",
                (profile_id, image_id),
            )
            return FakeResult(
                True, {"ok": True, "profile_id": profile_id, "image_id": image_id}
            )
        return FakeResult(False, {"ok": False, "reason": "инструмент не нужен"})


def make_loop(db, cfg, router=None, gateway=None):  # noqa: ANN001
    fake_gateway = gateway or FakeGateway(db)
    loop = AutonomyLoop(
        cfg, db, router or FakeRouter(), fake_gateway, SleepController(cfg, db)
    )
    return loop, fake_gateway


def named(name: str, *, confidence: float = 0.9, worth: int = 1, kind: str = "person") -> dict:
    return {
        "index": 1,
        "name": name,
        "kind": kind,
        "note": "андроид из NieR",
        "confidence": confidence,
        "worth": worth,
    }


# --- имена ----------------------------------------------------------------------


def test_generic_name_is_not_a_name(cfg):
    """«Девушка» — это про кого-то, а не кто: имя образа из этого не выйдет."""
    stopwords = cfg.autonomy.portrait_name_stopwords
    assert portraits.generic_name("девушка", stopwords) is True
    assert portraits.generic_name("девушка с белыми волосами", stopwords) is True
    assert portraits.generic_name("2B", stopwords) is False
    assert portraits.generic_name("Девола и Попола", stopwords) is False


def test_profile_tools_are_allowed_to_her():
    """Без этих инструментов автономия до образов не дойдёт."""
    assert "image.profile_create" in SELF_ACTIVITY
    assert "image.profile_add" in SELF_ACTIVITY


def test_the_name_read_from_the_frame_is_trusted():
    """Имя, прочитанное с кадра, — настоящее: модель не должна в нём сомневаться.

    Без этой подсказки модель ставила confidence 0.5–0.6 даже для имени,
    которое зрение прочитало с экрана, и порог не проходился — образы не
    появлялись вовсе.
    """
    prompt = portraits.naming_prompt(
        [
            {
                "kind": "thing",
                "name": "Archmother",
                "description": "огромный механический босс",
                "image_id": 1,
            }
        ],
        known=[],
    )
    assert "«Archmother» (имя с кадра)" in prompt
    assert "0.9–1.0" in prompt


# --- кадры ----------------------------------------------------------------------


def test_frame_without_a_person_is_skipped(db, cfg):
    """Терминал с таблицей персонажа не содержит: зрение на него не тратится."""
    add_picture(db, description="окно командной строки, введена команда scp")
    loop, gateway = make_loop(db, cfg)
    frame = portraits.pick_frame(
        db, minutes=20, hints=cfg.autonomy.portrait_person_hints
    )
    assert frame is None
    assert gateway.calls == []


def test_frame_with_a_person_is_picked(db, cfg):
    """Кадр, где есть кому дать имя, — годится."""
    add_picture(db, description="в игре девушка с белыми волосами и мечами")
    frame = portraits.pick_frame(
        db, minutes=20, hints=cfg.autonomy.portrait_person_hints
    )
    assert frame is not None
    assert "белыми волосами" in str(frame.get("description") or "")


def test_the_same_frame_is_not_taken_twice(db, cfg):
    """Разобранный кадр второй раз не крошится."""
    add_picture(db, description="в игре девушка с белыми волосами")
    first = portraits.pick_frame(
        db, minutes=20, hints=cfg.autonomy.portrait_person_hints
    )
    assert first is not None
    portraits.mark_frame(db, int(first["id"]))
    second = portraits.pick_frame(
        db, minutes=20, hints=cfg.autonomy.portrait_person_hints
    )
    assert second is None


# --- сценарий ------------------------------------------------------------------


async def test_portrait_is_created_from_a_frame(db, cfg):
    """Увидела персонажа — завела образ и положила кусок в его опоры."""
    add_picture(db, description="в игре девушка с белыми волосами и мечами")
    part_id = add_picture(
        db, source="vision-parts", description="персонаж: белые волосы, чёрное платье"
    )
    router = FakeRouter([named("2B")])
    gateway = FakeGateway(
        db,
        [
            {
                "kind": "person",
                "name": "",
                "description": "девушка с белыми волосами",
                "image_id": part_id,
            }
        ],
    )
    loop, _ = make_loop(db, cfg, router, gateway)
    result = await loop._maybe_portrait()  # noqa: SLF001
    assert result["acted"] is True
    assert result["created"] == ["2B"]
    row = db.execute("SELECT id FROM character_profiles WHERE name = '2B'").fetchone()
    assert row is not None
    refs = db.execute(
        "SELECT COUNT(*) AS n FROM character_profile_images WHERE profile_id = ?",
        (int(row["id"]),),
    ).fetchone()
    assert int(refs["n"]) == 1


async def test_unsure_name_does_not_become_a_portrait(db, cfg):
    """Имя, в котором модель не уверена, образом быть не может."""
    add_picture(db, description="в игре девушка с белыми волосами")
    part_id = add_picture(db, source="vision-parts", description="персонаж")
    router = FakeRouter([named("Кто-то", confidence=0.3)])
    gateway = FakeGateway(
        db,
        [{"kind": "person", "name": "", "description": "девушка", "image_id": part_id}],
    )
    loop, _ = make_loop(db, cfg, router, gateway)
    result = await loop._maybe_portrait()  # noqa: SLF001
    assert result["acted"] is False
    assert db.execute("SELECT COUNT(*) AS n FROM character_profiles").fetchone()["n"] == 0


async def test_generic_name_does_not_become_a_portrait(db, cfg):
    """«Девушка» — описание, а не имя: такой образ не заводится."""
    add_picture(db, description="в игре девушка с белыми волосами")
    part_id = add_picture(db, source="vision-parts", description="персонаж")
    router = FakeRouter([named("девушка")])
    gateway = FakeGateway(
        db,
        [{"kind": "person", "name": "", "description": "девушка", "image_id": part_id}],
    )
    loop, _ = make_loop(db, cfg, router, gateway)
    result = await loop._maybe_portrait()  # noqa: SLF001
    assert result["acted"] is False
    assert db.execute("SELECT COUNT(*) AS n FROM character_profiles").fetchone()["n"] == 0


async def test_existing_profile_is_only_strengthened(db, cfg):
    """Образ с таким именем уже есть: его опоры укрепляются, а не плодится копия."""
    existing = profile_memory.create_profile(db, "2B", "уже заведён", "person")
    add_picture(db, description="в игре девушка с белыми волосами")
    part_id = add_picture(db, source="vision-parts", description="персонаж")
    router = FakeRouter([named("2B")])
    gateway = FakeGateway(
        db,
        [{"kind": "person", "name": "", "description": "девушка", "image_id": part_id}],
    )
    loop, _ = make_loop(db, cfg, router, gateway)
    result = await loop._maybe_portrait()  # noqa: SLF001
    assert result["acted"] is True
    assert result["strengthened"] == ["2B"]
    assert db.execute("SELECT COUNT(*) AS n FROM character_profiles").fetchone()["n"] == 1
    refs = db.execute(
        "SELECT COUNT(*) AS n FROM character_profile_images WHERE profile_id = ?",
        (int(existing["id"]),),
    ).fetchone()
    assert int(refs["n"]) == 1


async def test_daily_limit_stops_new_portraits(db, cfg):
    """За сутки новых образов не больше, чем разрешено конфигом."""
    tight = dataclasses.replace(
        cfg, autonomy=dataclasses.replace(cfg.autonomy, portrait_creates_per_day=1)
    )
    add_picture(db, description="в игре девушка с белыми волосами")
    part_id = add_picture(db, source="vision-parts", description="персонаж")
    gateway = FakeGateway(
        db,
        [{"kind": "person", "name": "", "description": "девушка", "image_id": part_id}],
    )
    loop, _ = make_loop(db, cfg, FakeRouter([named("2B")]), gateway)
    first = await loop._maybe_portrait()  # noqa: SLF001
    assert first["created"] == ["2B"]
    assert portraits.created_today(db) == 1

    # Второй кадр и второе имя — а дневной лимит уже исчерпан.
    add_picture(db, description="в игре парень с белыми волосами", minutes_ago=2)
    set_kv(db, portraits.LAST_PASS_KEY, "0")  # кулдаун тут ни при чём
    loop, _ = make_loop(db, tight, FakeRouter([named("9S")]), gateway)
    second = await loop._maybe_portrait()  # noqa: SLF001
    assert second["acted"] is False
    assert db.execute("SELECT COUNT(*) AS n FROM character_profiles").fetchone()["n"] == 1


async def test_the_same_frame_is_not_parsed_twice(db, cfg):
    """Кадр разобран один раз: иначе зрение тратится впустую."""
    add_picture(db, description="в игре девушка с белыми волосами")
    part_id = add_picture(db, source="vision-parts", description="персонаж")
    gateway = FakeGateway(
        db,
        [{"kind": "person", "name": "", "description": "девушка", "image_id": part_id}],
    )
    loop, _ = make_loop(db, cfg, FakeRouter([named("2B")]), gateway)
    await loop._maybe_portrait()  # noqa: SLF001
    second = await loop._maybe_portrait()  # noqa: SLF001
    assert second["acted"] is False
    assert gateway.calls.count("image.parts") == 1


async def test_failed_split_returns_the_frame_to_the_queue(db, cfg):
    """Отказ апстрима не должен сжечь кадр: персонаж ждёт следующего раза."""
    add_picture(db, description="в игре девушка с белыми волосами")

    class BrokenGateway(FakeGateway):
        """Разбор кадра не удался: апстрим не ответил."""

        async def execute(self, name, args, channel="system", ctx=None):  # noqa: ANN001
            if name == "image.parts":
                self.calls.append(name)
                return FakeResult(False, {"ok": False, "reason": "зрение не ответило"})
            return await super().execute(name, args, channel=channel, ctx=ctx)

    gateway = BrokenGateway(db)
    loop, _ = make_loop(db, cfg, FakeRouter(), gateway)
    result = await loop._maybe_portrait()  # noqa: SLF001
    assert result["acted"] is False
    frame = db.execute(
        "SELECT id FROM attachments WHERE source = 'watch' ORDER BY id DESC LIMIT 1"
    ).fetchone()
    assert portraits.frame_seen(db, int(frame["id"])) is False


async def test_only_a_limited_number_of_parts_is_named(db, cfg):
    """Модель зовут один раз: частей больше лимита она всё равно не назовёт."""
    tight = dataclasses.replace(
        cfg, autonomy=dataclasses.replace(cfg.autonomy, portrait_parts_max=2)
    )
    add_picture(db, description="в игре девушка с белыми волосами")
    parts = []
    for index in range(4):
        part_id = add_picture(db, source="vision-parts", description=f"часть {index}")
        parts.append(
            {
                "kind": "person",
                "name": "",
                "description": f"персонаж {index}",
                "image_id": part_id,
            }
        )
    router = FakeRouter([named("2B")])
    gateway = FakeGateway(db, parts)
    loop, _ = make_loop(db, tight, router, gateway)
    await loop._maybe_portrait()  # noqa: SLF001
    prompt = router.prompts[-1]
    listed = [line for line in prompt.splitlines() if line[:1].isdigit()]
    assert len(listed) == 2


async def test_the_tick_creates_a_portrait(db, cfg):
    """Сценарий образов живёт в самом тике, а не в отдельной кнопке."""
    add_picture(db, description="в игре девушка с белыми волосами")
    part_id = add_picture(db, source="vision-parts", description="персонаж")
    router = FakeRouter([named("2B")])
    gateway = FakeGateway(
        db,
        [{"kind": "person", "name": "", "description": "девушка", "image_id": part_id}],
    )
    loop, _ = make_loop(db, cfg, router, gateway)
    result = await loop.tick(force=True)
    assert result["acted"] is True
    assert result["tool"] == "image.profile_create"
    assert db.execute(
        "SELECT COUNT(*) AS n FROM character_profiles WHERE name = '2B'"
    ).fetchone()["n"] == 1
