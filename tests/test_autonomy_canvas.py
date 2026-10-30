"""Картина на холсте: штрихи придумывает модель, рисует программа.

Раньше инструмент canvas.draw был, а маршрута к нему не было: в действиях
автономии «рисовать» не значилось, и холст оставался пустым — инструмент
честно отвечал «нет ни одного штриха». Теперь у неё есть и действие, и план.
"""

from __future__ import annotations

import pytest

from companion.autonomy import painting
from companion.autonomy.activities import SELF_ACTIVITY
from companion.autonomy.loop import ACTION_TO_TOOL, DECISION_SCHEMA, AutonomyLoop
from companion.autonomy.sleep import SleepController
from companion.config import load_config
from companion.db.db import connect, init_db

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


class FakeRouter:
    """Роутер-заглушка: решение и план картины — из подмены."""

    def __init__(self, plan: dict | None = None, picture: dict | None = None) -> None:
        self.plan = plan or {"action": "ничего", "detail": "", "mood": "скука"}
        self.picture = picture or {"title": "закат", "strokes": []}
        self.prompts: list[str] = []

    async def structured(self, role, messages, schema, params=None):  # noqa: ANN001
        self.prompts.append(str(messages[-1].get("content") or ""))
        if "strokes" in (schema.get("properties") or {}):
            return dict(self.picture)
        return dict(self.plan)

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
    """Шлюз-заглушка: холст и браузер тут ни при чём."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    async def execute(self, name, args, channel="system", ctx=None):  # noqa: ANN001
        self.calls.append((name, dict(args or {})))
        if name == "canvas.draw":
            strokes = args.get("strokes") or []
            return FakeResult(True, {"ok": True, "drawn": len(strokes)})
        if name == "canvas.save":
            return FakeResult(True, {"ok": True, "path": "data/her/canvas.png"})
        if name == "canvas.look":
            return FakeResult(True, {"ok": True, "description": "закат над морем"})
        return FakeResult(False, {"ok": False, "reason": "инструмент не нужен"})


def make_loop(db, cfg, router=None, gateway=None):  # noqa: ANN001
    fake = gateway or FakeGateway()
    loop = AutonomyLoop(
        cfg, db, router or FakeRouter(), fake, SleepController(cfg, db)
    )
    return loop, fake


# --- маршрут -------------------------------------------------------------------


def test_drawing_is_reachable_from_the_decision():
    """Действие «рисовать» ведёт к холсту, а «холст» — к разглядыванию."""
    assert ACTION_TO_TOOL["рисовать"] == "canvas.draw"
    assert ACTION_TO_TOOL["холст"] == "canvas.look"
    description = str((DECISION_SCHEMA["properties"]["action"] or {}).get("description") or "")
    assert "рисовать" in description
    assert "холст" in description
    assert "canvas.draw" in SELF_ACTIVITY


def test_canvas_look_asks_what_she_wants_to_see(db, cfg):
    """Вопрос холсту — из её плана, а не пустой."""
    loop, _ = make_loop(db, cfg)
    args = loop._args_for("canvas.look", "хочу посмотреть, что вышло")  # noqa: SLF001
    assert args["question"] == "хочу посмотреть, что вышло"


# --- штрихи --------------------------------------------------------------------


def test_strokes_are_clipped_to_the_canvas():
    """Координаты за краем холста обрезаются, а лишние штрихи не рисуются."""
    strokes = painting.clean_strokes(
        [
            {"type": "fill", "color": "синий", "x": -50, "y": 0, "w": 5000, "h": 100},
            {"type": "circle", "color": "#ffcc00", "cx": 900, "cy": 300, "r": 40},
            {"type": "line", "color": "чёрный", "x1": 10, "y1": 20},
            {"type": "квадрат", "color": "красный"},
        ],
        width=900,
        height=600,
        max_strokes=10,
    )
    assert len(strokes) == 2
    assert strokes[0]["x"] == 0.0
    assert strokes[0]["w"] == 900.0
    assert strokes[1]["cx"] == 900.0
    assert strokes[1]["r"] == 40.0


def test_strokes_are_limited_by_the_config():
    """Больше штрихов, чем разрешено, на холст не идёт."""
    strokes = painting.clean_strokes(
        [{"type": "dot", "color": "чёрный", "x": 1, "y": 1, "r": 2}] * 20,
        width=900,
        height=600,
        max_strokes=5,
    )
    assert len(strokes) == 5


# --- рисование -----------------------------------------------------------------


async def test_picture_is_drawn_saved_and_reviewed(db, cfg):
    """Нарисовала — сохранила в память — посмотрела на результат."""
    router = FakeRouter(
        picture={
            "title": "закат над морем",
            "strokes": [
                {"type": "fill", "color": "синий", "x": 0, "y": 0, "w": 900, "h": 300},
                {"type": "circle", "color": "жёлтый", "cx": 700, "cy": 250, "r": 60},
            ],
        }
    )
    loop, gateway = make_loop(db, cfg, router)
    result = await loop._draw_picture("закат над морем")  # noqa: SLF001
    assert result["ok"] is True
    names = [name for name, _args in gateway.calls]
    assert names == ["canvas.draw", "canvas.save", "canvas.look"]
    draw_args = gateway.calls[0][1]
    assert len(draw_args["strokes"]) == 2
    assert draw_args["clear"] == 1
    assert result["path"] == "data/her/canvas.png"


async def test_nothing_is_drawn_without_a_plan(db, cfg):
    """Нет штрихов — нет и картины: холст не трогают."""
    router = FakeRouter(picture={"title": "пусто", "strokes": []})
    loop, gateway = make_loop(db, cfg, router)
    result = await loop._draw_picture("что-то")  # noqa: SLF001
    assert result["ok"] is False
    assert gateway.calls == []


async def test_the_canvas_can_be_left_alone(db, cfg):
    """Рисование выключается конфигом — это её холст, а не её обязанность."""
    import dataclasses

    quiet = dataclasses.replace(
        cfg, autonomy=dataclasses.replace(cfg.autonomy, canvas_draw_enabled=False)
    )
    loop, gateway = make_loop(db, quiet)
    result = await loop._draw_picture("закат")  # noqa: SLF001
    assert result["ok"] is False
    assert gateway.calls == []


async def test_the_tick_can_draw_a_picture(db, cfg, monkeypatch):
    """Решила «рисовать» — значит, на холсте появится картина."""
    # Дневник свежий: иначе долг «записать мысль» перебивает решение, и до
    # холста она не дойдёт. Возраст дневника считается по живым данным, а
    # тест не должен зависеть от того, когда она последний раз писала.
    monkeypatch.setattr("companion.autonomy.loop.notes_age_hours", lambda: 0.1)
    router = FakeRouter(
        plan={"action": "рисовать", "detail": "закат над морем", "mood": "скука"},
        picture={
            "title": "закат",
            "strokes": [
                {"type": "fill", "color": "синий", "x": 0, "y": 0, "w": 900, "h": 300}
            ],
        },
    )
    loop, gateway = make_loop(db, cfg, router)
    # Проекты свежие: иначе долг перебивает решение, и до холста она не дойдёт.
    db.execute("UPDATE projects SET last_progress_ts = datetime('now')")
    result = await loop.tick(force=True)
    assert result["tool"] == "canvas.draw"
    assert result["acted"] is True
    assert [name for name, _args in gateway.calls][0] == "canvas.draw"
