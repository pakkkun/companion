"""Кадр по частям: как модель раскладывает кадр и что из этого получается.

Модель зрения в тестах — фейковая: проверяются правила разбора, вырезания и
памяти, а не зрение.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest

from companion.db.db import connect, init_db
from companion.machine.parts import (
    Part,
    analyze_parts,
    crop_part,
    normalize_box,
    parse_parts,
    parts_prompt,
)
from companion.memory.parts import remember_parts, remember_source


def _png(width: int = 400, height: int = 300) -> bytes:
    """Настоящий PNG: вырезать часть кадра иначе не из чего.

    Картинка двухцветная: два куска из неё различаются, иначе память
    сочла бы их одним и тем же файлом.
    """
    from PIL import Image

    image = Image.new("RGB", (width, height), (180, 60, 60))
    for x in range(width // 2, width):
        for y in range(height):
            image.putpixel((x, y), (60, 60, 180))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture()
def db(tmp_path):
    conn = connect(tmp_path / "parts.db")
    init_db(conn)
    yield conn
    conn.close()


@pytest.fixture()
def picture_dir(tmp_path, monkeypatch) -> Path:
    """Папка с картинками — во временную, чтобы тест не трогал настоящую память."""
    folder = tmp_path / "attachments"
    folder.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("companion.channels.attachments.ATTACHMENT_DIR", str(folder))
    return folder


class FakeRouter:
    """Модель зрения: отвечает заранее заданным JSON."""

    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.roles: list[str] = []
        self.prompts: list[str] = []

    async def describe_image_result(
        self, role: str, image: bytes, prompt: str, params: Any = None, **_: Any
    ):
        self.roles.append(role)
        self.prompts.append(prompt)
        return type("Result", (), {"text": self.answer})()


class SequenceRouter:
    """Модель зрения: сперва обрывает ответ, потом отвечает нормально."""

    def __init__(self, answers: list[str]) -> None:
        self.answers = list(answers)
        self.calls = 0

    async def describe_image_result(
        self, role: str, image: bytes, prompt: str, params: Any = None, **_: Any
    ):
        self.calls += 1
        answer = self.answers[min(self.calls - 1, len(self.answers) - 1)]
        return type("Result", (), {"text": answer})()


def test_parts_are_read_from_clean_json():
    answer = json.dumps(
        {
            "summary": "нарисованная девочка с мечом",
            "parts": [
                {
                    "kind": "person",
                    "name": "2B",
                    "description": "девочка в чёрном платье",
                    "box": [0.1, 0.1, 0.6, 0.9],
                },
                {
                    "kind": "style",
                    "name": "",
                    "description": "красные глаза",
                    "box": [0.5, 0.5, 0.8, 0.8],
                },
            ],
        },
        ensure_ascii=False,
    )
    analysis = parse_parts(answer)
    assert analysis.summary == "нарисованная девочка с мечом"
    assert [part.kind for part in analysis.parts] == ["person", "style"]
    assert analysis.parts[0].name == "2B"
    assert analysis.parts[0].box == (0.1, 0.1, 0.6, 0.9)


def test_parts_survive_a_fence_and_words_around():
    """Модель отвечает как удобно: JSON в огороде кода и с фразой вокруг."""
    answer = (
        "Смотри, что я нашла:\n```json\n"
        + json.dumps(
            {
                "summary": "окно программы",
                "parts": [
                    {
                        "kind": "интерфейс",
                        "description": "панель кистей",
                        "box": [0, 0, 0.2, 1],
                    }
                ],
            },
            ensure_ascii=False,
        )
        + "\n```\nВот так."
    )
    analysis = parse_parts(answer)
    assert analysis.parts
    # Кириллица в названии вида тоже понимается.
    assert analysis.parts[0].kind == "interface"


def test_a_wrong_answer_is_not_a_part_list():
    assert parse_parts("я не разглядела").parts == []


def test_parts_survive_a_truncated_answer():
    """Модель обрывает ответ на лимите токенов: закрывающих скобок нет.

    Части внутри уже готовы — выбрасывать кадр из-за одной скобки незачем.
    """
    answer = (
        '{"summary": "кадр", "parts": ['
        '{"kind": "person", "description": "девушка с белыми волосами", '
        '"box": [0.1, 0.1, 0.5, 0.9]}, '
        '{"kind": "place", "description": "двор с фонарями", "box": [0, 0, 1, 1]}'
    )
    analysis = parse_parts(answer)
    assert len(analysis.parts) == 2
    assert analysis.parts[0].kind == "person"
    assert analysis.parts[0].box == (0.1, 0.1, 0.5, 0.9)
    assert analysis.parts[1].kind == "place"


def test_boxes_of_the_fallback_model_are_understood():
    """Запасная модель отдаёт части в своём формате: bbox_2d и подпись."""
    answer = json.dumps(
        [
            {"bbox_2d": [0, 0, 175, 1000], "label": "Left Discord sidebar with server list"},
            {
                "bbox_2d": [175, 0, 750, 750],
                "label": "Central art application window with drawing canvas",
            },
        ]
    )
    analysis = parse_parts(answer)
    assert len(analysis.parts) == 2
    assert analysis.parts[0].box == (0.0, 0.0, 0.175, 1.0)
    assert "Discord" in analysis.parts[0].description
    # Вид части угадывается по подписи: окно программы — это интерфейс.
    assert analysis.parts[1].kind == "interface"


def test_box_in_thousands_becomes_fractions():
    """Модель пишет координаты в тысячных — их надо привести к долям."""
    assert normalize_box([100, 200, 500, 800]) == (0.1, 0.2, 0.5, 0.8)


def test_box_from_left_top_width_height():
    box = normalize_box({"left": 0.1, "top": 0.2, "width": 0.3, "height": 0.4})
    assert box is not None
    assert box == pytest.approx((0.1, 0.2, 0.4, 0.6))


def test_a_point_is_not_a_part():
    assert normalize_box([0.5, 0.5, 0.5, 0.5]) is None


def test_crop_cuts_the_given_region():
    cropped = crop_part(_png(400, 300), (0.0, 0.0, 0.5, 0.5), min_side=10)
    assert cropped
    from PIL import Image

    with Image.open(io.BytesIO(cropped)) as image:
        assert image.size == (200, 150)


def test_a_tiny_crop_is_skipped():
    """Мелкий кусок бесполезен как опора образа: на нём не видно лица."""
    assert crop_part(_png(400, 300), (0.0, 0.0, 0.05, 0.05), min_side=128) is None


def test_parts_are_asked_for_in_russian():
    """Описание на русском: по нему потом решают, что стоит запомнить."""
    prompt = parts_prompt(max_parts=4)
    assert "на русском языке" in prompt


def test_a_name_may_be_a_recognized_character():
    """Зрение знает, кто это: имя персонажа — не только надпись на кадре."""
    prompt = parts_prompt(max_parts=4)
    assert "персонаж из игры" in prompt


async def test_analyze_parts_asks_the_vision_role():
    answer = json.dumps(
        {
            "summary": "кадр",
            "parts": [
                {"kind": "person", "description": "девочка", "box": [0, 0, 0.5, 0.5]}
            ],
        }
    )
    router = FakeRouter(answer)
    analysis = await analyze_parts(router, _png(), max_parts=4)
    assert analysis.ok
    assert router.roles == ["vision_parts"]
    assert len(analysis.parts) == 1


async def test_a_broken_answer_is_asked_again():
    """Обрыв ответа — это обрыв шлюза, а не отказ модели: спросим ещё раз."""
    good = json.dumps(
        {
            "summary": "кадр",
            "parts": [
                {"kind": "person", "description": "девочка", "box": [0, 0, 0.5, 0.5]}
            ],
        }
    )
    router = SequenceRouter(['{"summary": "оборвалось на середин', good])
    analysis = await analyze_parts(router, _png(), max_parts=4, retries=1)
    assert analysis.ok
    assert router.calls == 2


async def test_a_broken_answer_is_not_asked_again_without_a_retry():
    """Без повтора кадр просто теряется: так дешевле, но глупее."""
    router = SequenceRouter(['{"summary": "оборвалось на середин'])
    analysis = await analyze_parts(router, _png(), max_parts=4)
    assert not analysis.ok
    assert router.calls == 1


def test_parts_are_saved_as_separate_images(db, picture_dir):
    """Каждая часть — отдельная картинка, связанная с исходным кадром."""
    data = _png()
    source_id = remember_source(db, data=data, source="test")
    result = remember_parts(
        db,
        data=data,
        parts=[
            Part(
                kind="person",
                name="2B",
                description="девочка в чёрном",
                box=(0.0, 0.0, 0.5, 0.5),
            )
        ],
        source="test",
        source_image_id=source_id,
    )
    assert len(result["saved"]) == 1
    saved = result["saved"][0]
    assert saved["image_id"] != source_id
    assert saved["kind"] == "person"
    link = db.execute(
        "SELECT kind, target_id FROM image_links WHERE image_id = ?",
        (saved["image_id"],),
    ).fetchone()
    assert link["kind"] == "part"
    assert link["target_id"] == source_id


def test_a_part_without_borders_is_skipped(db, picture_dir):
    """Без границ вырезать нечего, а выдумывать рамку вместо модели нельзя."""
    result = remember_parts(
        db,
        data=_png(),
        parts=[Part(kind="person", description="кто-то")],
        source="test",
    )
    assert result["saved"] == []
    assert result["skipped"][0]["reason"] == "модель не указала границы"


def test_the_same_frame_is_not_duplicated(db, picture_dir):
    """Повторный разбор того же кадра не плодит копии."""
    data = _png()
    first = remember_source(db, data=data, source="test")
    second = remember_source(db, data=data, source="test")
    assert first == second


async def test_the_tool_splits_a_picture_and_remembers_the_parts(db, picture_dir):
    """Инструмент image.parts: кадр разложен, части лежат в памяти."""
    from companion.tools.builtin import register_all
    from companion.tools.registry import Registry

    answer = json.dumps(
        {
            "summary": "нарисованная девочка",
            "parts": [
                {
                    "kind": "person",
                    "name": "2B",
                    "description": "девочка в чёрном платье",
                    "box": [0.0, 0.0, 0.5, 0.5],
                },
                {
                    "kind": "place",
                    "description": "городская улица",
                    "box": [0.5, 0.5, 1.0, 1.0],
                },
            ],
        },
        ensure_ascii=False,
    )
    router = FakeRouter(answer)
    picture = picture_dir / "art.png"
    picture.write_bytes(_png())
    tool = register_all(Registry()).get("image.parts")
    result = await tool.handler(
        url=str(picture),
        conn=db,
        ctx={
            "router": router,
            "policy": {"machine_observation": {"allowed": ["screenshot"]}},
        },
    )
    assert result["ok"] is True
    assert len(result["parts"]) == 2
    assert [part["kind"] for part in result["parts"]] == ["person", "place"]
    assert router.roles == ["vision_parts"]
    stored = db.execute("SELECT count(*) AS c FROM attachments").fetchone()["c"]
    # Исходный кадр и две части.
    assert stored == 3


async def test_a_tight_turn_does_not_spend_time_on_parts(db, picture_dir):
    """В ходе почти нет времени: разбор кадра ждёт, а человек — реплику.

    Разбор стоит минуту зрения. Если он запустится в конце хода, реплики не
    будет вовсе — а это ровно то, что Зера говорила в Discord: «я не успела
    ответить вовремя».
    """
    from companion.llm.budget import TurnBudget, use_budget
    from companion.tools.builtin import register_all
    from companion.tools.registry import Registry

    answer = json.dumps(
        {
            "summary": "кадр",
            "parts": [
                {"kind": "person", "description": "девочка", "box": [0.0, 0.0, 0.5, 0.5]}
            ],
        }
    )
    router = FakeRouter(answer)
    picture = picture_dir / "art.png"
    picture.write_bytes(_png())
    tool = register_all(Registry()).get("image.parts")
    budget = TurnBudget.seconds(5, label="discord:1")
    with use_budget(budget):
        result = await tool.handler(
            url=str(picture),
            conn=db,
            ctx={
                "router": router,
                "policy": {"machine_observation": {"allowed": ["screenshot"]}},
            },
        )
    assert result["ok"] is False
    assert "времени" in str(result.get("reason") or "")
    # Зрение не звали: кадр ждёт своего часа.
    assert router.roles == []


async def test_the_tool_asks_again_when_the_answer_is_broken(db, picture_dir):
    """В фоне повтор разрешён: обрезанный ответ — обычное дело у шлюза."""
    from companion.tools.builtin import register_all
    from companion.tools.registry import Registry

    good = json.dumps(
        {
            "summary": "кадр",
            "parts": [
                {"kind": "person", "description": "девочка", "box": [0.0, 0.0, 0.5, 0.5]}
            ],
        }
    )
    router = SequenceRouter(['{"summary": "оборвалось на середин', good])
    picture = picture_dir / "art.png"
    picture.write_bytes(_png())
    tool = register_all(Registry()).get("image.parts")
    result = await tool.handler(
        url=str(picture),
        conn=db,
        ctx={
            "router": router,
            "policy": {"machine_observation": {"allowed": ["screenshot"]}},
        },
    )
    assert result["ok"] is True
    assert router.calls == 2
