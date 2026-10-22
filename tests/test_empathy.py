"""Чтение людей: чужие эмоции по тексту, его состояние и память о предпочтениях."""

from __future__ import annotations

import sqlite3

import pytest

from companion.config import load_config
from companion.core.prompt_builder import ContextBundle
from companion.db.db import connect, init_db
from companion.empathy import (
    detect_his_state,
    detect_preferences,
    his_state_line,
    load_preferences,
    people_line,
    preferences_line,
    read_people,
    remember_preferences,
    support_hint,
)
from companion.tools.builtin import register_all
from companion.tools.gateway import ToolGateway
from companion.tools.registry import Registry

REPO_ROOT = load_config().root


@pytest.fixture()
def db(tmp_path):
    conn = connect(tmp_path / "e.db")
    init_db(conn)
    yield conn
    conn.close()


class FakeRouter:
    """Роутер-заглушка: чтение людей должно работать и без сети."""

    def __init__(self, answer: dict | None = None, fail: bool = False) -> None:
        self.answer = answer or {"people": []}
        self.fail = fail
        self.calls = 0

    async def structured(self, role, messages, schema, params=None):  # noqa: ANN001
        self.calls += 1
        if self.fail:
            raise TimeoutError("модель молчит")
        return self.answer


# --- чтение людей по тексту ---------------------------------------------------


@pytest.mark.asyncio()
async def test_reads_grief_from_actions():
    """Эмоция читается по поступку, а не по настроению в тексте."""
    people, via = await read_people("Он плакал весь вечер и не говорил ни слова.")
    assert via == "heuristic"
    assert people, "простое действие должно читаться"
    assert people[0].emotion == "грусть"
    assert people[0].who == "он"


@pytest.mark.asyncio()
async def test_reads_two_characters_in_one_scene():
    """Персонажи романа — тоже люди: у каждого своё состояние."""
    people, _ = await read_people("Аня плакала, а Борис сжал кулаки и отвернулся.")
    states = {person.who: person.emotion for person in people}
    assert states == {"Аня": "грусть", "Борис": "злость"}


@pytest.mark.asyncio()
async def test_reads_shame_by_blushing():
    people, _ = await read_people("Она покраснела и заикалась, не глядя в глаза.")
    assert people[0].emotion == "стыд"


@pytest.mark.asyncio()
async def test_model_reads_people_when_available():
    router = FakeRouter(
        {
            "people": [
                {
                    "who": "рассказчик",
                    "emotion": "тревога",
                    "intensity": 0.6,
                    "evidence": "он считал шаги",
                }
            ]
        }
    )
    people, via = await read_people("Он считал шаги под дверью.", router=router)
    assert via == "model"
    assert people[0].emotion == "тревога"
    assert router.calls == 1


@pytest.mark.asyncio()
async def test_model_failure_falls_back_to_words():
    router = FakeRouter(fail=True)
    people, via = await read_people("Он плакал.", router=router)
    assert via == "heuristic"
    assert people


@pytest.mark.asyncio()
async def test_unknown_emotion_from_model_is_dropped():
    """Метки, которых у нас нет, — это не повод выдумывать своё."""
    router = FakeRouter({"people": [{"who": "он", "emotion": "восторг", "intensity": 0.9}]})
    people, via = await read_people("Он хлопнул дверью.", router=router)
    assert via == "heuristic"
    assert people == []


@pytest.mark.asyncio()
async def test_people_line_reads_as_sentence():
    people, _ = await read_people("Аня плакала.")
    assert "Аня" in people_line(people)
    assert people_line([]) == ""


# --- его состояние ------------------------------------------------------------


class Judge:
    """Оценщик-заглушка: ответ модели о его состоянии."""

    def __init__(self, his_emotion: str = "", his_intensity: float = 0.0) -> None:
        self.his_emotion = his_emotion
        self.his_intensity = his_intensity

    async def structured(self, role, messages, schema, params=None):  # noqa: ANN001
        return {
            "event": "признание",
            "significance": 0.6,
            "emotion": "тревога",
            "intensity_hint": 0.5,
            "valence": -0.4,
            "arousal": 0.2,
            "dominance": -0.2,
            "reason": "он открылся",
            "his_emotion": self.his_emotion,
            "his_intensity": self.his_intensity,
        }


@pytest.mark.asyncio()
async def test_model_label_without_intensity_gets_a_real_scale():
    """Метку назвали, силу — нет: оцениваем сами, иначе в промпт уйдёт «чуть-чуть»."""
    from companion.emotions.appraisal import Appraiser

    appraisal = await Appraiser(Judge("грусть")).evaluate("мне сегодня очень тяжело")
    assert appraisal.his_label == "грусть"
    assert appraisal.his_intensity >= 0.5


@pytest.mark.asyncio()
async def test_model_intensity_is_kept_when_given():
    from companion.emotions.appraisal import Appraiser

    appraisal = await Appraiser(Judge("грусть", 0.8)).evaluate("мне сегодня очень тяжело")
    assert appraisal.his_label == "грусть"
    assert appraisal.his_intensity == 0.8


@pytest.mark.asyncio()
async def test_heuristic_reads_him_when_the_model_is_silent():
    from companion.emotions.appraisal import Appraiser

    appraisal = await Appraiser(Judge()).evaluate("мне сегодня очень тяжело")
    assert appraisal.his_label == "грусть"
    assert appraisal.his_intensity > 0


@pytest.mark.asyncio()
async def test_empty_model_reason_falls_back_to_his_words():
    """Поле повода обязательное, но модель иногда оставляет его пустым.

    Тогда под новой меткой оставался старый повод — «облегчение; он давно не
    пишет», — и в панели это читалось как ложь.
    """
    from companion.emotions.appraisal import Appraiser

    class _SilentReasonJudge(Judge):
        async def structured(self, role, messages, schema, params=None):  # noqa: ANN001
            data = await super().structured(role, messages, schema, params)
            data["reason"] = ""
            return data

    appraisal = await Appraiser(_SilentReasonJudge()).evaluate("спасибо, ты классная")
    assert appraisal.source == "model"
    assert appraisal.reason, "повод не должен оставаться пустым"
    # Эвристика выбирает одну из формулировок наугад — проверяем весь набор.
    assert any(
        word in appraisal.reason for word in ("приятн", "похвалил", "порадовал")
    ), appraisal.reason


def test_his_state_is_read_from_words():
    label, strength = detect_his_state("мне сегодня очень тяжело")
    assert label == "грусть"
    assert strength > 0
    assert detect_his_state("всё нормально") == ("", 0.0)


def test_support_hint_is_empty_for_ordinary_state():
    assert support_hint("спокойно") == ""
    assert "не бодри" in support_hint("грусть").lower()


def test_his_state_line_tells_how_to_be():
    line = his_state_line("грусть", 0.7)
    assert "грусть" in line
    assert "не бодри" in line.lower()
    assert his_state_line("", 0.0) == ""
    assert his_state_line("грусть", 0.1) == ""


# --- память о предпочтениях ----------------------------------------------------


def test_preferences_are_remembered_once(db: sqlite3.Connection):
    text = "не советуй мне, просто послушай"
    detected = detect_preferences(text)
    assert detected

    fresh = remember_preferences(db, text)
    assert fresh == detected
    assert remember_preferences(db, text) == [], "повтор не должен плодить записи"
    assert load_preferences(db) == detected

    rows = db.execute("SELECT COUNT(*) AS c FROM facts WHERE text LIKE 'он просит%'").fetchone()
    assert rows["c"] == len(detected)


def test_preferences_line_is_readable():
    line = preferences_line(["когда ему плохо, не давать советов"])
    assert "не давать советов" in line
    assert preferences_line([]) == ""


def test_prompt_carries_his_state_and_preferences():
    bundle = ContextBundle(
        his="Что он, по-твоему, сейчас чувствует: грусть (заметно).",
        preferences="Он говорил, как с ним обращаться: не давать советов.",
    )
    text = bundle.as_text()
    assert "грусть" in text
    assert "не давать советов" in text


# --- инструмент ----------------------------------------------------------------


@pytest.mark.asyncio()
async def test_tool_reads_people(db: sqlite3.Connection):
    gateway = ToolGateway(
        register_all(Registry()), load_config(REPO_ROOT).tool_policy, db
    )
    result = await gateway.execute(
        "emotions.read",
        {"text": "Аня плакала, а Борис сжал кулаки.", "source": "отрывок из романа"},
        channel="web",
    )
    assert result.ok is True
    value = result.value
    assert value["ok"] is True
    assert value["people"]
    assert value["dominant"]["emotion"] in {"грусть", "злость"}
    assert value["summary"]

    row = db.execute("SELECT * FROM activities WHERE target='empathy'").fetchone()
    assert row is not None, "прочитанное должно попасть в журнал"
