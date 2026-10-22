"""Хвост эмоций: злость и грусть должны быть достижимы.

Проверяем три вещи: рубрику оценщика (она различает близкие метки), грусть по
его словам о потере и стыд за собственную небрежность в базе знаний.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from companion.config import load_config
from companion.db.db import connect, init_db
from companion.emotions.appraisal import APPRAISAL_SCHEMA, Appraiser
from companion.emotions.core import EmotionCore, EmotionState
from companion.emotions.life import (
    LIFE_EVENTS,
    apply_life_event,
    mentions_loss,
)

REPO_ROOT = load_config().root


@pytest.fixture()
def db(tmp_path: Path):
    conn = connect(tmp_path / "t.db")
    init_db(conn)
    yield conn
    conn.close()


@pytest.fixture()
def core():
    return EmotionCore(load_config(REPO_ROOT).emotions)


# --- рубрика ------------------------------------------------------------------


def test_the_schema_allows_the_tail():
    labels = APPRAISAL_SCHEMA["properties"]["emotion"]["description"]
    for label in ("злость", "обида", "раздражение", "грусть", "стыд"):
        assert label in labels


def test_the_rubric_text_lists_the_tail():
    """Рубрика — в промпте оценки: в ней каждая метка объяснена."""
    import inspect

    source = inspect.getsource(Appraiser.evaluate)
    for label in ("злость", "обида", "раздражение", "грусть", "стыд", "тревога"):
        assert label in source, label


# --- грусть -------------------------------------------------------------------


def test_his_loss_is_grief():
    """Его потеря — это и её грусть: по его словам, а не по капризу модели."""
    state = apply_life_event(
        EmotionCore(load_config(REPO_ROOT).emotions),
        None,
        EmotionState(),
        "его_потеря",
        scale=0.8,
    )
    assert state.label == "грусть"


def test_the_loss_words_are_narrow():
    assert mentions_loss("у него вчера умерла кошка")
    assert mentions_loss("мама скончалась")
    assert not mentions_loss("босс убит, я взял лут")
    assert not mentions_loss("найди что-нибудь новое по Darkest Dungeon")


def test_the_loss_event_exists_in_the_table():
    assert "его_потеря" in LIFE_EVENTS
    assert LIFE_EVENTS["его_потеря"].label == "грусть"


# --- стыд за свой мусор -------------------------------------------------------


def test_her_own_mess_is_shame():
    """Много её собственных записей оказалось мусором — это стыд."""
    state = apply_life_event(
        EmotionCore(load_config(REPO_ROOT).emotions), None, EmotionState(), "стыд", scale=1.0
    )
    assert state.label == "стыд"


def test_the_tidy_threshold_is_sane():
    from companion.autonomy.loop import LIFE_TIDY_COOLDOWN, LIFE_TIDY_SHAME_COUNT

    assert LIFE_TIDY_SHAME_COUNT >= 3
    assert LIFE_TIDY_COOLDOWN >= 60


# --- достижимость -------------------------------------------------------------


def test_every_negative_emotion_has_a_way_in():
    """У каждой метки хвоста должен быть хотя бы один путь."""
    labels = {event.label for event in LIFE_EVENTS.values()}
    for label in ("тревога", "обида", "раздражение", "скука", "стыд", "грусть"):
        assert label in labels, label
    # злость приходит от оценки модели — отдельной рубрикой.
    assert "злость" in APPRAISAL_SCHEMA["properties"]["emotion"]["description"]
