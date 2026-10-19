"""Проверки эмоционального ядра: кинетика должна быть предсказуемой."""

from __future__ import annotations

import time

from companion.config import load_config
from companion.emotions.core import EMOTIONS, EmotionCore, EmotionState, heuristic_deltas

REPO_ROOT = load_config().root


def make_core() -> EmotionCore:
    return EmotionCore(load_config(REPO_ROOT).emotions)


def test_small_event_does_not_change_state():
    """Мелочь не должна перекрашивать состояние: для этого есть порог интенсивности."""
    core = make_core()
    now = time.time()
    tiny = core.apply_event(
        EmotionState(label="спокойно"), (0.9, 0.9, 0.9), "радость", 0.05, "он чихнул", now
    )
    huge = core.apply_event(
        EmotionState(label="спокойно"),
        (0.9, 0.9, 0.9),
        "радость",
        0.9,
        "он сказал что гордится ею",
        now,
    )

    assert tiny.label == "спокойно", "мелочь не должна менять метку"
    assert huge.label == "радость"
    # и сдвигает состояние заметно слабее, чем крупное событие
    assert (huge.pleasure - tiny.pleasure) > 0.4


def test_response_curve_is_monotonic():
    core = make_core()
    values = [core.intensity_for(s) for s in (0.1, 0.3, 0.5, 0.7, 0.9)]
    assert values == sorted(values)
    assert values[-1] > values[0]


def test_big_event_is_strong():
    core = make_core()
    assert core.intensity_for(0.95) > 0.8


def test_decay_pulls_state_to_baseline():
    core = make_core()
    state = EmotionState(pleasure=1.0, arousal=1.0, dominance=1.0, label="радость", intensity=1.0)
    state.updated_at = time.time() - 3600  # час назад
    decayed = core.decay(state, time.time())
    assert decayed.pleasure < 1.0
    assert decayed.intensity < 1.0


def test_grudge_does_not_decay_by_time():
    core = make_core()
    state = EmotionState(label="обида", intensity=0.6)
    state.updated_at = time.time() - 3600 * 24 * 5  # пять дней
    decayed = core.decay(state, time.time())
    assert decayed.intensity > 0.5, "обида не должна сама по себе отпускать"


def test_apply_event_moves_state_in_expected_direction():
    core = make_core()
    now = time.time()
    moved = core.apply_event(EmotionState(), (0.5, 0.4, 0.2), "радость", 0.8, "он похвалил её", now)
    assert moved.pleasure > 0.1
    assert moved.label == "радость"


def test_mirroring_moves_but_does_not_copy():
    core = make_core()
    mirrored = core.mirror(EmotionState(), user_arousal=1.0, user_valence=1.0, now=time.time())
    assert mirrored.arousal > 0.0
    assert mirrored.arousal < 1.0, "она не должна становиться копией собеседника"


def test_night_baseline_is_calmer():
    core = make_core()
    _, night, _ = core.baseline_for_hour(3)
    _, morning, _ = core.baseline_for_hour(8)
    assert night < morning


def test_heuristics_cover_common_cases():
    assert heuristic_deltas("спасибо, ты классная")[1] == "радость"
    assert heuristic_deltas("бесишь меня уже")[1] == "раздражение"


def test_all_emotions_have_parameters():
    assert "обида" in EMOTIONS
    assert all("pad" in spec and "tau" in spec for spec in EMOTIONS.values())
