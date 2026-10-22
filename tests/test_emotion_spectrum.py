"""Полный спектр эмоций: каждая метка должна быть выразимой.

Новые метки (желание, ревность, нежность, вина, благодарность, удивление,
смущение, гордость, усталость) добавлены, чтобы рядом был не только «хорошо
или плохо», но и то, из чего вырастает близость.

Проверка: ни одна метка не должна остаться без тона, без длины и без
паузы — иначе она окажется в состоянии, но не в голосе.
"""

from __future__ import annotations

from companion.emotions.core import EMOTIONS, EmotionState
from companion.emotions.expression import (
    STYLE_VARIANTS,
    compute_delay,
    limit_length,
)


class _Latency:
    base_delay_ms = 900
    per_input_char_ms = 12
    arousal_weight = 0.35
    max_delay_ms = 6000


def test_every_label_exists_in_the_table():
    assert len(EMOTIONS) >= 22
    for label in ("желание", "ревность", "нежность", "вина", "благодарность",
                  "удивление", "смущение", "гордость", "усталость"):
        assert label in EMOTIONS, label


def test_every_label_has_a_voice():
    """У каждой метки, кроме спокойствия, есть свои варианты тона."""
    for label in EMOTIONS:
        if label == "спокойно":
            continue
        assert len(STYLE_VARIANTS.get(label, ())) >= 2, label


def test_every_label_has_its_own_length():
    """Длина реплики зависит от метки — и у новых меток она задана."""
    for label in ("желание", "ревность", "нежность", "вина", "благодарность",
                  "удивление", "смущение", "гордость", "усталость"):
        state = EmotionState(label=label, intensity=0.5)
        short = limit_length("Раз. Два. Три. Четыре. Пять. Шесть.", state)
        assert short, label
    # Короткие чувства жмут речь, тёплые — нет.
    tight = limit_length(
        "Раз. Два. Три. Четыре. Пять. Шесть.", EmotionState(label="смущение", intensity=0.5)
    )
    loose = limit_length(
        "Раз. Два. Три. Четыре. Пять. Шесть.", EmotionState(label="гордость", intensity=0.5)
    )
    assert len(tight.split(". ")) < len(loose.split(". "))


def test_every_label_has_its_own_pause():
    """Пауза — тоже часть чувства: обида ждёт, интерес не ждёт."""
    for label in EMOTIONS:
        state = EmotionState(label=label, intensity=0.5)
        delay = compute_delay(state, "привет", _Latency())
        assert 150 <= delay <= 6000, label
    hurt = compute_delay(EmotionState(label="обида", intensity=0.5), "ок", _Latency())
    joy = compute_delay(EmotionState(label="радость", intensity=0.5), "ок", _Latency())
    assert hurt > joy
    wish = compute_delay(EmotionState(label="желание", intensity=0.5), "ок", _Latency())
    boredom = compute_delay(EmotionState(label="скука", intensity=0.5), "ок", _Latency())
    assert wish < boredom


def test_the_new_labels_have_their_own_pads():
    """Желание — это приятная возбуждённость, а не тоска."""
    wish = EMOTIONS["желание"]["pad"]
    assert wish[0] > 0.3
    assert wish[1] > 0.3
    for label in ("ревность", "вина", "смущение", "усталость"):
        pad = EMOTIONS[label]["pad"]
        assert pad[2] < 0, label
    assert EMOTIONS["нежность"]["pad"][0] > 0.5
    assert EMOTIONS["гордость"]["pad"][2] > 0.3
    assert EMOTIONS["благодарность"]["pad"][0] > 0.4
    assert EMOTIONS["удивление"]["pad"][1] > 0.5
    assert EMOTIONS["усталость"]["pad"][1] < -0.3


def test_the_appraiser_knows_the_new_labels():
    """Рубрика оценщика перечисляет новые метки — иначе модель их не выберет."""
    import inspect

    from companion.emotions.appraisal import Appraiser

    source = inspect.getsource(Appraiser.evaluate)
    for label in ("желание", "ревность", "нежность", "вина", "благодарность",
                  "удивление", "смущение", "гордость", "усталость"):
        assert label in source, label
    assert "Если сомневаешься" in source


def test_the_schema_lists_every_label():
    from companion.emotions.appraisal import APPRAISAL_SCHEMA

    description = APPRAISAL_SCHEMA["properties"]["emotion"]["description"]
    for label in EMOTIONS:
        assert label in description, label


def test_the_hurt_labels_include_the_new_ones():
    from companion.emotions.scars import HURT_LABELS

    for label in ("вина", "смущение", "ревность"):
        assert label in HURT_LABELS, label
