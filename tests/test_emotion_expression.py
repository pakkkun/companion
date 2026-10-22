"""Выражение эмоций: все метки, все крайние случаи.

Проверка идёт по каждой метке списка: у каждой есть свой способ выразиться,
своя длина реплики и своя задержка. Метка, которой нет в списке, не должна
протекать в промпт как «чувство».
"""

from __future__ import annotations

from companion.emotions.core import EMOTIONS, EmotionState
from companion.emotions.expression import (
    STYLE_VARIANTS,
    anti_repeat,
    compute_delay,
    limit_length,
    style_for,
)

# Метка, у которой нет своих вариантов: спокойствие — это отсутствие тона.
_WITHOUT_VARIANTS = {"спокойно"}


def _state(label: str, intensity: float = 0.5, reason: str = "он что-то сказал") -> EmotionState:
    return EmotionState(label=label, intensity=intensity, reason=reason)


# --- стиль --------------------------------------------------------------------


def test_every_emotion_has_a_style():
    """Каждая метка выражается: иначе состояние есть, а тона нет."""
    for label in EMOTIONS:
        style = style_for(_state(label), "web")
        assert style, label
        assert style != "ровно, по-человечески" or label in _WITHOUT_VARIANTS, label


def test_every_emotion_has_more_than_one_way_to_say_it():
    """Одно чувство — несколько выражений. Одна подсказка делала её роботом."""
    for label in EMOTIONS:
        if label in _WITHOUT_VARIANTS:
            continue
        assert len(STYLE_VARIANTS.get(label, ())) >= 2, label


def test_the_style_is_stable_between_turns():
    """Пока чувство то же, тон не должен мигать между ходами."""
    first = style_for(_state("обида", 0.6, "он не ответил"), "web")
    second = style_for(_state("обида", 0.6, "он не ответил"), "web")
    assert first == second


def test_a_different_reason_can_change_the_way_she_says_it():
    """Другой повод — другой тон, даже при той же метке."""
    styles = {
        style_for(_state("обида", 0.6, reason), "web")
        for reason in ("он не ответил", "он сказал грубость", "он забыл про меня")
    }
    assert len(styles) > 1


def test_the_strength_changes_the_tone():
    faint = style_for(_state("радость", 0.05), "web")
    strong = style_for(_state("радость", 0.9), "web")
    assert faint != strong
    assert "еле заметно" in faint
    assert "сильно" in strong


def test_the_channel_adds_its_format():
    assert "телеграфа" in style_for(_state("спокойно"), "telegram")
    assert "дискорда" in style_for(_state("спокойно"), "discord")


def test_an_unknown_label_does_not_break_the_style():
    style = style_for(_state("какая-то новая метка"), "web")
    assert style


# --- длина реплики ------------------------------------------------------------

_LONG = "Раз. Два. Три. Четыре. Пять. Шесть. Семь. Восемь."


def test_the_length_depends_on_the_emotion():
    bored = limit_length(_LONG, _state("скука", 0.5))
    warm = limit_length(_LONG, _state("тепло", 0.5))
    assert len(bored.split(". ")) < len(warm.split(". "))


def test_a_closed_feeling_stays_short_even_when_strong():
    """Сильная обида сжимает речь, а не разжимает её."""
    short = limit_length(_LONG, _state("обида", 0.9))
    assert len(short.split(". ")) <= 2


def test_a_strong_open_feeling_gets_room():
    long = limit_length(_LONG, _state("радость", 0.9))
    assert len(long.split(". ")) >= 6


def test_a_faint_feeling_is_shorter_than_usual():
    faint = limit_length(_LONG, _state("интерес", 0.1))
    usual = limit_length(_LONG, _state("интерес", 0.5))
    assert len(faint.split(". ")) < len(usual.split(". "))


def test_a_short_reply_is_untouched():
    assert limit_length("Ок.", _state("радость", 0.9)) == "Ок."


def test_every_emotion_keeps_a_reply_of_at_least_one_phrase():
    for label in EMOTIONS:
        text = limit_length(_LONG, _state(label, 0.9))
        assert text.strip(), label


# --- задержка -----------------------------------------------------------------


class _Latency:
    base_delay_ms = 900
    per_input_char_ms = 12
    arousal_weight = 0.35
    max_delay_ms = 6000


def test_the_delay_is_bounded():
    for label in EMOTIONS:
        delay = compute_delay(_state(label, 0.8), "сообщение", _Latency())
        assert 150 <= delay <= 6000, label


def test_a_hurt_emotion_answers_slower():
    """Обида — это пауза: человек думает, что сказать."""
    hurt = compute_delay(_state("обида", 0.8), "ок", _Latency())
    joy = compute_delay(_state("радость", 0.8), "ок", _Latency())
    assert hurt > joy


def test_a_long_message_takes_longer_to_read():
    short = compute_delay(_state("интерес", 0.5), "ок", _Latency())
    long = compute_delay(_state("интерес", 0.5), "х" * 400, _Latency())
    assert long > short


def test_a_different_delay_never_goes_below_the_floor():
    for label in EMOTIONS:
        delay = compute_delay(_state(label, 0.0), "", _Latency())
        assert delay >= 150, label


# --- свои слова ---------------------------------------------------------------


def test_anti_repeat_trims_a_repeated_ending():
    recent = ["ну да, я поняла"] * 8
    assert not anti_repeat("и я всё это поняла", recent).endswith("поняла")


def test_anti_repeat_keeps_a_fresh_ending():
    recent = ["ну да, я поняла"] * 8
    assert anti_repeat("совсем другое слово", recent) == "совсем другое слово"


def test_anti_repeat_without_history_changes_nothing():
    assert anti_repeat("обычная реплика", []) == "обычная реплика"
