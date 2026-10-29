"""Выражение эмоций: все метки, все крайние случаи.

Проверка идёт по каждой метке списка: у каждой есть свой способ выразиться,
своя длина реплики и своя задержка. Метка, которой нет в списке, не должна
протекать в промпт как «чувство».
"""

from __future__ import annotations

from companion.config import ExpressionConfig, load_config
from companion.emotions.core import EMOTIONS, EmotionState
from companion.emotions.expression import (
    STYLE_VARIANTS,
    anti_repeat,
    compute_delay,
    limit_length,
    style_for,
)

CFG = load_config()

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


# --- пороги в конфиге ----------------------------------------------------------


def _expr(**overrides) -> ExpressionConfig:
    """Конфиг выражения с подменёнными порогами."""
    base = CFG.expression
    return ExpressionConfig(**{**base.__dict__, **overrides})


def test_the_config_carries_the_thresholds():
    """Пороги выражения приезжают из config.yaml, а не из кода."""
    expr = CFG.expression
    assert expr.anti_repeat_threshold >= 1
    assert expr.anti_repeat_window >= 1
    assert expr.min_sentences >= 1
    assert expr.max_sentences_by_label
    assert expr.channel_style.get("web")
    assert expr.delay_label_factors.get("обида", 0) > 1.0


def test_the_length_threshold_follows_the_config():
    """Смена порога в конфиге меняет длину реплики."""
    strict = _expr(max_sentences_by_label={"скука": 1})
    loose = _expr(max_sentences_by_label={"скука": 5})
    text = "Раз. Два. Три. Четыре. Пять."
    assert len(limit_length(text, _state("скука", 0.5), strict).split(". ")) == 1
    assert len(limit_length(text, _state("скука", 0.5), loose).split(". ")) == 5


def test_the_minimum_length_follows_the_config():
    """Ниже порога реплику не режем: половина фразы — не реплика."""
    expr = _expr(max_sentences_by_label={"скука": 2}, faint_penalty=5, min_sentences=2)
    text = "да. не буду врать"
    assert limit_length(text, _state("скука", 0.05), expr) == text


def test_the_channel_style_follows_the_config():
    """Формат канала приезжает из конфига, включая веб."""
    expr = _expr(channel_style={"web": "формат веба: только текст"})
    assert "формат веба" in style_for(_state("спокойно"), "web", expr)
    assert "формат веба" not in style_for(_state("спокойно"), "telegram", expr)


def test_the_intensity_bands_follow_the_config():
    """Полосы силы чувства — из конфига."""
    expr = _expr(intensity_bands=(0.5, 0.6, 0.7))
    assert "еле заметно" in style_for(_state("радость", 0.4), "web", expr)
    assert "сильно" in style_for(_state("радость", 0.8), "web", expr)


def test_the_anti_repeat_threshold_follows_the_config():
    """Порог повторов — из конфига: выше — реже срезает."""
    recent = ["я поняла"] * 4
    strict = _expr(anti_repeat_threshold=2)
    loose = _expr(anti_repeat_threshold=10)
    reply = "ну ладно. я поняла"
    assert anti_repeat(reply, recent, expr_cfg=strict) != reply
    assert anti_repeat(reply, recent, expr_cfg=loose) == reply


def test_the_delay_floor_follows_the_config():
    """Нижняя граница паузы — из конфига."""
    expr = _expr(delay_min_ms=2000)
    delay = compute_delay(_state("спокойно", 0.0), "", _Latency(), expr)
    assert delay >= 2000


def test_the_delay_factors_follow_the_config():
    """Метка меняет скорость по конфигу, а не по таблице в коде."""
    expr = _expr(delay_label_factors={"скука": 3.0, "радость": 0.1})
    bored = compute_delay(_state("скука", 0.5), "ок", _Latency(), expr)
    joyful = compute_delay(_state("радость", 0.5), "ок", _Latency(), expr)
    assert bored > joyful
