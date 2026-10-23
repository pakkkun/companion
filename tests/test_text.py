"""Обрезка текста: по границе фразы, а не по середине слова.

Обрезанный посередине текст читается как поломка. Это было видно в промпте:
строка «чем занималась» обрывалась на полуслове, и модель принимала обрыв
за конец мысли.
"""

from __future__ import annotations

from companion.text import clamp, clip, looks_english, mostly_russian


def test_short_text_is_untouched():
    assert clamp("коротко", 100) == "коротко"


def test_cut_keeps_whole_sentence():
    text = "Он написал «даже тут?». Значит, тревога снята. Я рада."
    out = clamp(text, 40)
    assert out.endswith("…")
    # Обрыв ровно по концу предложения: следующая фраза не начата.
    assert out == "Он написал «даже тут?».…"


def test_cut_prefers_sentence_end_over_comma():
    text = "Значит, тревога снята. Я рада."
    out = clamp(text, 25)
    # Запятая внутри фразы — слабая граница, конец предложения — сильная.
    assert out == "Значит, тревога снята.…"


def test_cut_never_splits_a_word():
    text = "ты уже слышишь увидишь с открытым редактором и ни одного окна, закрой и ляг"
    out = clamp(text, 40)
    assert "увидишь" not in out.split("…")[0][-10:]
    assert out.endswith("…")
    # Обрыв по пробелу: последнее слово целое.
    assert " " not in out[:-1].split(" ")[-1]


def test_cut_marks_that_text_continues():
    """Многоточие — это сигнал: текст обрезан, а не такой."""
    out = clamp("а" * 500, 100)
    assert out.endswith("…")
    assert len(out) <= 101


def test_clip_keeps_the_beginning():
    out = clip("а" * 500, 100)
    assert out.startswith("а")
    assert out.endswith("…")


def test_english_plan_is_recognised():
    """«Need to look at screen…» — не её голос, а внутренний план модели."""
    assert looks_english("Need to look at screen to find the button, then click and type.")
    assert looks_english("He says check how the agent is doing. It is on request.")
    assert not looks_english("Хорошо, сейчас посмотрю экран и скажу, что вижу.")


def test_russian_with_english_names_is_still_russian():
    assert not looks_english("Открыла Discord и канал #болото — там всё как обычно.")
    assert mostly_russian("продолжай")
    assert not mostly_russian("continue please")
