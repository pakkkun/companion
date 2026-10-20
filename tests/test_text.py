"""Обрезка текста: по границе фразы, а не по середине слова.

Обрезанный посередине текст читается как поломка. Это было видно в промпте:
строка «чем занималась» обрывалась на полуслове, и модель принимала обрыв
за конец мысли.
"""

from __future__ import annotations

from companion.text import clamp, clip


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
