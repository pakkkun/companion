"""Очистка речи от служебного markdown и проверка памяти."""

from __future__ import annotations

import sqlite3

import pytest

from companion.db.db import connect, init_db
from companion.emotions.expression import clean_chat_text
from companion.memory import store
from companion.memory.retrieve import retrieve


@pytest.fixture()
def db(tmp_path):
    conn = connect(tmp_path / "x.db")
    init_db(conn)
    yield conn
    conn.close()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("```\nX O X\n```", ""),
        ("| a | b |\n|---|---|\n| 1 | 2 |", ""),
        ("# Заголовок\nтекст", "Заголовок\nтекст"),
        ("обычный ответ", "обычный ответ"),
    ],
)
def test_clean_chat_text(raw: str, expected: str):
    assert clean_chat_text(raw) == expected


def test_facts_fallback_when_nothing_found(db: sqlite3.Connection):
    """Если по запросу пусто, она всё равно знает базовый профиль."""
    store.add_fact(db, "он любит крестики-нолики", subject="user", importance=0.8)  # его вкус, не наша игра
    found = retrieve(db, "что ты знаешь про меня", limit=5)
    assert any("крестики" in fragment.text for fragment in found)


def test_pinned_facts_win(db: sqlite3.Connection):
    store.add_fact(db, "обычный факт", importance=0.3)
    store.add_fact(db, "его зовут Саша", importance=0.4, pinned=True)
    found = retrieve(db, "совершенно другой запрос", limit=3)
    assert found[0].kind == "fact"


def test_her_own_activities_become_recallable(db: sqlite3.Connection):
    """«Чем ты занималась» должно искаться в журнале, а не выдумываться."""
    store.record_activity(
        db, kind="self", target="web.read_news", result="nplus1, хабр", note="сама, без просьбы"
    )
    found = retrieve(db, "чем ты занималась вчера", limit=5)
    mine = [f for f in found if f.kind == "activity"]
    assert mine, "её собственные дела должны попадать в память"
    assert "читала новости" in mine[0].text
    assert "nplus1" in mine[0].text


def test_recent_activity_is_remembered_even_without_a_match(db: sqlite3.Connection):
    """На «а ты?» у неё должно быть что вспомнить, даже если слово не совпало."""
    store.record_activity(db, kind="self", target="web.read_news", result="читала про Elden Ring")
    found = retrieve(db, "а ты?", limit=5)
    assert any(f.kind == "activity" and "читала" in f.text for f in found)


def test_journal_entries_read_like_a_day_not_a_dump():
    """Итог занятия должен быть текстом, а не python-repr словаря."""
    from companion.autonomy.activities import describe_activity, summarize_result

    assert summarize_result({"source": "tass", "items": ["В области", "Погиб"]}) == (
        "источник: tass; В области, Погиб"
    )
    assert summarize_result("проиграла 12 ходов") == "проиграла 12 ходов"
    assert len(summarize_result("а" * 400, limit=30)) == 31  # с многоточием

    # старые строки журнала — это ровно то, что писал прошлый код: str(dict)
    old = str({"source": "habr", "items": ["Вебинар: Kotlin", "Ещё"]})
    line = describe_activity("web.read_news", old)
    assert "{" not in line and "читала новости" in line
    assert "habr" in line and "Вебинар" in line

    # а вот так выглядит реально обрезанная запись из прошлой версии журнала
    broken = str({"source": "tass", "items": ["В Белгородской области при атаке", "Погиб"]})[:60]
    salvaged = describe_activity("web.read_news", broken)
    assert "{" not in salvaged
    assert "читала новости" in salvaged and "В Белгородской" in salvaged

    assert describe_activity("web.read_news", "читала про Elden Ring") == (
        "читала новости: читала про Elden Ring"
    )
    assert describe_activity("initiative", "") == "написала первой"
