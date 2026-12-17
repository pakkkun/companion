"""Retrieval удачной речи: опираться на свой опыт, а не на чужой шаблон."""

from __future__ import annotations

import json
from pathlib import Path

from companion.cognition.speech import SpeechPlan, log_fidelity
from companion.cognition.speech_memory import (
    collect_examples,
    render_examples,
    retrieve_examples,
)
from companion.db.db import connect, init_db


def _fill(conn) -> None:
    good = SpeechPlan(intent="answer", focus="обида", tone="тепло", uncertainty=0.5)
    log_fidelity(
        conn,
        plan=good,
        reply="Кажется, обида есть, но я хочу понять тебя.",
        channel="web",
        chat_id="c1",
    )
    bad = SpeechPlan(intent="answer", focus="радость", uncertainty=0.5)
    log_fidelity(conn, plan=bad, reply="Понятно.", channel="web", chat_id="c1")


def test_collect_keeps_only_good_replies(tmp_path: Path):
    conn = connect(tmp_path / "speech_memory.db")
    init_db(conn)
    try:
        _fill(conn)
        examples = collect_examples(conn)
        assert len(examples) == 1
        assert examples[0].focus == "обида"
    finally:
        conn.close()


def test_retrieve_finds_similar_successful_expression(tmp_path: Path):
    conn = connect(tmp_path / "speech_memory.db")
    init_db(conn)
    try:
        _fill(conn)
        plan = SpeechPlan(intent="answer", focus="обида", tone="тепло", uncertainty=0.5)
        found = retrieve_examples(conn, plan)
        assert len(found) == 1
        assert found[0]["similarity"] >= 0.4
        assert "хочу понять" in found[0]["reply"]
        assert render_examples(found)
    finally:
        conn.close()


def test_retrieve_returns_nothing_for_unrelated_topic(tmp_path: Path):
    conn = connect(tmp_path / "speech_memory.db")
    init_db(conn)
    try:
        _fill(conn)
        plan = SpeechPlan(intent="act", focus="совершенно другая тема", tone="холодно")
        assert retrieve_examples(conn, plan) == []
    finally:
        conn.close()


def test_invented_biography_never_becomes_a_good_speech_example(tmp_path: Path):
    conn = connect(tmp_path / "speech_memory.db")
    init_db(conn)
    try:
        log_fidelity(
            conn,
            plan=SpeechPlan(intent="answer", focus="рисование"),
            reply="Я рисовала весь день и закончила картину.",
        )
        assert collect_examples(conn) == []
    finally:
        conn.close()


def test_old_successful_record_is_rechecked_with_current_detector(tmp_path: Path):
    conn = connect(tmp_path / "speech_memory.db")
    init_db(conn)
    try:
        payload = {
            "plan": SpeechPlan(intent="answer", focus="рисование").to_dict(),
            "reply": "Я рисовала весь день.",
            "report": {"score": 1.0, "warnings": []},
            "ts": 1.0,
        }
        conn.execute(
            "INSERT INTO machine_observations(ts, kind, payload) "
            "VALUES (datetime('now'), 'speech_fidelity', ?)",
            (json.dumps(payload, ensure_ascii=False),),
        )
        assert collect_examples(conn) == []
    finally:
        conn.close()


def test_past_activity_is_not_transferred_to_a_new_context(tmp_path: Path):
    conn = connect(tmp_path / "speech_memory.db")
    init_db(conn)
    try:
        past = SpeechPlan(
            intent="answer",
            focus="рисование",
            activities=("рисовала на холсте",),
        )
        log_fidelity(
            conn,
            plan=past,
            reply="Я рисовала на холсте; рисование меня успокоило.",
        )
        assert retrieve_examples(conn, past)
        present = SpeechPlan(intent="answer", focus="рисование")
        assert retrieve_examples(conn, present) == []
    finally:
        conn.close()


def test_empty_history_is_quiet(tmp_path: Path):
    conn = connect(tmp_path / "speech_memory.db")
    init_db(conn)
    try:
        plan = SpeechPlan(intent="answer", focus="обида")
        assert retrieve_examples(conn, plan) == []
    finally:
        conn.close()
