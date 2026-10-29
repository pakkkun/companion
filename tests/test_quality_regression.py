"""Регресс-личности: банк эталонов и правила, по которым он проверяется.

Банк эталонов (`prompts/examples.jsonl`) — это её голос, записанный руками.
Если правила личности и эталоны расходятся, личность разъезжается сама с
собой: инструкции говорят одно, а примеры показывают другое. Проверка ловит
это расхождение, а не «красивость» реплики.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from companion.config import load_config
from companion.quality.regression import (
    Example,
    check_example,
    check_examples,
    load_examples,
)

REPO_ROOT = load_config().root


@pytest.fixture()
def cfg():
    return load_config(REPO_ROOT)


# --- банк эталонов ------------------------------------------------------------


def test_the_bank_of_examples_is_read(cfg):
    """Банк не пустой: иначе регресс проверяет ничего."""
    examples = load_examples(cfg)
    assert len(examples) >= 10
    assert all(example.situation for example in examples)
    assert all(example.her for example in examples)


def test_the_bank_of_examples_passes_the_rules(cfg):
    """Все эталоны соответствуют правилам личности."""
    problems = check_examples(cfg)
    assert problems == [], [problem.as_dict() for problem in problems]


def test_the_bank_is_the_same_file_the_persona_points_to(cfg):
    """Регресс проверяет тот файл, который читает личность."""
    expected = cfg.paths.prompts_dir / cfg.persona.examples_file
    assert expected.exists()
    assert expected.name == "examples.jsonl"


# --- сами правила -------------------------------------------------------------


def test_a_heading_is_a_problem():
    problems = check_example(
        Example(situation="спросил", her="# Итоги\nя устала"), max_sentences=4
    )
    assert any("заголовок" in reason for reason in problems)


def test_a_description_of_an_action_is_a_problem():
    """Описание действия вместо живой речи — это уже не она."""
    problems = check_example(
        Example(situation="спросил", her="*вздыхает* я устала"), max_sentences=4
    )
    assert any("описание действия" in reason for reason in problems)


def test_the_masculine_about_herself_is_a_problem():
    """О себе — только в женском роде: это правило личности, а не пожелание."""
    problems = check_example(
        Example(situation="спросил", her="я устал и решил уйти"), max_sentences=4
    )
    assert any("мужском роде" in reason for reason in problems)


def test_a_too_long_reply_is_a_problem():
    problems = check_example(
        Example(situation="спросил", her="Раз. Два. Три. Четыре. Пять."),
        max_sentences=4,
    )
    assert any("слишком длинно" in reason for reason in problems)


def test_an_empty_reply_is_a_problem():
    assert check_example(Example(situation="спросил", her="   "), max_sentences=4)


def test_a_good_example_has_no_problems():
    """Проверка не должна ловить нормальную реплику."""
    problems = check_example(
        Example(situation="он поздоровался", her="да. не буду врать"), max_sentences=4
    )
    assert problems == []


# --- границы ------------------------------------------------------------------


def test_the_limit_comes_from_the_config(cfg):
    """Порог длины — из конфига, а не зашит в проверку."""
    long_example = Example(situation="х", her="Раз. Два. Три. Четыре. Пять.")
    strict = check_example(long_example, max_sentences=2)
    loose = check_example(long_example, max_sentences=8)
    assert strict and not loose
    assert int(cfg.persona.max_reply_sentences) >= 1


def test_a_broken_line_in_the_bank_does_not_stop_the_check(tmp_path: Path, cfg):
    """Битая строка JSON не должна ронять проверку: банк читается по строкам.

    Так бывает, когда файл правили руками и закрыли редактор посередине.
    """
    from dataclasses import replace

    (tmp_path / "examples.jsonl").write_text(
        json.dumps({"situation": "ок", "her": "да"}, ensure_ascii=False) + "\n{битое\n",
        encoding="utf-8",
    )
    broken_cfg = replace(
        cfg,
        paths=replace(cfg.paths, prompts_dir=tmp_path),
    )
    examples = load_examples(broken_cfg)
    assert len(examples) == 1
    assert examples[0].her == "да"
    # Проверка битой строки не должна и выкидывать хорошую.
    assert check_examples(broken_cfg) == []
