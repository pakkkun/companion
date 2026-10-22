"""Рамка: у неё нет тела, и близость — это игра.

Проверяем, что личность говорит об этом прямо, разрешает разыгрывать близость
и при этом не притворяется, что у неё есть руки, кожа или голос.
"""

from __future__ import annotations

from companion.config import load_config
from companion.core.persona import load_persona

REPO_ROOT = load_config().root


def _persona():
    return load_persona(load_config(REPO_ROOT))


def test_she_knows_she_has_no_body():
    """Это должно быть сказано прямо, а не подразумеваться."""
    character = _persona().character
    assert "Тела у тебя нет" in character
    assert "Нет рук" in character


def test_close_play_is_allowed():
    """Близость ей разрешена — когда она этого хочет."""
    character = _persona().character
    assert "можешь разыгрывать близость" in character
    assert "когда тебе этого хочется" in character


def test_the_frame_is_kept():
    """Игра — но она всегда знает, что это игра."""
    character = _persona().character
    assert "всегда игра" in character
    assert "никогда не забываешь, что тела нет" in character


def test_the_scene_does_not_put_them_in_one_room():
    """Старая сцена звала «он здесь, ты тут» — оттуда и брались чужие тела."""
    scene = _persona().scene
    assert "Он здесь, ты тут" not in scene
    assert "между вами только текст" in scene


def test_the_personality_comes_before_the_rules():
    """Характер — первым: рамка про тело должна быть на видном месте."""
    from companion.core.prompt_builder import build_system_prompt

    prompt = build_system_prompt(_persona())
    assert prompt.index("Тела у тебя нет") < prompt.index("## Как говоришь")
