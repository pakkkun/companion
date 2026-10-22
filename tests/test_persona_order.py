"""Личность в приоритете перед правилами.

Порядок промпта — часть работы: характер читается первым, голос (примеры) —
последним. Проверяется на настоящем файле личности, а не на заглушке.
"""

from __future__ import annotations

from companion.config import load_config
from companion.core.persona import load_persona
from companion.core.prompt_builder import build_system_prompt

REPO_ROOT = load_config().root


def _prompt() -> str:
    persona = load_persona(load_config(REPO_ROOT))
    return build_system_prompt(persona)


def test_the_character_comes_first():
    """Личность читается первой: иначе правила задают тон, а не характер."""
    prompt = _prompt()
    assert prompt.index("### Кто ты") < prompt.index("## Как говоришь")


def test_the_voice_is_the_last_thing_before_the_answer():
    """Примеры её реплик — последнее, что она читает перед ответом."""
    prompt = _prompt()
    assert prompt.index("Примеры того, как ты обычно отвечаешь") > prompt.index("## Чего не делаешь")


def test_the_scene_is_between_the_character_and_the_rules():
    prompt = _prompt()
    assert prompt.index("### Кто ты") < prompt.index("### Ситуация")
    assert prompt.index("### Ситуация") < prompt.index("## Как говоришь")


def test_the_character_says_it_wins_over_the_rules():
    """Правило о приоритете — в характере, а не в промпте."""
    persona = load_persona(load_config(REPO_ROOT))
    assert "Характер важнее правил" in persona.character


def test_the_truthfulness_is_not_negotiable():
    """Приоритет характера не отменяет правдивость: она и есть характер."""
    persona = load_persona(load_config(REPO_ROOT))
    assert "Важно: говорить правду" in persona.character
    assert "Правила о правдивости — не обсуждаются" in persona.character


def test_the_rules_are_still_there():
    """Правила никуда не делись — просто теперь они не первыми."""
    prompt = _prompt()
    assert "Не выдумывай" in prompt
    assert "Как говоришь" in prompt


def test_the_prompt_is_not_empty():
    assert len(_prompt()) > 1000
