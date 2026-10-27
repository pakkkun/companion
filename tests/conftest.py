"""Общие приспособления для тестов.

Присутствие человека рядом с компьютером берётся из сенсоров, и тесты не
должны зависеть от того, трогал ли кто-то мышь за последние минуты: иначе
набор ведёт себя по-разному в зависимости от того, как запустили pytest.
По умолчанию «он рядом», а тестам про другое поведение остаётся переопределить.
"""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def he_is_around(monkeypatch):
    """Он за компьютером: сенсоры в тестах не трогаем."""
    monkeypatch.setattr(
        "companion.autonomy.loop.presence",
        lambda config, **kwargs: {"around": True, "idle_seconds": 0.0},
    )


@pytest.fixture(autouse=True)
def llmflare_key(monkeypatch):
    """Тестам не нужен настоящий ключ: важно, что он есть в окружении."""
    monkeypatch.setenv("LLMFLARE_API_KEY", "test-key")


@pytest.fixture(autouse=True)
def no_clip(monkeypatch):
    """Тесты не поднимают CLIP.

    Веса весят сотни мегабайт, а загрузка занимает секунды: набор не должен
    зависеть от того, стоит ли на машине torch. Тесты про отпечатки
    подставляют свою модель сами.
    """
    monkeypatch.setenv("COMPANION_CLIP", "off")
