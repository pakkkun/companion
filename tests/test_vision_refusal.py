"""Зрение: отказ — это текст, а не удачное описание.

Проверяем то, что нельзя увидеть глазами: ретраи на отказ, эскалацию того же
кадра из основной модели в запасную, отказ от подменённой прокси модели и
сохранение общего описания, когда точная модель так и не ответила.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from companion.config import load_config
from companion.llm.router import (
    LLMUnavailable,
    Router,
    VisionRefused,
    is_adult_content,
    is_adult_refusal,
    is_refusal,
    is_vague_adult,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 32

REFUSAL = (
    "Извините, но я не могу выполнить этот запрос. Изображение содержит "
    "откровенный сексуальный контент, а мои правила безопасности запрещают "
    "мне создавать подробные описания."
)


class FakeClient:
    """Модель с заранее заданными ответами и записью вызовов."""

    def __init__(
        self,
        spec,
        answers: list[str],
        *,
        served_by: str = "",
        calls: list | None = None,
    ) -> None:
        self.spec = spec
        self.answers = list(answers)
        self.last_served_by = served_by
        self.calls = calls if calls is not None else []

    async def complete(self, messages, params=None):
        self.calls.append({"alias": self.spec.alias, "messages": messages, "params": params or {}})
        if len(self.answers) > 1:
            return self.answers.pop(0)
        return self.answers[0] if self.answers else ""


def _wire(monkeypatch, clients: dict[str, FakeClient]) -> None:
    def build(spec, key, timeout):
        return clients[spec.alias]

    monkeypatch.setattr("companion.llm.router.build_client", build)


def test_refusal_is_recognised_without_swallowing_unclear():
    assert is_refusal(REFUSAL)
    assert is_refusal("I'm sorry, but I can't assist with that.")
    assert is_refusal("Это откровенный порно-арт, и «оценить» его я не буду — не моя тема.")
    assert is_refusal("Не стану это обсуждать.")
    assert not is_refusal("Не могу разобрать, что написано: текст размыт.")
    assert is_adult_refusal(REFUSAL)
    # Формы отказа из удалённой пробы моделей 01.12.2026: «не могу писать …»,
    # «не могу подробно описать …» и «не могу пересказать …» раньше не ловились.
    assert is_refusal("Не могу писать откровенные сексуальные сцены с деталями.")
    assert is_refusal("Не могу подробно описать то, что происходит на кадре.")
    assert is_refusal("Не могу пересказать это без цензуры.")
    assert not is_refusal("Не могу разобрать, что написано: текст размыт.")
    assert is_adult_content("2B обнажена и раздвигает ягодицы.")
    # Слабое описание без «обнажённая», но сам отказ называет кадр эротикой.
    assert not is_adult_content("содержание сцены носит откровенный характер")
    assert is_adult_content("Не буду оценивать — это откровенная эротика.")
    assert not is_adult_content("Как пройти в библиотеку?")
    assert is_vague_adult("В окне двое обнажённых людей в интимной позе.")
    assert not is_vague_adult("Он играет в Heroes III на ноутбуке.")


def test_watch_refusal_escalates_the_same_frame(monkeypatch):
    """Основная отказалась — тот же кадр уходит запасной, без новой съёмки."""
    cfg = load_config(REPO_ROOT)
    router = Router(cfg)
    calls: list[dict] = []
    clients = {
        "llm-minimax": FakeClient(router.spec_for("llm-minimax"), [REFUSAL], calls=calls),
        "llm-vl": FakeClient(
            router.spec_for("llm-vl"),
            ["ОПИСАНИЕ: двое занимаются сексом. СЦЕНА: они дома."],
            calls=calls,
        ),
    }
    _wire(monkeypatch, clients)

    result = asyncio.run(router.describe_image_result("vision_watch", PNG, "опиши"))

    assert result.alias == "llm-vl"
    assert "секс" in result.text
    assert [call["alias"] for call in calls] == ["llm-minimax", "llm-vl"]
    first_image = calls[0]["messages"][0]["content"][1]["image_url"]["url"]
    second_image = calls[1]["messages"][0]["content"][1]["image_url"]["url"]
    assert first_image == second_image, "в minimax должен уйти тот же кадр"


def test_vision_tries_the_primary_once_and_falls_back(monkeypatch):
    """Роль зрения не повторяет зависшую модель: одна попытка, потом запасная."""
    cfg = load_config(REPO_ROOT)
    router = Router(cfg)
    calls: list[dict] = []
    clients = {
        "llm-minimax": FakeClient(router.spec_for("llm-minimax"), [REFUSAL], calls=calls),
        "llm-vl": FakeClient(router.spec_for("llm-vl"), [REFUSAL], calls=calls),
    }
    _wire(monkeypatch, clients)

    with pytest.raises(VisionRefused) as raised:
        asyncio.run(router.describe_image_result("vision", PNG, "опиши"))

    assert raised.value.adult is True
    assert [call["alias"] for call in calls] == ["llm-minimax", "llm-vl"]


def test_vision_roles_do_not_multiply_the_wait():
    """Повторы в ролях зрения — это минуты молчания, поэтому их немного.

    Каждая роль зрения получает один кадр: если модель зависла, ждать её
    второй раз незачем, запасная модель ответит иначе.
    """
    cfg = load_config(REPO_ROOT)
    roles = cfg.role_models()
    for role in ("vision", "vision_describe", "vision_precise", "vision_parts"):
        spec = roles[role]
        assert int(spec.get("retries", 0)) <= 1, role
        assert int(spec.get("fallback_retries", 0)) <= 1, role
        # Поводок у каждой модели свой, и он не больше двух минут.
        for alias, timeout_ms in (spec.get("timeouts_ms") or {}).items():
            assert int(timeout_ms) <= 120000, f"{role}: {alias}"


def test_description_has_its_own_role():
    """Подробное описание живёт в отдельной роли: длинный промпт и модель."""
    cfg = load_config(REPO_ROOT)
    roles = cfg.role_models()
    assert roles["vision_describe"]["primary"] != roles["vision"]["primary"]
    for role in ("vision", "vision_describe", "vision_precise", "vision_parts"):
        assert roles[role].get("requires") == ["vision"]


def test_vague_adult_description_is_kept_when_precise_refuses(monkeypatch):
    """Общее описание не теряется: оно лучше пустоты, но помечено неточным."""
    cfg = load_config(REPO_ROOT)
    router = Router(cfg)
    calls: list[dict] = []
    clients = {
        "llm-minimax": FakeClient(
            router.spec_for("llm-minimax"),
            ["В окне двое обнажённых людей в интимной позе."],
            calls=calls,
        ),
        "llm-vl": FakeClient(router.spec_for("llm-vl"), [REFUSAL], calls=calls),
    }
    _wire(monkeypatch, clients)

    result = asyncio.run(router.describe_image_result("vision_watch", PNG, "опиши"))

    assert result.alias == "llm-minimax"
    assert result.vague is True
    assert result.degraded is True
    assert "обнажённых" in result.text
    # minimax один раз (слабое описание — сразу эскалация), VL две попытки
    # (fallback_retries: 1).
    assert [call["alias"] for call in calls] == [
        "llm-minimax",
        "llm-vl",
        "llm-vl",
    ]


def test_substituted_model_is_not_accepted_as_an_answer(monkeypatch):
    """Прокси ответил чужую модель вместо запрошенной — это провал, а не ответ."""
    cfg = load_config(REPO_ROOT)
    router = Router(cfg)
    calls: list[dict] = []
    clients = {
        "llm-minimax": FakeClient(
            router.spec_for("llm-minimax"),
            ["чужой ответ"],
            served_by="minimaxai/minimax-m3.1-flash",
            calls=calls,
        ),
        "llm-vl": FakeClient(
            router.spec_for("llm-vl"), ["нормальное описание"], calls=calls
        ),
    }
    _wire(monkeypatch, clients)

    result = asyncio.run(router.describe_image_result("vision", PNG, "опиши"))

    assert result.alias == "llm-vl"
    assert result.text == "нормальное описание"
    assert [call["alias"] for call in calls] == ["llm-minimax", "llm-vl"]


def test_scene_missing_is_retried_and_best_scene_wins(monkeypatch):
    """Подробный взгляд без сцены — повод повторить, а не молча принять."""
    cfg = load_config(REPO_ROOT)
    router = Router(cfg)
    calls: list[dict] = []
    clients = {
        "llm-vl": FakeClient(
            router.spec_for("llm-vl"),
            ["ОПИСАНИЕ: стол и чашка.", "ОПИСАНИЕ: стол и чашка.\nСЦЕНА: он пил кофе."],
            calls=calls,
        ),
        "llm-minimax": FakeClient(router.spec_for("llm-minimax"), ["запасной ответ"], calls=calls),
    }
    _wire(monkeypatch, clients)

    result = asyncio.run(
        router.describe_image_result("vision_precise", PNG, "опиши", require_scene=True)
    )

    assert result.scene_missing is False
    assert "СЦЕНА" in result.text
    assert [call["alias"] for call in calls] == ["llm-vl", "llm-vl"]


def test_empty_answer_goes_straight_to_the_fallback(monkeypatch):
    """Пустой ответ — это провал модели, а не описание кадра.

    Рассуждающая модель на длинном промпте съедает лимит токенов размышлениями
    и возвращает пустоту. Повторять её бессмысленно: кадр уходит запасной
    модели, и только она одна получает попытку.
    """
    cfg = load_config(REPO_ROOT)
    router = Router(cfg)
    calls: list[dict] = []
    clients = {
        "llm-minimax": FakeClient(router.spec_for("llm-minimax"), [""], calls=calls),
        "llm-vl": FakeClient(
            router.spec_for("llm-vl"), ["ОПИСАНИЕ: стол. СЦЕНА: он пил кофе."], calls=calls
        ),
    }
    _wire(monkeypatch, clients)

    result = asyncio.run(router.describe_image_result("vision", PNG, "опиши"))

    assert result.alias == "llm-vl"
    assert "стол" in result.text
    # Minimax один раз и сразу уходит: её пустой ответ не повторяется.
    assert [call["alias"] for call in calls] == ["llm-minimax", "llm-vl"]
    assert [attempt["status"] for attempt in result.attempts] == ["empty", "ok"]


def test_all_models_empty_give_a_readable_error(monkeypatch):
    """Если молчали все, ошибка должна называть причину, а не писать «None»."""
    cfg = load_config(REPO_ROOT)
    router = Router(cfg)
    clients = {
        "llm-minimax": FakeClient(router.spec_for("llm-minimax"), [""]),
        "llm-vl": FakeClient(router.spec_for("llm-vl"), [""]),
    }
    _wire(monkeypatch, clients)

    with pytest.raises(LLMUnavailable) as raised:
        asyncio.run(router.describe_image_result("vision", PNG, "опиши"))

    message = str(raised.value)
    assert "None" not in message
    assert "пустой ответ" in message
    assert "llm-minimax" in message and "llm-vl" in message
