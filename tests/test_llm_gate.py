"""Общий вход к моделям: сколько запросов одновременно и кто ждёт дольше.

Шлюзы душат при параллельных запросах, а человек ждёт один. Поэтому все
запросы к моделям проходят через одну очередь: места ограничены, а порядок
задаёт приоритет — человек, слежение, проба, фон.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace

import pytest

from companion.config import load_config
from companion.llm.gate import LLMGate
from companion.llm.router import Router

REPO_ROOT = load_config().root


def _gate(**kwargs) -> LLMGate:
    """Очередь с понятными ролями: человек и фон."""
    params = {
        "max_concurrency": 2,
        "reserved_slots": 1,
        "priorities": {"human": 100, "watch": 60, "probe": 40, "background": 10},
        "groups": {
            "dialog": "human",
            "vision_describe": "human",
            "vision_watch": "watch",
            "probe": "probe",
            "autonomy": "background",
        },
        "reserved_groups": ("human",),
    }
    params.update(kwargs)
    return LLMGate(**params)


# --- ограничение ---------------------------------------------------------------


@pytest.mark.asyncio()
async def test_no_more_than_the_allowed_number_of_requests_at_once():
    """Мест в конфиге: больше одновременных запросов шлюз не примет."""
    gate = _gate(max_concurrency=2, reserved_slots=0)
    running = 0
    peak = 0

    async def worker() -> None:
        nonlocal running, peak
        async with gate.slot("autonomy"):
            running += 1
            peak = max(peak, running)
            await asyncio.sleep(0.02)
            running -= 1

    await asyncio.gather(*(worker() for _ in range(6)))
    assert peak <= 2


@pytest.mark.asyncio()
async def test_the_place_is_released_after_an_error():
    """Ошибка не должна оставлять место занятым: дальше все снова смогут."""
    gate = _gate(max_concurrency=1, reserved_slots=0)
    with pytest.raises(RuntimeError):
        async with gate.slot("autonomy"):
            raise RuntimeError("провайдер упал")
    assert gate.stats()["active"] == 0
    async with gate.slot("autonomy"):
        pass


# --- приоритет -----------------------------------------------------------------


@pytest.mark.asyncio()
async def test_the_human_goes_before_the_background():
    """Человек в очереди обслуживается раньше фоновой работы."""
    gate = _gate(max_concurrency=1, reserved_slots=0)
    order: list[str] = []

    async def holder() -> None:
        async with gate.slot("autonomy"):
            await asyncio.sleep(0.08)

    async def background() -> None:
        async with gate.slot("autonomy"):
            order.append("background")

    async def human() -> None:
        async with gate.slot("dialog"):
            order.append("human")

    task_holder = asyncio.create_task(holder())
    await asyncio.sleep(0.02)
    task_background = asyncio.create_task(background())
    await asyncio.sleep(0.02)
    task_human = asyncio.create_task(human())
    await asyncio.gather(task_holder, task_background, task_human)

    assert order == ["human", "background"]


@pytest.mark.asyncio()
async def test_the_background_leaves_a_place_for_the_human():
    """Фон не занимает зарезервированное место: человек проходит сразу."""
    gate = _gate(max_concurrency=3, reserved_slots=1)
    started: list[str] = []
    release = asyncio.Event()

    async def background(name: str) -> None:
        async with gate.slot("autonomy"):
            started.append(name)
            await release.wait()

    async def human() -> None:
        async with gate.slot("dialog"):
            started.append("human")

    tasks = [asyncio.create_task(background(f"bg{index}")) for index in range(3)]
    await asyncio.sleep(0.03)
    assert len(started) == 2, "фон не должен занимать место, зарезервированное под человека"

    task_human = asyncio.create_task(human())
    await asyncio.sleep(0.03)
    assert "human" in started, "человек должен был войти без ожидания"

    release.set()
    await asyncio.gather(*tasks, task_human)


@pytest.mark.asyncio()
async def test_a_watching_frame_does_not_jump_ahead_of_a_person():
    """Слежение — важно, но человек важнее."""
    gate = _gate(max_concurrency=1, reserved_slots=0)
    order: list[str] = []

    async def holder() -> None:
        async with gate.slot("autonomy"):
            await asyncio.sleep(0.08)

    async def watch() -> None:
        async with gate.slot("vision_watch"):
            order.append("watch")

    async def human() -> None:
        async with gate.slot("dialog"):
            order.append("human")

    task_holder = asyncio.create_task(holder())
    await asyncio.sleep(0.02)
    task_watch = asyncio.create_task(watch())
    await asyncio.sleep(0.02)
    task_human = asyncio.create_task(human())
    await asyncio.gather(task_holder, task_watch, task_human)

    assert order == ["human", "watch"]


# --- настройки из конфига ------------------------------------------------------


def test_the_limits_and_priorities_come_from_the_config():
    """Ничего не зашито в код: и число мест, и порядок — из config.yaml."""
    cfg = load_config(REPO_ROOT)
    assert cfg.llm.max_concurrency >= 1
    assert cfg.llm.priority_reserved_slots < cfg.llm.max_concurrency
    assert cfg.llm.priorities["human"] > cfg.llm.priorities["watch"]
    assert cfg.llm.priorities["watch"] > cfg.llm.priorities["probe"]
    assert cfg.llm.priorities["probe"] > cfg.llm.priorities["background"]
    assert cfg.llm.priority_groups["dialog"] == "human"
    assert cfg.llm.priority_groups["vision_watch"] == "watch"
    assert cfg.llm.priority_groups["autonomy"] == "background"
    assert "human" in cfg.llm.priority_reserved_groups


def test_the_router_shares_one_gate_for_all_roles():
    """Диалог, слежение и автономия делят один вход: иначе ограничение не работает."""
    cfg = load_config(REPO_ROOT)
    router = Router(cfg)
    assert router.gate.max_concurrency == cfg.llm.max_concurrency
    assert router.gate.priority_for("dialog") > router.gate.priority_for("autonomy")


@pytest.mark.asyncio()
async def test_a_request_through_the_router_takes_and_releases_a_place():
    """Роутер берёт место на время запроса и отпускает его после."""
    cfg = load_config(REPO_ROOT)
    router = Router(cfg)

    class _Client:
        async def complete(self, messages, params=None):  # noqa: ANN001
            assert router.gate.stats()["active"] == 1
            return "ответ"

    router.chain = lambda role, personal=True: []  # noqa: ARG005
    from companion.llm.client import ModelSpec

    spec = ModelSpec(
        "a",
        "id-a",
        "openai_chat",
        "zero_retention",
        "http://127.0.0.1:9/v1",
        {},
        api_key_default="test-key",
    )
    router.chain = lambda role, personal=True: [spec]  # noqa: ARG005
    import companion.llm.router as router_module

    original = router_module.build_client
    router_module.build_client = lambda *args, **kwargs: _Client()  # type: ignore[assignment]
    try:
        await router.complete("dialog", [{"role": "user", "content": "привет"}])
    finally:
        router_module.build_client = original  # type: ignore[assignment]
    assert router.gate.stats()["active"] == 0


def test_the_config_of_a_limited_service_is_respected():
    """Суженный конфиг — узкий вход: числа не зашиты в коде."""
    cfg = load_config(REPO_ROOT)
    tight = replace(cfg, llm=replace(cfg.llm, max_concurrency=1, priority_reserved_slots=0))
    router = Router(tight)
    assert router.gate.max_concurrency == 1
    assert router.gate.reserved_slots == 0
