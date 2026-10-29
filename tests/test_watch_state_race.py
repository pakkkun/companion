"""Гонка состояний `ScreenWatcher`: каждый взгляд отвечает за свой итог.

Раньше итог взгляда лежал в общих полях watcher'а (`last_error`,
`last_refused_adult`, `backoff_seconds`). Два взгляда, идущие одновременно —
живое слежение и прямой вопрос из диалога — затирали друг друга:

* отказ по лимиту (429) ставил замедление, а параллельный успешный взгляд
  его тут же отменял: апстрим снова получал частые запросы и выдавал 429;
* отказ на откровенный кадр превращался в «модель не описала кадр», потому
  что другой вызов успел сбросить флаг.

Теперь итог возвращается вызову (`LookOutcome`), а общие поля остались
только для диагностики. Замедление отменяет лишь успех, случившийся уже
после отказа: для этого считаются «эпохи» отказов.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest

from companion.llm.router import VisionRefused
from companion.machine.watch import LookOutcome, ScreenWatcher

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 32


class FakeConfig:
    """Минимальный конфиг: смотреть можно, ждать модель долго не надо."""

    def __init__(self, tmp_path: Path) -> None:
        self.paths = type("Paths", (), {"screenshots_dir": str(tmp_path)})()
        self.tool_policy = {"machine_observation": {"allowed": ["screenshot"]}}
        self.vision = type(
            "Vision",
            (),
            {
                "watch_enabled": True,
                "min_seconds_between_looks": 0,
                "max_words": 40,
                "watch_max_width": 1280,
                "look_timeout_seconds": 10,
                "escalate": True,
                "live_enabled": True,
                "live_describe_seconds": 0,
                "live_ttl_minutes": 30,
            },
        )()


class RaceRouter:
    """Модель, которая по роли ведёт себя по-разному.

    Роль выбрана, а не порядок вызовов: иначе тест зависел бы от того, как
    планировщик запустил две задачи.
    """

    def __init__(self) -> None:
        self.fail_now = asyncio.Event()
        self.release_success = asyncio.Event()

    async def describe_image(self, role: str, image: bytes, prompt: str) -> str:
        if role == "vision_watch":
            # Этот взгляд упрётся в лимит апстрима.
            await self.fail_now.wait()
            raise RuntimeError("Модель недоступна (429)")
        # Этот взгляд идёт параллельно и завершится успехом.
        await self.release_success.wait()
        return "он рисует"


class SequenceRouter:
    """Модель, которая по очереди отказывает, а потом отвечает."""

    def __init__(self, behaviors: list[object]) -> None:
        self.behaviors = list(behaviors)
        self.calls = 0

    async def describe_image(self, role: str, image: bytes, prompt: str) -> str:
        behavior = self.behaviors[min(self.calls, len(self.behaviors) - 1)]
        self.calls += 1
        if isinstance(behavior, Exception):
            raise behavior
        return str(behavior)


async def _wait_until(predicate, limit_s: float = 2.0) -> bool:  # noqa: ANN001
    """Дождаться условия: иначе тест зависит от порядка планировщика."""
    deadline = time.monotonic() + limit_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        await asyncio.sleep(0.01)
    return False


@pytest.fixture()
def shot(tmp_path: Path) -> Path:
    path = tmp_path / "shot.png"
    path.write_bytes(PNG)
    return path


async def test_a_parallel_success_does_not_cancel_the_slowdown(tmp_path: Path, shot: Path):
    """Отказ по лимиту не отменяется успешным взглядом, идущим параллельно.

    Иначе бесплатный пул снова получает частые запросы и снова отвечает 429.
    """
    router = RaceRouter()
    watcher = ScreenWatcher(FakeConfig(tmp_path), router)

    success_task = asyncio.create_task(
        watcher._describe_result(shot, role="vision", precise=False)
    )
    fail_task = asyncio.create_task(
        watcher._describe_result(shot, role="vision_watch", precise=False)
    )
    # Отказ случается первым: успешный взгляд только после него идёт к модели.
    router.fail_now.set()
    assert await _wait_until(lambda: watcher.backoff_seconds > 0)
    router.release_success.set()

    success = await success_task
    await fail_task

    assert success.ok is True
    assert success.text == "он рисует"
    # Замедление осталось: успех случился в эпоху до отказа.
    assert watcher.backoff_seconds > 0


async def test_the_next_success_restores_the_tempo(tmp_path: Path, shot: Path):
    """Успех, случившийся уже после отказа, возвращает обычный темп."""
    router = SequenceRouter([RuntimeError("Модель недоступна (429)"), "он рисует"])
    watcher = ScreenWatcher(FakeConfig(tmp_path), router)

    failed = await watcher._describe_result(shot, role="vision", precise=False)
    assert failed.ok is False
    assert watcher.backoff_seconds > 0

    success = await watcher._describe_result(shot, role="vision", precise=False)

    assert success.ok is True
    assert watcher.backoff_seconds == 0


async def test_a_refusal_belongs_to_its_own_call(tmp_path: Path, shot: Path):
    """Отказ на откровенный кадр виден только тому вызову, который его получил.

    Раньше флаг «отказ» был общим: успешный взгляд, идущий рядом, стирал его,
    и откровенный кадр превращался в «модель не описала кадр».
    """

    class _RefusingRouter:
        async def describe_image(self, role: str, image: bytes, prompt: str) -> str:
            raise VisionRefused("все модели зрения отказались", adult=True)

    watcher = ScreenWatcher(FakeConfig(tmp_path), _RefusingRouter())

    refusal = await watcher._describe_result(shot, role="vision_watch", precise=False)

    assert isinstance(refusal, LookOutcome)
    assert refusal.ok is False
    assert refusal.refused_adult is True
    assert "отказались" in refusal.error


async def test_a_success_does_not_look_like_a_refusal(tmp_path: Path, shot: Path):
    """Успешный взгляд не выглядит отказом, даже если рядом был отказ."""

    async def refuse(role: str, image: bytes, prompt: str) -> str:
        raise VisionRefused("все модели зрения отказались", adult=True)

    class _Router:
        async def describe_image(self, role: str, image: bytes, prompt: str) -> str:
            if role == "vision_watch":
                raise VisionRefused("все модели зрения отказались", adult=True)
            return "он рисует"

    watcher = ScreenWatcher(FakeConfig(tmp_path), _Router())

    refusal = await watcher._describe_result(shot, role="vision_watch", precise=False)
    success = await watcher._describe_result(shot, role="vision", precise=False)

    assert refusal.refused_adult is True
    assert success.ok is True
    assert success.refused_adult is False


async def test_shared_fields_stay_for_diagnostics_only(tmp_path: Path, shot: Path):
    """Общие поля показывают последний известный итог — и не решают ничего.

    Решение принимается по итогу самого вызова, поэтому чужой взгляд не может
    переписать его смысл.
    """

    class _RefusingRouter:
        async def describe_image(self, role: str, image: bytes, prompt: str) -> str:
            raise VisionRefused("все модели зрения отказались", adult=True)

    watcher = ScreenWatcher(FakeConfig(tmp_path), _RefusingRouter())

    outcome = await watcher._describe_result(shot, role="vision", precise=False)

    assert outcome.refused_adult is True
    assert watcher.last_refused_adult is True
    assert watcher.last_error
