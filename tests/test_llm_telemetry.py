"""Честная телеметрия LLM: каскад и попытка — это разные времена.

Раньше в статистику писалось одно число — сколько занял весь каскад: очередь,
основная модель, запасные. По нему судили, что «модель вяжет». Но если основная
модель упала, а запасная ответила быстро, каскад оказывался длинным — и
медленный апстрим прятался за быстрым ответом запасной модели.

Теперь видно обе цифры:

* `first_chunk_ms` — время до первого куска **этой** попытки: скорость
  апстрима;
* `latency_ms` — весь каскад: наша задержка;
* `attempts` — кто смотрел кадр, сколько раз и сколько это заняло.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from companion.config import load_config
from companion.llm.router import LLMTimeout, ModelSpec, Router, VisionResult
from companion.machine import watch as watch_mod
from companion.machine.watch import ScreenWatcher

REPO_ROOT = Path(__file__).resolve().parents[1]
PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 32


@pytest.fixture()
def cfg():
    return load_config(REPO_ROOT)


def _spec(alias: str) -> ModelSpec:
    return ModelSpec(
        alias,
        "id-a",
        "openai_chat",
        "zero_retention",
        "http://127.0.0.1:9/v1",
        {"vision": True},
        api_key_default="test-key",
    )


# --- разные времена у одной роли ------------------------------------------------


def test_the_cascade_and_the_attempt_are_reported_separately(cfg):
    """Длина каскада и скорость апстрима — разные числа, и видны обе."""
    router = Router(cfg)

    router.record_call("dialog", 5000.0, True, "llm-minimax", first_chunk_ms=120.0)

    stats = router.role_stats()["dialog"]
    assert stats["latency_ms"] == 5000
    assert stats["first_chunk_ms"] == 120

    recent = router.recent_calls(1)[0]
    assert recent["ms"] == 5000
    assert recent["first_chunk_ms"] == 120

    # Длина каскада и скорость попытки спрашиваются по-разному.
    assert router.last_call("dialog") == (5000.0, True)
    assert router.last_upstream_ms("dialog") == 120.0


def test_the_slow_lane_looks_at_the_attempt_not_at_the_cascade(cfg):
    """«Модель вяжет» — это скорость апстрима, а не длина всего каскада.

    Иначе длинная очередь или упавшая запасная модель объявляли бы медленной
    модель, которая на самом деле отвечает мгновенно.
    """
    router = Router(cfg)

    # Каскад длинный (упала основная, ответила запасная), но апстрим быстрый.
    router.record_call("dialog", 9000.0, True, "llm-minimax", first_chunk_ms=200.0)
    assert router.in_slow_lane(1000) is False

    # Апстрим медленный, хотя каскад короткий.
    router.record_call("dialog", 900.0, True, "llm-minimax", first_chunk_ms=4000.0)
    assert router.in_slow_lane(1000) is True


def test_without_an_attempt_measurement_the_cascade_is_used(cfg):
    """Старый вызов без замера попытки остаётся честным хотя бы наполовину."""
    router = Router(cfg)

    router.record_call("dialog", 1500.0, True, "llm-minimax")

    assert router.last_upstream_ms("dialog") == 1500.0
    assert router.in_slow_lane(1000) is True


def test_a_failed_call_is_still_the_slow_lane(cfg):
    """Провал — тоже повод экономить: апстрим сейчас не работает."""
    router = Router(cfg)

    router.record_call("dialog", 300.0, False, "llm-minimax", first_chunk_ms=300.0)

    assert router.in_slow_lane(1000) is True


# --- попытки зрения видны наружу ------------------------------------------------


def test_the_attempts_are_visible_in_the_role_stats(cfg):
    """Попытки зрения видны в статистике роутера: видно, кто смотрел кадр."""
    router = Router(cfg)
    attempts = [
        {"alias": "llm-minimax", "attempt": 1, "status": "error", "seconds": 3.0},
        {"alias": "llm-vl", "attempt": 2, "status": "ok", "seconds": 1.5},
    ]

    router.record_call("vision_watch", 4500.0, True, "llm-vl", attempts=attempts)

    stats = router.role_stats()["vision_watch"]
    assert [item["alias"] for item in stats["attempts"]] == ["llm-minimax", "llm-vl"]
    assert stats["attempts"][1]["status"] == "ok"


def test_the_vision_attempts_reach_the_statistics(monkeypatch, cfg):
    """Каскад зрения оставляет след: попытки видны в статистике роли."""
    router = Router(cfg)
    calls: list[dict] = []

    class _Client:
        def __init__(self, spec, answers: list[str]) -> None:
            self.spec = spec
            self.answers = list(answers)

        async def complete(self, messages, params=None):  # noqa: ANN001
            calls.append({"alias": self.spec.alias})
            if len(self.answers) > 1:
                return self.answers.pop(0)
            return self.answers[0]

    class _Failing:
        def __init__(self, spec) -> None:
            self.spec = spec

        async def complete(self, messages, params=None):  # noqa: ANN001
            calls.append({"alias": self.spec.alias})
            raise LLMTimeout("модель не ответила")

    clients = {
        "llm-minimax": _Failing(router.spec_for("llm-minimax")),
        "llm-vl": _Client(router.spec_for("llm-vl"), ["СЦЕНА: он рисует"]),
    }

    def build(spec, key, timeout):  # noqa: ANN001, ARG001
        return clients[spec.alias]

    monkeypatch.setattr("companion.llm.router.build_client", build)

    result = asyncio.run(router.describe_image_result("vision_watch", PNG, "опиши"))

    assert result.alias == "llm-vl"
    stats = router.role_stats()["vision_watch"]
    assert [item["alias"] for item in stats["attempts"]] == ["llm-minimax", "llm-vl"]
    assert stats["attempts"][-1]["status"] == "ok"


def test_the_dialogue_judges_the_appraisal_by_the_upstream_speed(cfg):
    """Диалог решает «модель вяжет» по скорости попытки, а не по каскаду.

    Если основная модель упала, а запасная ответила быстро, оценивать эмоцию
    моделью не нужно: апстрим-то быстрый.
    """
    from companion.dialogue import Dialogue

    router = Router(cfg)
    # Оценка была долгой по каскаду, но сама попытка ответила быстро.
    router.record_call("appraisal", 30_000, True, "llm-minimax", first_chunk_ms=300.0)
    dialogue = Dialogue.__new__(Dialogue)
    dialogue.config = cfg
    dialogue.router = router
    dialogue._appraisal_turn = 1
    dialogue._appraisal_skip_until = 0

    assert dialogue._use_appraisal_model() is True


def test_the_dialogue_survives_a_router_without_the_metric(cfg):
    """Тестовые и внешние роутеры могут не знать про новую метрику.

    Тогда решение принимается по длине каскада — как раньше.
    """
    from companion.dialogue import Dialogue

    class _OldRouter:
        def last_call(self, role: str) -> tuple[float, bool] | None:
            return (45_000.0, True)

        def in_slow_lane(self, threshold_ms: int) -> bool:  # noqa: ARG002
            return False

    dialogue = Dialogue.__new__(Dialogue)
    dialogue.config = cfg
    dialogue.router = _OldRouter()
    dialogue._appraisal_turn = 1
    dialogue._appraisal_skip_until = 0

    assert dialogue._use_appraisal_model() is False


# --- взгляд отдаёт попытки наружу ------------------------------------------------


class _WatchConfig:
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
                "look_timeout_seconds": 5,
                "escalate": True,
            },
        )()


class _AttemptsRouter:
    """Модель зрения, которая честно рассказывает о своих попытках."""

    async def describe_image_result(  # noqa: ANN001
        self, role: str, image: bytes, prompt: str, *, max_attempts=None
    ) -> VisionResult:
        return VisionResult(
            text="он рисует",
            alias="llm-vl",
            attempts=[
                {"alias": "llm-minimax", "attempt": 1, "status": "error", "seconds": 3.0},
                {"alias": "llm-vl", "attempt": 2, "status": "ok", "seconds": 1.5},
            ],
        )


@pytest.fixture()
def shots(tmp_path: Path, monkeypatch) -> Path:
    """Каталог кадров и подменённый снимок экрана."""
    folder = tmp_path / "shots"
    folder.mkdir(parents=True, exist_ok=True)

    def fake_capture(dest, *, max_width=0, primary=False, region=None):  # noqa: ANN001
        dest = Path(dest)
        dest.write_bytes(PNG)
        return dest

    monkeypatch.setattr(watch_mod, "capture_screen", fake_capture)
    monkeypatch.setattr(
        watch_mod, "active_window_region", lambda: ((0, 0, 800, 600), "Окно теста")
    )
    return folder


async def test_the_look_reports_its_attempts(shots: Path, tmp_path: Path):
    """Результат взгляда содержит попытки: по нему видно, кто смотрел кадр."""
    watcher = ScreenWatcher(_WatchConfig(tmp_path), _AttemptsRouter())

    result = await watcher.look()

    assert result["ok"] is True
    assert [item["alias"] for item in result["attempts"]] == ["llm-minimax", "llm-vl"]
    assert result["attempts"][-1]["status"] == "ok"
