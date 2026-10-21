"""Учебник по его словам: набор, сверка и прогон."""

from __future__ import annotations

from pathlib import Path

from companion.memory.check import (
    Case,
    compare,
    dataset_path,
    load_cases,
    run_case,
    save_cases,
)

SAMPLE = Path(__file__).parent / "fixtures" / "memory_check_sample.jsonl"


def test_the_sample_dataset_is_readable():
    """Образец в репозитории: набор должен читаться."""
    cases = load_cases(SAMPLE)
    assert len(cases) == 1
    assert cases[0].messages
    assert cases[0].expected


def test_a_dataset_survives_a_round_trip(tmp_path: Path):
    """Набор пишется и читается без потерь."""
    case = Case(
        messages=[{"role": "user", "text": "Он играет в Heroes"}],
        expected=[{"text": "Играет в Heroes", "subject": "user"}],
        name="случай",
    )
    path = tmp_path / "data" / "memory_check.jsonl"
    save_cases(path, [case])
    loaded = load_cases(path)
    assert len(loaded) == 1
    assert loaded[0].messages == case.messages
    assert loaded[0].expected == case.expected


def test_the_dataset_lives_outside_git():
    """Набор — его слова: он личный, значит вне репозитория."""
    assert "data" in dataset_path(Path("/tmp/root")).parts


def test_compare_finds_what_is_missing():
    """Не хватает факта — это расхождение."""
    found = [{"text": "Играет в Heroes of Might and Magic V", "subject": "user"}]
    expected = [
        {"text": "Играет в Heroes of Might and Magic V", "subject": "user"},
        {"text": "Его зовут Пак", "subject": "user"},
    ]
    report = compare(found, expected)
    assert report["ok"] is False
    assert len(report["missing"]) == 1
    assert "Пак" in report["missing"][0]


def test_compare_notices_extra_facts():
    """Лишний факт — тоже расхождение, но не провал."""
    found = [
        {"text": "Играет в Heroes of Might and Magic V", "subject": "user"},
        {"text": "Любит ваниль", "subject": "user"},
    ]
    expected = [{"text": "Играет в Heroes of Might and Magic V", "subject": "user"}]
    report = compare(found, expected)
    assert report["ok"] is True
    assert report["extra"] == ["Любит ваниль"]


async def test_a_case_runs_the_extraction(tmp_path: Path):
    """Прогон случая: извлечение отрабатывает, сверка идёт."""

    class FakeRouter:
        async def structured(self, role, messages, schema, params=None):
            if "facts" in (schema.get("properties") or {}):
                return {
                    "facts": [
                        {"text": "Играет в Heroes of Might and Magic V", "subject": "user"},
                        {"text": "Рисует в Clip Studio Paint", "subject": "user"},
                    ]
                }
            # Сверка по смыслу: всё нашлось, ничего лишнего.
            return {"missing": [], "extra": []}

    case = Case(
        messages=[{"role": "user", "text": "Я играю в Heroes и рисую в Clip Studio"}],
        expected=[
            {"text": "Играет в Heroes of Might and Magic V", "subject": "user"},
            {"text": "Рисует в Clip Studio Paint", "subject": "user"},
        ],
        name="случай",
    )
    report = await run_case(FakeRouter(), case, tmp_path)
    assert report["ok"] is True
    assert report["missing"] == []


async def test_a_regression_is_reported(tmp_path: Path):
    """Пропала часть фактов — это регрессия, и она видна."""

    class FakeRouter:
        async def structured(self, role, messages, schema, params=None):
            if "facts" in (schema.get("properties") or {}):
                return {"facts": [{"text": "Рисует в Clip Studio Paint", "subject": "user"}]}
            return {
                "missing": ["Играет в Heroes of Might and Magic V", "Его зовут Пак"],
                "extra": [],
            }

    case = Case(
        messages=[{"role": "user", "text": "Я играю в Heroes и рисую в Clip Studio"}],
        expected=[
            {"text": "Играет в Heroes of Might and Magic V", "subject": "user"},
            {"text": "Рисует в Clip Studio Paint", "subject": "user"},
        ],
        name="случай",
    )
    report = await run_case(FakeRouter(), case, tmp_path)
    assert report["ok"] is False
    assert report["share"] < 0.6
