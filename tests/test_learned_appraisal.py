"""Обученный appraisal: сбор данных, отказ и приоритет над правилами."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from companion.cognition.dataset import (
    AppraisalExample,
    collect,
    collect_from_db,
    log_appraisal,
    split,
)
from companion.cognition.fast import FastAppraiser, FastEvent
from companion.cognition.learned import LearnedAppraiser, LearnedConfig
from companion.db.db import connect, init_db
from companion.emotions.appraisal import Appraiser


@pytest.fixture()
def db(tmp_path: Path):
    conn = connect(tmp_path / "appraisal.db")
    init_db(conn)
    yield conn
    conn.close()


def _observation(conn, label: str, text: str, **extra) -> None:
    payload = {"label": label, "text": text, **extra}
    conn.execute(
        "INSERT INTO machine_observations(ts, kind, payload) VALUES (datetime('now'), 'appraisal', ?)",
        (json.dumps(payload, ensure_ascii=False),),
    )


def test_log_appraisal_is_readable_as_training_data(db):
    log_appraisal(
        db,
        text="он назвал меня дурой при всех",
        label="злость",
        significance=0.87,
        reason="грубость",
        source="model",
    )
    items = collect_from_db(db)
    assert len(items) == 1
    assert items[0].label == "злость"
    assert items[0].text == "он назвал меня дурой при всех"
    assert items[0].significance == pytest.approx(0.87)
    assert items[0].source == "model"


def test_log_appraisal_drops_unknown_labels_and_empty_text(db):
    log_appraisal(db, text="что-то", label="неэмоция", significance=0.5)
    log_appraisal(db, text="a", label="злость", significance=0.5)
    assert collect_from_db(db) == []


def test_old_emotion_observations_are_used_too(db):
    db.execute(
        "INSERT INTO machine_observations(ts, kind, payload) VALUES (datetime('now'), 'emotion', ?)",
        (json.dumps({"label": "интерес", "context": "спросил про её день"}, ensure_ascii=False),),
    )
    items = collect_from_db(db)
    assert [item.label for item in items] == ["интерес"]
    assert items[0].text == "спросил про её день"


def test_collect_deduplicates_same_text_and_label(db, tmp_path: Path):
    _observation(db, "злость", "пошёл ты")
    path = tmp_path / "corpus.jsonl"
    path.write_text(
        json.dumps({"text": "пошёл ты", "label": "злость"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    assert len(collect([path], db)) == 1


def test_split_keeps_rare_labels_in_training():
    items = [AppraisalExample(text=f"редко {index}", label="нежность") for index in range(2)]
    items += [AppraisalExample(text=f"часто {index}", label="интерес") for index in range(20)]
    train, val = split(items, val_share=0.2, seed=1)
    assert len(train) + len(val) == len(items)
    assert any(item.label == "нежность" for item in train)


class _NoModelRouter:
    async def structured(self, role, messages, schema=None, params=None):
        raise AssertionError("обученный слой не должен звать LLM")


class _FakeLearned:
    def __init__(self, event: FastEvent) -> None:
        self.event = event

    def evaluate(self, text: str) -> FastEvent | None:
        return self.event


@pytest.mark.asyncio()
async def test_learned_event_wins_over_keyword_fast_path():
    learned_event = FastEvent(
        event="learned:обида",
        label="обида",
        significance=0.62,
        reason="он задел важное",
        deltas=(-0.4, 0.5, 0.2),
        confidence=0.71,
    )
    appraiser = Appraiser(
        _NoModelRouter(), FastAppraiser(min_confidence=0.82), _FakeLearned(learned_event)
    )
    appraisal = await appraiser.evaluate("ты опять забыл")
    assert appraisal.source == "learned"
    assert appraisal.label == "обида"


@pytest.mark.asyncio()
async def test_learned_abstain_falls_through_to_fast_path():
    class _Abstain:
        def evaluate(self, text: str) -> FastEvent | None:
            return None

    appraiser = Appraiser(
        _NoModelRouter(), FastAppraiser(min_confidence=0.82), _Abstain()
    )
    appraisal = await appraiser.evaluate("умер близкий человек")
    assert appraisal.source == "fast"
    assert appraisal.label == "грусть"


def test_learned_without_artifact_stays_quiet(tmp_path: Path):
    appraiser = LearnedAppraiser(
        LearnedConfig(model_path=tmp_path / "missing.pt", threads=1)
    )
    assert appraiser.evaluate("привет, как ты?") is None
    assert not appraiser.ready


def test_learned_caps_significance_for_calm_text(tmp_path: Path, monkeypatch):
    appraiser = LearnedAppraiser(LearnedConfig(model_path=tmp_path / "x.pt", threads=1))
    monkeypatch.setattr(
        appraiser, "_predict", lambda text: ("спокойно", 0.9, 0.4, 0.95)
    )
    event = appraiser.evaluate("привет")
    assert event is not None
    assert event.label == "спокойно"
    assert event.significance <= 0.3


def test_learned_abstains_on_low_confidence(tmp_path: Path, monkeypatch):
    appraiser = LearnedAppraiser(
        LearnedConfig(model_path=tmp_path / "x.pt", min_confidence=0.7, threads=1)
    )
    monkeypatch.setattr(appraiser, "_predict", lambda text: ("злость", 0.4, 0.2, 0.8))
    assert appraiser.evaluate("ну не знаю") is None


def test_learned_abstains_on_small_margin(tmp_path: Path, monkeypatch):
    appraiser = LearnedAppraiser(
        LearnedConfig(model_path=tmp_path / "x.pt", min_margin=0.15, threads=1)
    )
    monkeypatch.setattr(appraiser, "_predict", lambda text: ("злость", 0.8, 0.02, 0.8))
    assert appraiser.evaluate("ну не знаю") is None


def test_empty_trusted_list_means_full_abstention(tmp_path: Path, monkeypatch):
    appraiser = LearnedAppraiser(LearnedConfig(model_path=tmp_path / "x.pt", threads=1))
    appraiser._head = object()
    appraiser._labels = ["злость"]
    appraiser._trusted = set()
    monkeypatch.setattr(appraiser, "_predict", lambda text: ("злость", 0.99, 0.9, 0.9))
    assert appraiser.evaluate("пошёл ты") is None


def test_log_appraisal_stamps_a_time(db):
    before = time.time()
    log_appraisal(db, text="он обнял", label="нежность", significance=0.7)
    row = db.execute(
        "SELECT ts FROM machine_observations WHERE kind = 'appraisal'"
    ).fetchone()
    assert row is not None
    assert row["ts"]
    assert time.time() >= before


def test_golden_set_against_the_trained_artifact():
    """Регресс обученного слоя: живые формулировки, включая грубые и взрослые.

    Набор не участвует в обучении: иначе проверка превращается в пересказ
    учебника. Без артефакта тест пропускается — в чистом клоне его ещё нет.
    """
    from companion.config import load_config

    cfg = load_config()
    model_path = cfg.root / cfg.cognition.learned_appraisal_model
    if not model_path.exists():
        pytest.skip("обученный appraisal ещё не собран")

    appraiser = LearnedAppraiser(
        LearnedConfig(
            model_path=model_path,
            encoder=cfg.cognition.learned_appraisal_encoder,
            min_confidence=cfg.cognition.learned_appraisal_min_confidence,
            min_margin=cfg.cognition.learned_appraisal_min_margin,
            threads=cfg.cognition.learned_appraisal_threads,
        )
    )
    if not appraiser.load():
        pytest.skip("артефакт не загрузился (нет зависимостей?)")

    golden = Path(__file__).resolve().parent / "fixtures" / "appraisal_golden.jsonl"
    items = [
        json.loads(line)
        for line in golden.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    answered = 0
    correct = 0
    wrong: list[str] = []
    for item in items:
        event = appraiser.evaluate(item["text"])
        if event is None:
            continue
        answered += 1
        if event.label == item["label"]:
            correct += 1
        else:
            wrong.append(f"{item['text']} → {event.label} (ждали {item['label']})")

    # Слой сознательно молчит, если метка не подтвердилась на проверке.
    # Поэтому оцениваем не покрытие, а точность тех случаев, где он решился.
    assert answered >= 8, f"слишком много отказов: {answered} из {len(items)}"
    accuracy = correct / answered
    assert accuracy >= 0.5, "точность ниже порога:\n" + "\n".join(wrong[:10])

