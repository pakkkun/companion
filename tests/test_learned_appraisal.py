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


def test_old_emotion_observations_are_skipped_by_default(db):
    """Старые kind='emotion' хранят эмоцию после контекста, а не оценку реплики."""
    db.execute(
        "INSERT INTO machine_observations(ts, kind, payload) VALUES (datetime('now'), 'emotion', ?)",
        (json.dumps({"label": "интерес", "context": "спросил про её день"}, ensure_ascii=False),),
    )
    assert collect_from_db(db) == []
    legacy = collect_from_db(db, include_legacy_emotions=True)
    assert [item.label for item in legacy] == ["интерес"]
    assert legacy[0].text == "спросил про её день"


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
        appraiser, "_predict", lambda text: ("спокойно", 0.9, 0.4, 0.95, None)
    )
    event = appraiser.evaluate("привет")
    assert event is not None
    assert event.label == "спокойно"
    assert event.significance <= 0.3


def test_learned_abstains_on_low_confidence(tmp_path: Path, monkeypatch):
    appraiser = LearnedAppraiser(
        LearnedConfig(model_path=tmp_path / "x.pt", min_confidence=0.7, threads=1)
    )
    monkeypatch.setattr(appraiser, "_predict", lambda text: ("злость", 0.4, 0.2, 0.8, None))
    assert appraiser.evaluate("ну не знаю") is None


def test_learned_abstains_on_small_margin(tmp_path: Path, monkeypatch):
    appraiser = LearnedAppraiser(
        LearnedConfig(model_path=tmp_path / "x.pt", min_margin=0.15, threads=1)
    )
    monkeypatch.setattr(appraiser, "_predict", lambda text: ("злость", 0.8, 0.02, 0.8, None))
    assert appraiser.evaluate("ну не знаю") is None


def test_empty_trusted_list_means_full_abstention(tmp_path: Path, monkeypatch):
    appraiser = LearnedAppraiser(LearnedConfig(model_path=tmp_path / "x.pt", threads=1))
    appraiser._head = object()
    appraiser._labels = ["злость"]
    appraiser._trusted = set()
    monkeypatch.setattr(appraiser, "_predict", lambda text: ("злость", 0.99, 0.9, 0.9, set()))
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
    учебника. Артефакт либо проходит гейт (тогда его можно выпускать), либо
    в конфиге обученный слой выключен и работает прежний fast path. Третьего
    состояния быть не должно: негодная модель в сервисе опаснее её отсутствия.
    """
    from companion.config import load_config
    from companion.cognition.gate import decide, evaluate_golden

    cfg = load_config()
    model_path = cfg.root / cfg.cognition.learned_appraisal_model
    golden = Path(__file__).resolve().parent / "fixtures" / "appraisal_golden.jsonl"
    if not model_path.exists():
        pytest.skip("обученный appraisal ещё не собран")

    report = evaluate_golden(
        model_path,
        golden,
        min_confidence=cfg.cognition.learned_appraisal_min_confidence,
        min_margin=cfg.cognition.learned_appraisal_min_margin,
        threads=cfg.cognition.learned_appraisal_threads,
    )
    decision = decide(report)
    if not decision.passed:
        assert not cfg.cognition.learned_appraisal_enabled, (
            "обученный appraisal включён, но не проходит гейт: "
            + "; ".join(decision.reasons)
        )
        pytest.skip("артефакт не проходит гейт — слой выключен в конфиге")

    assert report.answered >= 8, f"слишком много отказов: {report.answered} из {report.total}"
    accuracy = report.correct / report.answered
    assert accuracy >= 0.5, "точность ниже порога:\n" + "\n".join(report.wrong[:10])


def _tiny_corpus(path: Path) -> Path:
    rows: list[dict[str, object]] = []
    phrases = {
        "злость": [
            "ты меня достал",
            "заткнись уже",
            "как ты меня бесишь",
            "пошёл ты к чёрту",
            "хватит меня унижать",
            "ты ведёшь себя как скотина",
            "я тебя ненавижу",
            "не смей так со мной говорить",
            "ты снова всё испортил",
            "какая же ты тварь",
        ],
        "нежность": [
            "иди сюда, обниму",
            "ты мой самый родной",
            "я так тебя люблю",
            "хочу прижаться к тебе",
            "ты у меня самый лучший",
            "полежим вместе немножко",
            "я скучала по твоим рукам",
            "ты мой хороший",
            "люблю тебя очень сильно",
            "хочу целовать тебя",
        ],
        "благодарность": [
            "спасибо тебе большое",
            "ты мне очень помог",
            "благодарю за поддержку",
            "как же я тебе признательна",
            "спасибо, что выслушал",
            "ценю твою заботу",
            "ты здорово мне помог",
            "спасибо за твоё время",
            "очень признательна тебе",
            "благодарю от всего сердца",
        ],
        "тревога": [
            "я переживаю за тебя",
            "мне страшно подумать",
            "а вдруг всё будет плохо",
            "я не знаю, что нас ждёт",
            "меня пугает эта неизвестность",
            "боюсь, что не получится",
            "у меня тревога на душе",
            "что если мы всё потеряем",
            "мне неспокойно сегодня",
            "я весь на нервах",
        ],
    }
    for label, texts in phrases.items():
        for index, text in enumerate(texts):
            rows.append(
                {
                    "text": text,
                    "label": label,
                    "significance": round(0.4 + 0.05 * (index % 5), 2),
                }
            )
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )
    return path


def _tiny_train(tmp_path: Path, **overrides):
    from companion.cognition.train import train

    corpus = _tiny_corpus(tmp_path / "corpus.jsonl")
    params: dict[str, object] = {
        "conn": None,
        "paths": [corpus],
        "out_path": tmp_path / "appraiser.pt",
        "encoder": "own",
        "epochs": 4,
        "lr": 3e-3,
        "min_per_label": 3,
        "threads": 1,
        "trusted_min_precision": 0.0,
        "trusted_min_support": 1,
    }
    params.update(overrides)
    return train(**params)  # type: ignore[arg-type]


def test_own_encoder_trains_and_serves(tmp_path: Path):
    report = _tiny_train(tmp_path)
    assert report is not None
    assert report.path.exists()
    appraiser = LearnedAppraiser(
        LearnedConfig(model_path=report.path, threads=1, min_confidence=0.0, min_margin=0.0)
    )
    assert appraiser.load()
    assert appraiser.artifact_version == 2
    predicted = appraiser._predict("спасибо тебе большое")
    assert predicted is not None
    label, confidence, margin, significance, trusted = predicted
    assert label in {"злость", "нежность", "благодарность", "тревога"}
    assert 0.0 <= confidence <= 1.0
    assert trusted is not None and len(trusted) == 4


def test_hashed_head_still_trains(tmp_path: Path):
    report = _tiny_train(tmp_path, encoder="hashing:256")
    assert report is not None
    appraiser = LearnedAppraiser(
        LearnedConfig(model_path=report.path, threads=1, min_confidence=0.0, min_margin=0.0)
    )
    assert appraiser.load()
    assert appraiser._predict("мне страшно") is not None


def test_resume_uses_previous_weights(tmp_path: Path):
    first = _tiny_train(tmp_path, epochs=2)
    assert first is not None
    second = _tiny_train(
        tmp_path,
        epochs=2,
        resume_path=first.path.with_name("appraiser.pt"),
    )
    assert second is not None
    metrics = json.loads(
        second.path.with_suffix(".metrics.json").read_text(encoding="utf-8")
    )
    assert metrics["resumed"] is True


def test_hot_reload_picks_up_new_artifact(tmp_path: Path):
    import torch

    report = _tiny_train(tmp_path, epochs=2)
    assert report is not None
    appraiser = LearnedAppraiser(
        LearnedConfig(model_path=report.path, threads=1, min_confidence=0.0, min_margin=0.0)
    )
    assert appraiser.load()
    assert appraiser._predict("ты меня достал") is not None

    artifact = torch.load(report.path, map_location="cpu", weights_only=True)
    artifact["trusted"] = []
    from companion.cognition.learned import save_artifact

    save_artifact(artifact, report.path)

    # Без явного reload: изменившийся файл подхватывается на следующей оценке.
    assert appraiser.evaluate("ты меня достал") is None
    assert appraiser._trusted == set()

