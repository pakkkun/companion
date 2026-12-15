"""Обучение локального appraisal на своих данных.

Два режима:

- `own` — своя небольшая сеть: символьная свёртка плюс хешированные слова и
  n-граммы. Обучается целиком на CPU, словарь не растёт, артефакт ~2 МБ;
- `hashing:*` / трансформер — замороженный энкодер плюс обученная голова.

Данные берутся из истории сервиса и из корпуса, собранного локальной моделью.
Каждая тренировка видит и старые, и новые примеры (replay), а `--resume`
позволяет стартовать с прошлых весов, не забывая выученное. Артефакт пишется
атомарно и версионируется, поэтому сервис может подхватить его без
перезапуска.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..emotions.core import EMOTIONS
from .dataset import AppraisalExample, collect, split
from .learned import (
    ARTIFACT_VERSION,
    OWN_CHAR_DIM,
    OWN_CHAR_LENGTH,
    OWN_FILTERS,
    OWN_HASH_DIM,
    OWN_PREFIX,
    AppraisalHead,
    OwnAppraisalModel,
    OwnEncoder,
    _Encoder,
    build_char_vocab,
    metrics_path,
    save_artifact,
)


@dataclass
class TrainReport:
    examples: int
    labels: int
    accuracy: float
    macro_f1: float
    significance_mae: float
    val_examples: int
    per_label: dict[str, dict[str, float]]
    trusted_labels: list[str]
    path: Path

    def to_dict(self) -> dict[str, Any]:
        return {
            "examples": self.examples,
            "labels": self.labels,
            "accuracy": round(self.accuracy, 4),
            "macro_f1": round(self.macro_f1, 4),
            "significance_mae": round(self.significance_mae, 4),
            "val_examples": self.val_examples,
            "per_label": self.per_label,
            "trusted_labels": self.trusted_labels,
            "path": str(self.path),
            "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }


def _is_own(encoder: str) -> bool:
    return encoder.casefold() == OWN_PREFIX or encoder.casefold().startswith(
        f"{OWN_PREFIX}:"
    )


def _filter(items: list[AppraisalExample], min_per_label: int) -> list[AppraisalExample]:
    counts: dict[str, int] = {}
    for item in items:
        counts[item.label] = counts.get(item.label, 0) + 1
    return [item for item in items if counts.get(item.label, 0) >= min_per_label]


def _macro_metrics(
    truth: list[str], predicted: list[str], labels: list[str]
) -> tuple[float, dict[str, dict[str, float]]]:
    per_label: dict[str, dict[str, float]] = {}
    f1_scores: list[float] = []
    for label in labels:
        tp = sum(
            1
            for t, p in zip(truth, predicted, strict=False)
            if t == label and p == label
        )
        fp = sum(
            1
            for t, p in zip(truth, predicted, strict=False)
            if t != label and p == label
        )
        fn = sum(
            1
            for t, p in zip(truth, predicted, strict=False)
            if t == label and p != label
        )
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        per_label[label] = {
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "f1": round(f1, 3),
            "support": float(tp + fn),
        }
        if tp + fn:
            f1_scores.append(f1)
    macro = sum(f1_scores) / len(f1_scores) if f1_scores else 0.0
    return macro, per_label


def _resume_state(
    resume_path: Path | None,
    *,
    model_type: str,
    labels: list[str],
    own_vocab: list[str] | None,
) -> dict[str, Any] | None:
    """Загрузить прошлые веса, только если архитектура и метки совпадают."""
    if resume_path is None or not resume_path.exists():
        return None
    try:
        import torch

        artifact = torch.load(resume_path, map_location="cpu", weights_only=True)
    except Exception:  # noqa: BLE001 - битый resume не должен ронять тренировку
        return None
    if int(artifact.get("version", 0) or 0) not in (1, ARTIFACT_VERSION):
        return None
    if str(artifact.get("model_type") or "head") != model_type:
        return None
    if [str(item) for item in artifact.get("labels") or ()] != labels:
        return None
    if own_vocab is not None and list(artifact.get("vocab") or ()) != own_vocab:
        return None
    state = artifact.get("state_dict")
    return state if isinstance(state, dict) else None


def train(  # noqa: PLR0913, PLR0912, PLR0915 - обучение настраивается из CLI и тестов
    *,
    conn: sqlite3.Connection | None,
    paths: list[Path],
    out_path: Path,
    encoder: str = "hashing:4096",
    hidden: int = 256,
    epochs: int = 90,
    lr: float = 1e-3,
    val_share: float = 0.2,
    seed: int = 13,
    min_per_label: int = 3,
    threads: int = 2,
    batch_size: int = 32,
    trusted_min_precision: float = 0.7,
    trusted_min_support: int = 8,
    resume_path: Path | None = None,
    include_legacy_emotions: bool = False,
) -> TrainReport | None:
    items = _filter(
        collect(paths, conn, include_legacy_emotions=include_legacy_emotions),
        min_per_label,
    )
    if len(items) < 8:
        return None
    train_items, val_items = split(items, val_share=val_share, seed=seed)
    if not val_items:
        val_items = train_items
    labels = sorted({item.label for item in items if item.label in EMOTIONS})
    if len(labels) < 2:
        return None
    label_index = {label: index for index, label in enumerate(labels)}

    import torch
    from torch import nn

    torch.manual_seed(seed)
    torch.set_num_threads(max(1, int(threads)))

    own = _is_own(encoder)
    model_type = "own" if own else "head"
    train_texts = [item.text for item in train_items]
    val_texts = [item.text for item in val_items]
    own_vocab: list[str] | None = None
    own_extra: dict[str, Any] = {}
    train_hash: Any = None
    val_hash: Any = None

    if own:
        own_vocab = build_char_vocab(train_texts)
        own_encoder = OwnEncoder(
            own_vocab,
            length=OWN_CHAR_LENGTH,
            hash_dim=OWN_HASH_DIM,
            threads=threads,
        )
        train_char, train_hash = own_encoder.encode(train_texts)
        val_char, val_hash = own_encoder.encode(val_texts)
        dim = len(own_vocab)
        own_extra = {
            "vocab": own_vocab,
            "char_length": OWN_CHAR_LENGTH,
            "char_dim": OWN_CHAR_DIM,
            "hash_dim": OWN_HASH_DIM,
            "filters": OWN_FILTERS,
            "hidden": hidden,
        }
        model = OwnAppraisalModel.build(
            len(own_vocab),
            len(labels),
            hidden=hidden,
            char_dim=OWN_CHAR_DIM,
            hash_dim=OWN_HASH_DIM,
            filters=OWN_FILTERS,
        )
        train_vectors: Any = None
        val_vectors: Any = None
    else:
        encoder_box = _Encoder(encoder, max_length=160, threads=threads)
        train_vectors = encoder_box.encode(train_texts)
        val_vectors = encoder_box.encode(val_texts)
        dim = int(train_vectors.shape[1])
        model = AppraisalHead.build(dim, len(labels), hidden)
        train_char = val_char = None

    resumed = _resume_state(
        resume_path, model_type=model_type, labels=labels, own_vocab=own_vocab
    )
    if resumed is not None:
        with contextlib.suppress(Exception):
            model.load_state_dict(resumed)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    train_y = torch.tensor([label_index[item.label] for item in train_items])
    counts = torch.bincount(train_y, minlength=len(labels)).float()
    weights = (counts.sum() / (counts.clamp(min=1) * len(labels))).clamp(max=6.0)
    loss_label = nn.CrossEntropyLoss(weight=weights)

    significance_values = [
        float(item.significance) for item in train_items if item.significance is not None
    ]
    has_significance = bool(significance_values)
    if has_significance:
        train_sig = torch.tensor(
            [
                float(item.significance) if item.significance is not None else 0.0
                for item in train_items
            ]
        )
        train_mask = torch.tensor(
            [item.significance is not None for item in train_items]
        )

    def forward(batch: Any) -> tuple[Any, Any]:
        if own:
            return model(train_char[batch], train_hash[batch])
        return model(train_vectors[batch])

    model.train()
    for _epoch in range(max(1, epochs)):
        order = torch.randperm(len(train_items))
        for start in range(0, len(order), batch_size):
            batch = order[start : start + batch_size]
            logits, significance = forward(batch)
            loss = loss_label(logits, train_y[batch])
            if has_significance:
                mask = train_mask[batch]
                if bool(mask.any()):
                    loss = loss + 0.5 * torch.nn.functional.mse_loss(
                        significance[mask], train_sig[batch][mask]
                    )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.inference_mode():
        if own:
            logits, significance = model(val_char, val_hash)
        else:
            logits, significance = model(val_vectors)
        predicted = [labels[int(index)] for index in logits.argmax(dim=-1)]
        truth = [item.label for item in val_items]
        values = significance.clamp(0.0, 1.0)
    accuracy = (
        sum(
            1
            for t, p in zip(truth, predicted, strict=False)
            if t == p
        ) / len(truth)
        if truth
        else 0.0
    )
    macro_f1, per_label = _macro_metrics(truth, predicted, labels)
    known = [
        (index, float(item.significance))
        for index, item in enumerate(val_items)
        if item.significance is not None
    ]
    significance_mae = (
        sum(abs(float(values[index]) - value) for index, value in known) / len(known)
        if known
        else 0.0
    )

    trusted = sorted(
        label
        for label, stats in per_label.items()
        if stats["support"] >= trusted_min_support
        and stats["precision"] >= trusted_min_precision
    )

    payload: dict[str, Any] = {
        "version": ARTIFACT_VERSION,
        "model_type": model_type,
        "encoder": encoder,
        "labels": labels,
        "trusted": trusted,
        "dim": dim,
        "hidden": hidden,
        "state_dict": model.state_dict(),
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    payload.update(own_extra)
    save_artifact(payload, out_path)

    report = TrainReport(
        examples=len(items),
        labels=len(labels),
        accuracy=accuracy,
        macro_f1=macro_f1,
        significance_mae=significance_mae,
        val_examples=len(val_items),
        per_label=per_label,
        trusted_labels=trusted,
        path=out_path,
    )
    metrics = report.to_dict()
    metrics["encoder"] = encoder
    metrics["resumed"] = resumed is not None
    metrics["trained_at"] = payload["trained_at"]
    metrics_path(out_path).write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report
