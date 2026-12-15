"""Обучение головы appraisal на локальных данных.

Энкодер заморожен: мы не дообучаем языковую модель и не тянем гигабайты.
Обучается только небольшая голова поверх вектора — это секунды на CPU и
артефакт в сотни килобайт. Данные берутся из истории сервиса и из корпуса,
собранного локальной моделью.
"""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..emotions.core import EMOTIONS
from .dataset import AppraisalExample, collect, split
from .learned import ARTIFACT_VERSION, AppraisalHead, _Encoder, metrics_path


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


def train(  # noqa: PLR0913 - обучение настраивается из CLI и тестов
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
) -> TrainReport | None:
    items = _filter(collect(paths, conn), min_per_label)
    if len(items) < 8:
        return None
    train_items, val_items = split(items, val_share=val_share, seed=seed)
    if not val_items:
        val_items = train_items
    labels = sorted({item.label for item in items if item.label in EMOTIONS})
    if len(labels) < 2:
        return None
    label_index = {label: index for index, label in enumerate(labels)}

    encoder_box = _Encoder(encoder, max_length=160, threads=threads)
    train_vectors = encoder_box.encode([item.text for item in train_items])
    val_vectors = encoder_box.encode([item.text for item in val_items])
    dim = int(train_vectors.shape[1])

    import torch
    from torch import nn

    torch.manual_seed(seed)
    head = AppraisalHead.build(dim, len(labels), hidden)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)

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

    head.train()
    for _epoch in range(max(1, epochs)):
        order = torch.randperm(len(train_items))
        for start in range(0, len(order), batch_size):
            batch = order[start : start + batch_size]
            logits, significance = head(train_vectors[batch])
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

    head.eval()
    with torch.inference_mode():
        logits, significance = head(val_vectors)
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

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "version": ARTIFACT_VERSION,
            "encoder": encoder,
            "labels": labels,
            "trusted": trusted,
            "dim": dim,
            "hidden": hidden,
            "state_dict": head.state_dict(),
            "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        },
        out_path,
    )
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
    metrics_path(out_path).write_text(
        json.dumps(report.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report
