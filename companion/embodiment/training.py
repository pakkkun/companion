"""Возобновляемый target-only trainer с resource/pilot gates для local и Colab."""

from __future__ import annotations

import itertools
import json
import math
import random
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .training_data import SequenceCollator, TrajectoryDataset


@dataclass(frozen=True)
class TrainSettings:
    seed: int = 1701
    max_length: int = 2048
    batch_size: int = 1
    gradient_accumulation: int = 8
    max_steps: int = 100
    learning_rate: float = 0.0001
    weight_decay: float = 0.01
    warmup_steps: int = 10
    max_grad_norm: float = 1.0
    save_every_steps: int = 10
    # Google Drive на 15 ГБ вмещает один-два checkpoint'а, поэтому лишние
    # удаляются сразу после успешной записи нового. 0 — хранить все.
    keep_last_checkpoints: int = 2
    eval_every_steps: int = 20
    eval_batches: int = 8
    gradient_checkpointing: bool = True
    mixed_precision: bool = True
    # Жёсткий лимит доли VRAM, доступной процессу обучения (1.0 — без лимита).
    # Позволяет оставить запас памяти на карте под другие приложения.
    gpu_memory_fraction: float = 1.0
    min_gpu_memory_gib: float = 12.0
    min_free_disk_gib: float = 20.0
    min_train_episodes: int = 1000
    min_validation_episodes: int = 20
    min_test_episodes: int = 20
    smoke_max_parameters: int = 2_000_000
    min_probe_tokens: int = 1024


def load_settings(path: Path) -> TrainSettings:
    import yaml

    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    values = {
        **raw.get("training", {}),
        **raw.get("resource", {}),
        **raw.get("data", {}),
    }
    known = set(TrainSettings.__dataclass_fields__)
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"неизвестные training settings: {sorted(unknown)}")
    settings = TrainSettings(**values)
    if (
        settings.max_steps < 1
        or settings.batch_size < 1
        or settings.gradient_accumulation < 1
        or settings.max_length < 16
    ):
        raise ValueError("некорректные основные training settings")
    if settings.keep_last_checkpoints < 0:
        raise ValueError("keep_last_checkpoints не может быть отрицательным")
    if not 0.0 < settings.gpu_memory_fraction <= 1.0:
        raise ValueError("gpu_memory_fraction должен быть в диапазоне (0, 1]")
    return settings


def prune_checkpoints(output_dir: Path, keep: int, *, protected: Path | None = None) -> list[Path]:
    """Удаляет старые checkpoint-* каталоги, оставляя keep самых новых.

    Защищённый каталог (только что записанный checkpoint) не удаляется никогда,
    иначе прерывание посреди сохранения оставило бы run без рабочей точки.
    """
    if keep <= 0:
        return []
    found: list[tuple[int, Path]] = []
    for path in output_dir.iterdir():
        if not path.is_dir() or not path.name.startswith("checkpoint-"):
            continue
        suffix = path.name.removeprefix("checkpoint-")
        if suffix.isdigit():
            found.append((int(suffix), path))
    found.sort()
    removed: list[Path] = []
    for _, path in found[: max(0, len(found) - keep)]:
        if protected is not None and path == protected:
            continue
        shutil.rmtree(path)
        removed.append(path)
    return removed


def _check(checks: list[dict[str, Any]], name: str, ok: bool, detail: Any) -> None:
    checks.append({"name": name, "ok": bool(ok), "detail": detail})


def resource_report(
    settings: TrainSettings,
    *,
    parameter_count: int,
    dataset_manifest: dict[str, Any],
    output_dir: Path,
    smoke: bool,
    probe: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Smoke разрешён только крошечной модели; полный gate не имеет bypass."""
    import torch

    checks: list[dict[str, Any]] = []
    free_disk = shutil.disk_usage(output_dir.parent).free / 1024**3
    _check(
        checks,
        "free_disk",
        free_disk >= settings.min_free_disk_gib,
        {"free_gib": round(free_disk, 3), "required_gib": settings.min_free_disk_gib},
    )
    if smoke:
        _check(
            checks,
            "tiny_smoke_model",
            parameter_count <= settings.smoke_max_parameters,
            {"parameters": parameter_count, "maximum": settings.smoke_max_parameters},
        )
    else:
        _check(
            checks,
            "physical_data_gate",
            dataset_manifest.get("data_gate_passed") is True,
            dataset_manifest.get("data_gate_passed"),
        )
        _check(
            checks,
            "pilot_approved",
            dataset_manifest.get("training_start_allowed") is True,
            dataset_manifest.get("training_start_allowed"),
        )
        episodes = dataset_manifest.get("split_episodes") or {}
        for split in ("train", "validation", "test"):
            required = getattr(settings, f"min_{split}_episodes")
            _check(
                checks,
                f"{split}_episodes",
                int(episodes.get(split, 0)) >= required,
                {"actual": episodes.get(split, 0), "required": required},
            )
        _check(checks, "cuda", torch.cuda.is_available(), torch.cuda.is_available())
        if torch.cuda.is_available():
            memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
            name = torch.cuda.get_device_name(0)
        else:
            memory = 0.0
            name = ""
        _check(
            checks,
            "gpu_memory",
            memory >= settings.min_gpu_memory_gib,
            {"device": name, "total_gib": round(memory, 3)},
        )
        _check(
            checks,
            "memory_probe",
            bool(
                probe
                and probe.get("ok")
                and probe.get("optimizer_step") is True
                and probe.get("weights_restored") is True
                and not probe.get("weights_changed")
                and int(probe.get("input_tokens", 0)) >= settings.min_probe_tokens
            ),
            probe or "отсутствует resource_probe.json",
        )
    return {
        "allowed": all(item["ok"] for item in checks),
        "mode": "tiny_smoke" if smoke else "pilot",
        "torch": torch.__version__,
        "checks": checks,
    }


def _cpu_state(model: Any) -> dict[str, Any]:
    return {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
    }


def _state_matches(model: Any, expected: dict[str, Any]) -> bool:
    import torch

    current = model.state_dict()
    return all(
        torch.equal(current[name].detach().cpu(), value)
        for name, value in expected.items()
    )


def memory_probe(
    *,
    model: Any,
    batch: dict[str, Any],
    gradient_checkpointing: bool,
    mixed_precision: bool,
    include_optimizer: bool = False,
    learning_rate: float = 0.0001,
    weight_decay: float = 0.01,
    max_grad_norm: float = 1.0,
) -> dict[str, Any]:
    """Измерить backward или AdamW step; optimizer-версия восстанавливает все веса."""
    import torch

    backup = _cpu_state(model) if include_optimizer else None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.config.use_cache = False
    model.generation_config.use_cache = False
    if gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model.train()
    optimizer = (
        torch.optim.AdamW(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        if include_optimizer
        else None
    )
    model.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    inputs = {key: value.to(device) for key, value in batch.items()}
    enabled = device.type == "cuda" and mixed_precision
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=enabled):
        loss = model(**inputs).loss
    scaler = torch.amp.GradScaler(device.type, enabled=enabled)
    if optimizer is None:
        loss.backward()
        changed_during_probe = False
    else:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        scaler.step(optimizer)
        scaler.update()
        changed_during_probe = backup is not None and not _state_matches(model, backup)
    restored = False
    if backup is not None:
        model.load_state_dict(backup)
        restored = _state_matches(model, backup)
    changed = not _state_matches(model, backup) if backup is not None else False
    optimizer_step = optimizer is not None
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
    model.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    finite = bool(torch.isfinite(loss.detach()).cpu())
    return {
        "ok": finite and (not optimizer_step or (changed_during_probe and restored)),
        "loss": float(loss.detach().cpu()),
        "device": str(device),
        "input_tokens": int(batch["input_ids"].shape[1]),
        "batch_size": int(batch["input_ids"].shape[0]),
        "weights_changed": changed,
        "weights_restored": restored,
        "optimizer_step_changed_weights": changed_during_probe,
        "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 4)
        if device.type == "cuda"
        else 0.0,
        "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 1024**3, 4)
        if device.type == "cuda"
        else 0.0,
        "optimizer_step": optimizer_step,
    }


def _write_json(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


@dataclass
class TrainerState:
    step: int = 0
    micro_global: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)


class StudentTrainer:
    """Небольшой явный trainer без скрытого скачивания и фоновых процессов."""

    def __init__(
        self,
        *,
        model: Any,
        processor: Any,
        train_data: TrajectoryDataset,
        validation_data: TrajectoryDataset,
        settings: TrainSettings,
        output_dir: Path,
    ) -> None:
        import torch
        from transformers import get_linear_schedule_with_warmup

        self.model = model
        self.processor = processor
        self.train_data = train_data
        self.validation_data = validation_data
        self.settings = settings
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda" and settings.gpu_memory_fraction < 1.0:
            # Лимит задаётся до переноса модели: процесс обучения никогда не
            # займёт всю карту, запас остаётся другим приложениям.
            torch.cuda.set_per_process_memory_fraction(settings.gpu_memory_fraction)
        self.model.to(self.device)
        self.model.config.use_cache = False
        self.model.generation_config.use_cache = False
        if settings.gradient_checkpointing:
            self.model.gradient_checkpointing_enable()
            self.model.enable_input_require_grads()
        self.collator = SequenceCollator(
            processor, train_data, max_length=settings.max_length
        )
        self.validation_collator = SequenceCollator(
            processor, validation_data, max_length=settings.max_length
        )
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=settings.learning_rate,
            weight_decay=settings.weight_decay,
        )
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer, settings.warmup_steps, settings.max_steps
        )
        self.scaler = torch.amp.GradScaler(
            self.device.type,
            enabled=self.device.type == "cuda" and settings.mixed_precision,
        )
        self.state = TrainerState()
        self.dataset_sha256 = str(train_data.manifest["dataset_sha256"])
        if validation_data.manifest["dataset_sha256"] != self.dataset_sha256:
            raise ValueError("train и validation принадлежат разным dataset")

    def _loader(self, epoch: int, *, validation: bool = False) -> Any:
        import torch
        from torch.utils.data import DataLoader

        generator = torch.Generator().manual_seed(self.settings.seed + epoch)
        dataset = self.validation_data if validation else self.train_data
        return DataLoader(
            dataset,
            batch_size=self.settings.batch_size,
            shuffle=not validation,
            generator=generator,
            collate_fn=self.validation_collator if validation else self.collator,
            num_workers=0,
            pin_memory=self.device.type == "cuda",
        )

    def _batch(self, raw: dict[str, Any]) -> dict[str, Any]:
        return {key: value.to(self.device) for key, value in raw.items()}

    def _loss(self, raw: dict[str, Any]) -> Any:
        import torch

        enabled = self.device.type == "cuda" and self.settings.mixed_precision
        with torch.autocast(
            device_type=self.device.type, dtype=torch.float16, enabled=enabled
        ):
            return self.model(**self._batch(raw)).loss

    def _optimizer_step(self) -> None:
        import torch

        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), self.settings.max_grad_norm
        )
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)

    def evaluate(self) -> dict[str, float]:
        import torch

        was_training = self.model.training
        self.model.eval()
        losses: list[float] = []
        with torch.no_grad():
            for index, batch in enumerate(self._loader(0, validation=True)):
                if index >= self.settings.eval_batches:
                    break
                losses.append(float(self._loss(batch).detach().cpu()))
        if was_training:
            self.model.train()
        return {
            "validation_loss": sum(losses) / len(losses) if losses else math.nan,
            "validation_batches": len(losses),
        }

    def _rng_state(self) -> dict[str, Any]:
        import numpy as np
        import torch

        return {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        }

    def _restore_rng(self, state: dict[str, Any]) -> None:
        import numpy as np
        import torch

        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"].cpu())
        if torch.cuda.is_available() and state["cuda"]:
            torch.cuda.set_rng_state_all(state["cuda"])

    def save_checkpoint(self) -> Path:
        import torch

        final = self.output_dir / f"checkpoint-{self.state.step}"
        expected = {
            **asdict(self.state),
            "dataset_sha256": self.dataset_sha256,
            "settings": asdict(self.settings),
        }
        if final.exists():
            existing = json.loads(
                (final / "trainer_state.json").read_text(encoding="utf-8")
            )
            if any(existing.get(key) != value for key, value in expected.items()):
                raise ValueError("существующий checkpoint не совпадает с текущим состоянием")
        else:
            temporary = self.output_dir / f"checkpoint-{self.state.step}.tmp"
            temporary.mkdir()
            self.model.save_pretrained(temporary, safe_serialization=True)
            torch.save(
                {
                    "optimizer": self.optimizer.state_dict(),
                    "scheduler": self.scheduler.state_dict(),
                    "scaler": self.scaler.state_dict(),
                    "rng": self._rng_state(),
                },
                temporary / "training_state.pt",
            )
            _write_json(
                temporary / "trainer_state.json",
                {
                    **expected,
                    "saved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                },
            )
            temporary.replace(final)
        _write_json(
            self.output_dir / "last_checkpoint.json", {"path": final.name, "step": self.state.step}
        )
        # Чистим только после фиксации last_checkpoint.json, чтобы обрыв
        # посреди удаления не оставил run без ссылки на живую точку.
        prune_checkpoints(
            self.output_dir,
            self.settings.keep_last_checkpoints,
            protected=final,
        )
        return final

    def load_checkpoint(self, checkpoint: Path) -> None:
        import torch

        metadata = json.loads((checkpoint / "trainer_state.json").read_text(encoding="utf-8"))
        if metadata["dataset_sha256"] != self.dataset_sha256:
            raise ValueError("checkpoint принадлежит другому dataset")
        if metadata["settings"] != asdict(self.settings):
            raise ValueError("training settings изменились между resume")
        saved = torch.load(
            checkpoint / "training_state.pt", map_location="cpu", weights_only=False
        )
        self.optimizer.load_state_dict(saved["optimizer"])
        self.scheduler.load_state_dict(saved["scheduler"])
        self.scaler.load_state_dict(saved["scaler"])
        self._restore_rng(saved["rng"])
        self.state = TrainerState(
            step=int(metadata["step"]),
            micro_global=int(metadata["micro_global"]),
            history=list(metadata["history"]),
        )
        if self.state.micro_global % self.settings.gradient_accumulation:
            raise ValueError("checkpoint находится в середине gradient accumulation")

    def _record_step(self, loss_value: float) -> None:
        self.state.history.append(
            {
                "kind": "train",
                "step": self.state.step,
                "micro_global": self.state.micro_global,
                "loss": loss_value,
                "learning_rate": self.scheduler.get_last_lr()[0],
            }
        )
        if (
            self.settings.eval_every_steps > 0
            and self.state.step % self.settings.eval_every_steps == 0
        ):
            self.state.history.append(
                {"kind": "validation", "step": self.state.step, **self.evaluate()}
            )
        if (
            self.settings.save_every_steps > 0
            and self.state.step % self.settings.save_every_steps == 0
        ):
            self.save_checkpoint()

    def train(self) -> list[dict[str, Any]]:
        self.model.train()
        batches_per_epoch = math.ceil(len(self.train_data) / self.settings.batch_size)
        epoch, skip = divmod(self.state.micro_global, batches_per_epoch)
        while self.state.step < self.settings.max_steps:
            for raw in itertools.islice(self._loader(epoch), skip, None):
                skip = 0
                loss = self._loss(raw) / self.settings.gradient_accumulation
                self.scaler.scale(loss).backward()
                self.state.micro_global += 1
                if self.state.micro_global % self.settings.gradient_accumulation:
                    continue
                self._optimizer_step()
                self.state.step += 1
                self._record_step(float(loss.detach().cpu()) * self.settings.gradient_accumulation)
                if self.state.step >= self.settings.max_steps:
                    break
            epoch += 1
        final = self.save_checkpoint()
        _write_json(final / "training_history.json", self.state.history)
        return self.state.history


__all__ = [
    "StudentTrainer",
    "TrainSettings",
    "TrainerState",
    "load_settings",
    "memory_probe",
    "prune_checkpoints",
    "resource_report",
]
