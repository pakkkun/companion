"""Публикация готового checkpoint из локального run в постоянный каталог (Google Drive).

Обучение на локальном диске Colab идёт в разы быстрее, чем запись 2.7 ГБ
checkpoint'ов через Drive FUSE. Этот скрипт переносит только выбранный checkpoint
в Drive, проверяет размеры скопированных файлов и удаляет старые checkpoint-*,
чтобы не упираться в квоту бесплатного Drive.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def _checkpoint_step(path: Path) -> int | None:
    if not path.is_dir() or not path.name.startswith("checkpoint-"):
        return None
    suffix = path.name.removeprefix("checkpoint-")
    return int(suffix) if suffix.isdigit() else None


def _verify_copy(source: Path, destination: Path) -> None:
    source_files = {p.relative_to(source): p.stat().st_size for p in source.rglob("*") if p.is_file()}
    for relative, expected_size in source_files.items():
        copied = destination / relative
        if not copied.is_file():
            raise RuntimeError(f"после копирования нет файла: {relative}")
        actual = copied.stat().st_size
        if actual != expected_size:
            raise RuntimeError(
                f"размер {relative} не совпал: ожидалось {expected_size}, получено {actual}"
            )


def publish_checkpoint(
    source: Path,
    destination_run: Path,
    *,
    step: int | None = None,
    keep: int = 1,
) -> dict[str, object]:
    if not source.is_dir():
        raise FileNotFoundError(f"нет checkpoint: {source}")
    step = step if step is not None else _checkpoint_step(source)
    if step is None:
        raise ValueError(f"не удалось определить шаг из имени {source.name}")
    if keep < 1:
        raise ValueError("keep должен быть >= 1")

    destination_run.mkdir(parents=True, exist_ok=True)
    target = destination_run / f"checkpoint-{step}"
    if target.exists():
        raise FileExistsError(f"в назначении уже есть {target.name}")

    shutil.copytree(source, target)
    _verify_copy(source, target)

    last = destination_run / "last_checkpoint.json"
    payload = {"path": target.name, "step": step}
    temporary = last.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload), encoding="utf-8")
    temporary.replace(last)

    removed: list[str] = []
    if keep > 0:
        found = sorted(
            (candidate_step, candidate)
            for candidate in destination_run.iterdir()
            if (candidate_step := _checkpoint_step(candidate)) is not None
        )
        for candidate_step, candidate in found[: max(0, len(found) - keep)]:
            if candidate_step == step:
                continue
            shutil.rmtree(candidate)
            removed.append(candidate.name)

    return {"published": target.name, "step": step, "removed": removed}


def main() -> int:
    parser = argparse.ArgumentParser(description="Publish local checkpoint to Drive run")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--step", type=int, default=None)
    parser.add_argument("--keep", type=int, default=1)
    args = parser.parse_args()
    result = publish_checkpoint(
        args.source, args.destination, step=args.step, keep=args.keep
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
