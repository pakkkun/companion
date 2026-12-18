"""Перенос exact random weights, processor и dataset в Colab без их публикации в git."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _entries(student: Path, data: Path, config: Path) -> list[tuple[str, Path]]:
    entries: list[tuple[str, Path]] = []
    for prefix, root in (("student", student), ("data", data)):
        for path in sorted(root.rglob("*")):
            if path.is_file() and not path.name.endswith(".tmp"):
                entries.append((f"{prefix}/{path.relative_to(root).as_posix()}", path))
    entries.append(("distillation.yaml", config))
    return entries


def create_training_bundle(
    *, student: Path, data: Path, config: Path, output: Path
) -> dict[str, Any]:
    if not (student / "processor" / "tokenizer.json").is_file():
        raise ValueError("в student отсутствует processor/tokenizer.json")
    dataset_manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    if dataset_manifest.get("personal_data") is not False:
        raise ValueError("bundle допускает только synthetic non-personal dataset")
    entries = _entries(student, data, config)
    files = {
        name: {"sha256": _sha256_path(path), "bytes": path.stat().st_size}
        for name, path in entries
    }
    manifest = {
        "schema": "companion-training-bundle-v1",
        "personal_data": False,
        "files": files,
        "dataset_sha256": dataset_manifest["dataset_sha256"],
        "training_start_allowed": dataset_manifest["training_start_allowed"],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_STORED) as archive:
        for name, path in entries:
            archive.write(path, name)
        archive.writestr(
            "bundle_manifest.json",
            json.dumps(manifest, ensure_ascii=False, indent=2),
        )
    temporary.replace(output)
    return {
        "bundle": str(output),
        "bytes": output.stat().st_size,
        "sha256": _sha256_path(output),
        "files": len(entries),
        "training_start_allowed": manifest["training_start_allowed"],
    }


def _safe_destination(root: Path, name: str) -> Path:
    relative = PurePosixPath(name)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ValueError("небезопасный путь в training bundle")
    destination = root.joinpath(*relative.parts).resolve()
    try:
        destination.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError("training bundle выходит за destination") from exc
    return destination


def extract_training_bundle(bundle: Path, destination: Path) -> dict[str, Any]:
    """Проверить каждый файл после распаковки; чужие weights не скачиваются."""
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bundle) as archive:
        manifest = json.loads(archive.read("bundle_manifest.json"))
        if manifest.get("schema") != "companion-training-bundle-v1":
            raise ValueError("неподдерживаемый training bundle")
        for name, expected in manifest["files"].items():
            source = _safe_destination(destination, name)
            source.parent.mkdir(parents=True, exist_ok=True)
            temporary = source.with_suffix(source.suffix + ".tmp")
            with archive.open(name) as reader, temporary.open("wb") as writer:
                for chunk in iter(lambda: reader.read(1024 * 1024), b""):
                    writer.write(chunk)
            if _sha256_path(temporary) != expected["sha256"]:
                raise ValueError(f"hash mismatch: {name}")
            temporary.replace(source)
    return {
        "student": destination / "student",
        "processor": destination / "student" / "processor",
        "data": destination / "data",
        "config": destination / "distillation.yaml",
        "files": len(manifest["files"]),
        "training_start_allowed": manifest["training_start_allowed"],
    }


__all__ = ["create_training_bundle", "extract_training_bundle"]
