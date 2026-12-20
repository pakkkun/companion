"""Download the Qwen3.5-4B-antislop-es HF base for persona LoRA training.

Files land in data/models/qwen35-4b-antislop-es/ (repo layout preserved).
Resume-safe: huggingface_hub skips completed files.
"""
import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[1]
TARGET = REPO_DIR / "data" / "models" / "qwen35-4b-antislop-es"


def main() -> int:
    from huggingface_hub import snapshot_download

    TARGET.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(
        "ZeroByte-ai/Qwen3.5-4B-antislop-es",
        local_dir=str(TARGET),
        max_workers=4,
    )
    print(f"downloaded to {path}", flush=True)
    total = sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())
    print(f"total size: {total / 1e9:.2f} GB", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())