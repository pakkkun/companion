"""Downloads local GGUF weights and verifies them by SHA-256.

The HuggingFace CDN is unreachable from this machine (TLS reset on us.aws.cdn.hf.co),
so the default source is the Ollama registry: it serves the very same GGUF blobs
over Cloudflare and works at ~5 MB/s.

Weights are marked read-only after the download: the models are used for inference only.

Usage:
    python fetch_gguf.py --model qwen3.5:9b-q4_K_M --label qwen35-9b
    python fetch_gguf.py --url https://.../model.gguf --sha256 <hex> --label my-model
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DEFAULT_DIR = Path.home() / "AppData" / "Local" / "Temp" / "opencode" / "local-llm" / "models"
REGISTRY = "https://registry.ollama.ai/v2/library"
MANIFEST_ACCEPT = ", ".join(
    [
        "application/vnd.docker.distribution.manifest.v2+json",
        "application/vnd.oci.image.manifest.v1+json",
        "application/vnd.oci.image.index.v1+json",
    ]
)
CHUNK = 1024 * 1024


def http_request(url: str, accept: str | None = None, timeout: int = 120) -> urllib.request.Request:
    headers = {"User-Agent": "Mozilla/5.0"}
    if accept:
        headers["Accept"] = accept
    return urllib.request.Request(url, headers=headers)


def resolve_ollama_blob(tag: str, layer_kind: str = "model") -> tuple[str, str, int]:
    """Returns (blob_url, sha256_digest, size) for an Ollama library tag.

    layer_kind selects the manifest layer: the weights ("model") or the vision
    projector ("projector"), which is a separate blob for multimodal models.
    """

    if ":" not in tag:
        raise SystemExit(f"tag must look like model:variant, got {tag!r}")
    model, variant = tag.split(":", 1)
    url = f"{REGISTRY}/{model}/manifests/{variant}"
    with urllib.request.urlopen(http_request(url, MANIFEST_ACCEPT), timeout=60) as response:
        manifest = json.load(response)

    media_type = f"application/vnd.ollama.image.{layer_kind}"
    layer = next(
        (item for item in manifest.get("layers", []) if item.get("mediaType") == media_type),
        None,
    )
    if layer is None:
        raise SystemExit(f"no {layer_kind} layer in manifest for {tag}")
    return f"{REGISTRY}/{model}/blobs/{layer['digest']}", layer["digest"].split(":")[-1], int(layer["size"])


def download_blob(url: str, target: Path, parts: int = 6) -> None:
    """Downloads a blob with parallel range requests and writes it to target."""

    with urllib.request.urlopen(http_request(url), timeout=60) as response:
        total = int(response.headers.get("Content-Length") or 0)
        supports_range = response.headers.get("Accept-Ranges") == "bytes"

    if not supports_range or total == 0:
        with urllib.request.urlopen(http_request(url), timeout=300) as response, open(target, "wb") as handle:
            while chunk := response.read(CHUNK):
                handle.write(chunk)
        return

    chunk_size = (total + parts - 1) // parts

    def fetch(index: int) -> None:
        start = index * chunk_size
        end = min(total - 1, start + chunk_size - 1)
        if start > end:
            return
        headers = {"User-Agent": "Mozilla/5.0", "Range": f"bytes={start}-{end}"}
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=600) as response:
            with open(target, "r+b") as handle:
                handle.seek(start)
                while chunk := response.read(CHUNK):
                    handle.write(chunk)

    with open(target, "wb") as handle:
        handle.truncate(total)

    with ThreadPoolExecutor(max_workers=parts) as pool:
        list(pool.map(fetch, range(parts)))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="Ollama library tag, for example qwen3.5:9b-q4_K_M")
    parser.add_argument("--url", help="direct URL to a GGUF file (used when the registry is not an option)")
    parser.add_argument("--sha256", help="expected SHA-256 of the file (mandatory with --url)")
    parser.add_argument("--label", required=True, help="file name without extension")
    parser.add_argument("--dir", default=str(DEFAULT_DIR), help="target directory")
    parser.add_argument("--parts", type=int, default=6, help="parallel range connections")
    parser.add_argument(
        "--layer",
        default="model",
        choices=["model", "projector"],
        help="manifest layer to fetch: model weights or the vision projector",
    )
    args = parser.parse_args()

    target_dir = Path(args.dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / f"{args.label}.gguf"

    if args.url:
        if not args.sha256:
            raise SystemExit("--url requires --sha256 to verify the download")
        url, expected, size = args.url, args.sha256.lower(), 0
    else:
        if not args.model:
            raise SystemExit("either --model or --url is required")
        url, expected, size = resolve_ollama_blob(args.model, args.layer)

    if target.exists():
        target.chmod(0o666)

    print(f"[get ] {args.label} <- {url} ({size / 1024**3:.2f} GB)", flush=True)
    started = time.time()
    download_blob(url, target, parts=args.parts)
    print(f"       downloaded in {(time.time() - started) / 60:.1f} min", flush=True)

    actual = sha256_file(target)
    if actual != expected:
        print(f"[fail] SHA-256 mismatch: got {actual}, expected {expected}", flush=True)
        raise SystemExit(1)

    print(f"[ok  ] SHA-256 verified: {actual}", flush=True)
    try:
        target.chmod(0o444)
    except OSError:
        pass
    print(f"       read-only: {target}", flush=True)


if __name__ == "__main__":
    main()
