"""Starts llama-server with read-only weights and prints the OpenAI-compatible endpoint.

The model file is never opened for writing; llama.cpp maps it read-only anyway.
The weights themselves are additionally marked read-only on disk by fetch_gguf.py.

Usage:
    python serve_local.py --model qwen35-9b --ngl 99 --ctx 32768
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DEFAULT_DIR = Path.home() / "AppData" / "Local" / "Temp" / "opencode" / "local-llm"
MODELS_DIR = DEFAULT_DIR / "models"
LLAMACPP_DIR = DEFAULT_DIR / "llamacpp"


def find_exe(name: str) -> Path:
    matches = sorted(LLAMACPP_DIR.rglob(f"{name}.exe"))
    if not matches:
        raise SystemExit(
            f"{name}.exe not found under {LLAMACPP_DIR}. "
            "Download a Windows CUDA build of llama.cpp there first."
        )
    return matches[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="", help="model label, matches models/<label>.gguf (not needed in router mode)")
    parser.add_argument("--ngl", type=int, default=99, help="layers offloaded to the GPU (0 = CPU only)")
    parser.add_argument("--ctx", type=int, default=32768, help="context size")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--threads", type=int, default=0, help="CPU threads (0 = auto)")
    parser.add_argument("--flash-attn", action="store_true", help="enable flash attention")
    parser.add_argument(
        "--mmproj",
        default="",
        help="vision projector file (without extension) in models/; without it the model cannot see images",
    )
    parser.add_argument(
        "--no-mmproj-offload",
        action="store_true",
        help="keep the vision projector in RAM instead of VRAM (saves ~0.9 GB of VRAM)",
    )
    parser.add_argument(
        "--sleep-idle",
        type=int,
        default=0,
        help="seconds of idleness after which the server unloads the model (0 = never); "
        "the next request wakes it up, so VRAM is freed while idle",
    )
    parser.add_argument(
        "--kv-type",
        default="",
        help="KV cache type for both K and V (f16, q8_0, q4_0, ...); q8_0 halves the "
        "cache and roughly doubles the context that fits in VRAM",
    )
    parser.add_argument(
        "--chat-template-kwargs",
        default="",
        help='JSON with default chat template params for every request, e.g. '
        '\'{"enable_thinking": false}\'; a request may still override them',
    )
    parser.add_argument(
        "--router",
        action="store_true",
        help="run in router mode: serve every model from --models-dir and load the "
        "one requested by name, unloading the others when VRAM runs out",
    )
    parser.add_argument("--models-preset", default="", help="INI file with per-model settings (router mode)")
    parser.add_argument("--models-max", type=int, default=1, help="how many models may stay loaded (router mode)")
    parser.add_argument(
        "--parallel",
        type=int,
        default=0,
        help="number of parallel slots (0 = auto); one user with one chat needs a single slot, "
        "and every extra slot costs VRAM",
    )
    parser.add_argument(
        "--fit-target",
        type=int,
        default=256,
        help="MiB of VRAM that llama.cpp must leave free when it fits a model; a larger "
        "margin makes it move layers to the CPU instead of using the whole card",
    )
    parser.add_argument(
        "--models-memory-margin",
        type=int,
        default=1024,
        help="MiB of VRAM to keep free; models are unloaded until one fits (router mode)",
    )
    args = parser.parse_args()

    if args.router:
        command = [
            str(find_exe("llama-server")),
            "--models-dir",
            str(MODELS_DIR),
            "--models-max",
            str(args.models_max),
            "--models-memory-margin",
            str(args.models_memory_margin),
            "--host",
            args.host,
            "--port",
            str(args.port),
            "--no-webui",
            # Verbosity 4 makes llama.cpp report its own memory breakdown:
            # model, KV cache and compute buffers per device. It is the only
            # reliable way to tell how much VRAM the server itself uses.
            "-lv",
            "4",
        ]
        if args.parallel > 0:
            command += ["--parallel", str(args.parallel)]
        if args.fit_target > 0:
            command += ["--fit-target", str(args.fit_target)]
        if args.models_preset:
            command += ["--models-preset", args.models_preset]
        if args.sleep_idle > 0:
            command += ["--sleep-idle-seconds", str(args.sleep_idle)]
        return run(command, args.host, args.port)

    model_path = MODELS_DIR / f"{args.model}.gguf"
    if not model_path.exists():
        raise SystemExit(f"model not found: {model_path}")

    command = [
        str(find_exe("llama-server")),
        "-m",
        str(model_path),
        "-ngl",
        str(args.ngl),
        "-c",
        str(args.ctx),
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--alias",
        args.model,
        "--no-webui",
        "-lv",
        "4",
    ]
    if args.mmproj:
        projector_path = MODELS_DIR / f"{args.mmproj}.gguf"
        if not projector_path.exists():
            raise SystemExit(f"projector not found: {projector_path}")
        command += ["--mmproj", str(projector_path)]
        if args.no_mmproj_offload:
            command += ["--no-mmproj-offload"]
    if args.threads:
        command += ["-t", str(args.threads)]
    if args.flash_attn:
        command += ["-fa", "on"]
    if args.sleep_idle > 0:
        command += ["--sleep-idle-seconds", str(args.sleep_idle)]
    if args.kv_type:
        command += ["-ctk", args.kv_type, "-ctv", args.kv_type]
    if args.chat_template_kwargs:
        command += ["--chat-template-kwargs", args.chat_template_kwargs]

    return run(command, args.host, args.port)


def run(command: list[str], host: str, port: int) -> None:
    environment = dict(os.environ)
    environment["LLAMA_CACHE"] = str(DEFAULT_DIR / "cache")

    # llama-server is a console program: without CREATE_NO_WINDOW it allocates
    # its own console window when the supervisor runs detached.
    creation_flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0

    print(f"[serve] {' '.join(command)}", flush=True)
    print(f"[serve] OpenAI-compatible endpoint: http://{host}:{port}/v1", flush=True)

    # The child gets a hidden console of its own, so its stdout would be lost.
    # We redirect it to a file: llama.cpp reports its own buffer sizes there,
    # which is the only reliable way to tell how much VRAM the server uses.
    log_path = DEFAULT_DIR / "run" / "llama.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = log_path.open("a", encoding="utf-8", errors="replace")
    log.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} llama-server {' '.join(command)}\n")
    log.flush()
    try:
        raise SystemExit(
            subprocess.call(
                command,
                env=environment,
                creationflags=creation_flags,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        )
    except KeyboardInterrupt:
        print("[serve] stopped", flush=True)
    finally:
        log.close()


if __name__ == "__main__":
    main()
