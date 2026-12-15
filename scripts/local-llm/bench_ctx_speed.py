"""Measures decode speed and VRAM of a local model for a grid of settings.

The question this answers: how much context can the main model keep while
staying above the required tokens per second. The context length is not free:
the KV cache grows linearly, eats VRAM, and when it does not fit it silently
falls back to the CPU, which is ten times slower.

Every run therefore checks three things before it measures anything:

1. how much VRAM was free before the load;
2. whether llama.cpp reported the model as fitting (a negative "unaccounted"
   in its memory breakdown means it does not);
3. the real prompt token count of the filled context.

Usage:
    python bench_ctx_speed.py --model gemma3-12b-antislop --grid "8192:q8_0,32768:q4_0"
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "local-llm"))
import vram_report  # noqa: E402

BASE = Path(
    __import__("os").environ.get(
        "LOCAL_LLM_DIR", Path.home() / "AppData" / "Local" / "Temp" / "opencode" / "local-llm"
    )
)
LLMCTL = REPO / "scripts" / "local-llm" / "llmctl.py"
LLAMA_LOG = BASE / "run" / "llama.log"
PORT = 8080

SYSTEM = "You are a roleplay partner. Answer in the language of the user, in character, with dialogue and actions."


def request(payload: dict, timeout: int = 900) -> dict:
    body = json.dumps(payload).encode("utf-8")
    http_request = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(http_request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        return {"error": error.read().decode("utf-8", errors="replace")[:400]}
    except Exception as error:
        return {"error": str(error)}


def fill_context(model: str, ctx: int) -> int:
    """Sends a prompt of about 90 % of the context and returns its tokens."""

    # Russian text is roughly 2.2 characters per token. The exact count is
    # checked from the server response: if the request does not fit, the
    # filler is shortened and the request is repeated.
    for ratio in (0.85, 0.7, 0.5):
        target = int(ctx * ratio)
        filler = ("Марфа, я стою у порога трактира и жду. " * (target // 2))[: int(target * 2.0)]
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": filler},
            ],
            "max_tokens": 1,
            "temperature": 0.7,
            "stream": False,
        }
        answer = request(payload)
        if "error" in answer:
            print(f"   fill failed ({ratio:.0%}): {answer['error'][:160]}", flush=True)
            continue
        return int(answer.get("usage", {}).get("prompt_tokens", 0))
    return 0


def decode_speed(model: str, tokens: int = 256) -> tuple[float, float]:
    """Returns (tokens per second, seconds per request)."""

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": "Расскажи, что происходит вокруг, и ответь за персонажа."},
        ],
        "max_tokens": tokens,
        "temperature": 0.7,
        "stream": False,
    }
    started = time.time()
    answer = request(payload)
    seconds = time.time() - started
    generated = int(answer.get("usage", {}).get("completion_tokens", 0))
    if not generated:
        if "error" in answer:
            print(f"   decode failed: {answer['error'][:200]}", flush=True)
        return 0.0, round(seconds, 1)
    return generated / max(seconds, 0.01), round(seconds, 1)


def wait_ready(deadline: float) -> bool:
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5) as response:
                if response.status == 200:
                    return True
        except Exception:
            time.sleep(2)
    return False


def restart_router(ctx: int, kv: str, parallel: int) -> None:
    # Stop and start explicitly: the router mode is what production uses, and
    # only the router honours the per-run context override.
    subprocess.run([sys.executable, str(LLMCTL), "stop"], capture_output=True, text=True)
    subprocess.run(
        [
            sys.executable,
            str(LLMCTL),
            "start",
            "--router",
            "--ctx-override",
            str(ctx),
            "--kv-type",
            kv,
            "--parallel",
            str(parallel),
        ],
        capture_output=True,
        text=True,
    )


def last_fit(target: int) -> dict:
    """Reads the memory breakdown of the last model fit from the server log."""

    if not LLAMA_LOG.exists():
        return {}
    report = vram_report.server_usage()
    # The model fits when the weights, the KV cache and the compute buffer
    # leave at least the target margin free. The "self" figure of the
    # breakdown also counts the CUDA context and the allocator overhead, so
    # the three components are compared instead of the total.
    free = report.get("card_free_at_load") or 0
    used = (report.get("weights") or 0) + (report.get("kv") or 0) + (report.get("compute") or 0)
    report["vram_used"] = round(used, 1)
    report["vram_margin"] = round(free - used, 1)
    report["fits"] = free - used >= target
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="gemma3-12b-antislop")
    parser.add_argument("--grid", default="8192:q8_0,16384:q8_0,32768:q8_0,32768:q4_0")
    parser.add_argument("--parallel", type=int, default=1, help="parallel slots (one chat needs one)")
    parser.add_argument("--min-free", type=int, default=7300, help="required free VRAM before the run, MiB")
    parser.add_argument("--skip-filled", action="store_true", help="do not fill the context before measuring")
    args = parser.parse_args()

    rows = []
    for spec in args.grid.split(","):
        ctx_text, kv = spec.split(":")
        ctx = int(ctx_text)
        print(f"=== ctx {ctx}, KV {kv} ===", flush=True)
        restart_router(ctx, kv, args.parallel)
        if not wait_ready(time.time() + 300):
            print("server did not start", flush=True)
            continue
        free_before = vram_report.gpu_usage()["free"]
        print(f"   free VRAM before the load: {free_before} МБ", flush=True)

        # The first request loads the model, the second one warms up the
        # compute graphs: the very first decode is noticeably slower.
        decode_speed(args.model, tokens=32)
        decode_speed(args.model, tokens=32)
        server = last_fit(256)
        speed, seconds = decode_speed(args.model)
        filled = 0
        speed_filled = 0.0
        if not args.skip_filled:
            filled = fill_context(args.model, ctx)
            if filled:
                speed_filled, _ = decode_speed(args.model)
        row = {
            "ctx": ctx,
            "kv": kv,
            "free_before": free_before,
            "fits": server.get("fits"),
            "vram_margin": server.get("vram_margin"),
            "vram_used": server.get("vram_used"),
            "tok_s_empty": round(speed, 1),
            "tok_s_filled": round(speed_filled, 1),
            "prompt_tokens": filled,
            "vram_server_mb": server.get("total"),
            "vram_weights": server.get("weights") or server.get("model"),
            "vram_kv": server.get("kv") if server.get("kv") is not None else server.get("context"),
            "vram_compute": server.get("compute"),
            "unaccounted": server.get("unaccounted"),
            "seconds": seconds,
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    print("\n=== summary ===")
    for row in rows:
        print(
            f"ctx {row['ctx']:>6} {row['kv']:>5} | free {row['free_before']:>5} МБ | "
            f"влезает: {'да' if row['fits'] else 'НЕТ'} (запас {row['vram_margin']} МБ) | "
            f"empty {row['tok_s_empty']:>5} tok/s | filled {row['tok_s_filled']:>5} tok/s | "
            f"VRAM {row['vram_server_mb']} МБ (веса {row['vram_weights']}, KV {row['vram_kv']})"
        )


if __name__ == "__main__":
    main()
