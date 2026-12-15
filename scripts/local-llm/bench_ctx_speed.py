"""Measures decode speed and VRAM of a local model for a grid of settings.

The question this answers: how much context can the main model keep while
staying above the required tokens per second. The context length is not free:
the KV cache grows linearly and eats VRAM, and a bigger cache slows the decode
down as well.

The model is served through the same llama.cpp router as in production, so
the numbers include the router overhead.

Usage:
    python bench_ctx_speed.py --model gemma3-12b-antislop --grid "8192:q8_0,16384:q8_0,32768:q8_0,32768:q4_0"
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
    """Sends a prompt of about the size of the context and returns its tokens."""

    # Roughly 4 characters per token for Russian text.
    filler = ("Марфа, я стою у порога трактира и жду. " * (ctx // 4))[: ctx * 4]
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
    return int(answer.get("usage", {}).get("prompt_tokens", 0))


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


def restart_router(ctx: int, kv: str) -> None:
    subprocess.run(
        [
            sys.executable,
            str(LLMCTL),
            "restart",
            "--ctx-override",
            str(ctx),
            "--kv-type",
            kv,
        ],
        capture_output=True,
        text=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="gemma3-12b-antislop")
    parser.add_argument("--grid", default="8192:q8_0,16384:q8_0,32768:q8_0,32768:q4_0")
    parser.add_argument("--skip-filled", action="store_true", help="do not fill the context before measuring")
    args = parser.parse_args()

    rows = []
    for spec in args.grid.split(","):
        ctx_text, kv = spec.split(":")
        ctx = int(ctx_text)
        print(f"=== ctx {ctx}, KV {kv} ===", flush=True)
        restart_router(ctx, kv)
        if not wait_ready(time.time() + 300):
            print("server did not start", flush=True)
            continue
        # The model loads on the first request.
        decode_speed(args.model, tokens=32)
        server = vram_report.server_usage()
        speed, seconds = decode_speed(args.model)
        filled = 0
        if not args.skip_filled:
            filled = fill_context(args.model, ctx)
            speed_filled, seconds_filled = decode_speed(args.model)
        else:
            speed_filled, seconds_filled = 0.0, 0.0
        row = {
            "ctx": ctx,
            "kv": kv,
            "tok_s_empty": round(speed, 1),
            "tok_s_filled": round(speed_filled, 1),
            "prompt_tokens": filled,
            "vram_server_mb": server.get("total"),
            "vram_weights": server.get("weights") or server.get("model"),
            "vram_kv": server.get("kv") if server.get("kv") is not None else server.get("context"),
            "vram_compute": server.get("compute"),
            "seconds": seconds,
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    print("\n=== summary ===")
    for row in rows:
        print(
            f"ctx {row['ctx']:>6} {row['kv']:>5} | "
            f"empty {row['tok_s_empty']:>5} tok/s | filled {row['tok_s_filled']:>5} tok/s | "
            f"VRAM {row['vram_server_mb']} МБ (веса {row['vram_weights']}, KV {row['vram_kv']})"
        )


if __name__ == "__main__":
    main()
