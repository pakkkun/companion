"""Checks the vision capability of a local model.

A model sees images only when its GGUF is paired with a vision projector
(mmproj); without the projector the server cannot accept an image at all and
the request hangs or fails. The probe starts the server with a projector,
sends a generated fixture and asks what is on it.

Usage:
    python vision_probe.py <label> [<label> ...]
"""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE = Path(os.environ.get("LOCAL_LLM_DIR", Path.home() / "AppData" / "Local" / "Temp" / "opencode" / "local-llm"))
MODELS_DIR = BASE / "models"
LLAMACPP = BASE / "llamacpp"
FIXTURES = BASE / "fixtures"
RESULTS = BASE / "vision_results.json"

# label, weights, projector file (without extension), n_gpu_layers, context
TARGETS = [
    ("qwen35-4b-q4km", "qwen35-4b-q4km.gguf", "qwen35-4b-mmproj.gguf", 99, 8192),
    ("gemma4-e4b-qat", "gemma4-e4b-qat.gguf", "gemma4-e4b-mmproj.gguf", 99, 8192),
    ("qwen35-9b-unc", "qwen35-9b-unc.gguf", "qwen35-9b-mmproj.gguf", 99, 8192),
]

QUESTIONS = [
    ("vision-shapes.png", "Что нарисовано на картинке? Перечисли фигуры и их цвета."),
    ("vision-shapes.png", "Какое число написано на картинке? Ответь одним числом."),
    ("vision-chart.png", "Какой столбец на графике самый высокий и какого он цвета? Ответь коротко."),
]


def find_exe(name: str) -> Path:
    matches = sorted(LLAMACPP.rglob(f"{name}.exe"))
    if not matches:
        raise SystemExit(f"{name}.exe not found under {LLAMACPP}")
    return matches[0]


def data_uri(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def wait_healthy(port: int, timeout: int = 300) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5):
                return True
        except Exception:
            time.sleep(2)
    return False


def ask(port: int, label: str, prompt: str, image: Path) -> str:
    payload = {
        "model": label,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_uri(image)}},
                ],
            }
        ],
        "max_tokens": 256,
        "temperature": 0.2,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        body = json.load(response)
    return body["choices"][0]["message"].get("content") or ""


def probe(label: str, weights: str, projector: str, ngl: int, ctx: int, port: int) -> dict:
    model_path = MODELS_DIR / weights
    projector_path = MODELS_DIR / projector
    if not model_path.exists():
        return {"label": label, "error": "weights missing"}
    if not projector_path.exists():
        return {"label": label, "error": "projector missing"}

    command = [
        str(find_exe("llama-server")),
        "-m",
        str(model_path),
        "--mmproj",
        str(projector_path),
        "-ngl",
        str(ngl),
        "-c",
        str(ctx),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--alias",
        label,
        "--no-webui",
    ]
    log = (BASE / f"vision-{label}.log").open("w", encoding="utf-8")
    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, text=True, errors="replace")
    try:
        if not wait_healthy(port):
            return {"label": label, "error": "server did not become healthy"}
        rows = []
        for fixture_name, question in QUESTIONS:
            fixture = FIXTURES / fixture_name
            try:
                text = ask(port, label, question, fixture)
            except Exception as error:
                rows.append({"question": question, "error": str(error)})
                continue
            rows.append({"fixture": fixture_name, "question": question, "answer": " ".join(text.split())[:400]})
        return {"label": label, "rows": rows}
    finally:
        process.terminate()
        try:
            process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            process.kill()
        log.close()


def main() -> None:
    labels = set(sys.argv[1:])
    results = []
    if RESULTS.exists():
        results = json.loads(RESULTS.read_text(encoding="utf-8"))
    for index, (label, weights, projector, ngl, ctx) in enumerate(TARGETS):
        if labels and label not in labels:
            continue
        print(f"\n=== {label}", flush=True)
        outcome = probe(label, weights, projector, ngl, ctx, 8780 + index)
        if outcome.get("error"):
            print(f"  error: {outcome['error']}", flush=True)
        else:
            for row in outcome["rows"]:
                if "answer" in row:
                    print(f"  Q: {row['question']}\n  A: {row['answer']}", flush=True)
                else:
                    print(f"  Q: {row['question']}\n  error: {row['error']}", flush=True)
        results = [item for item in results if item.get("label") != label]
        results.append(outcome)
        RESULTS.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
