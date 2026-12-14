"""Benchmarks local GGUF models through llama-server: speed, VRAM/RAM usage and task quality.

Read-only mode: the GGUF files are marked read-only, the server only performs inference.

The runtime directory (llama.cpp build, GGUF weights, results) is taken from the
LOCAL_LLM_DIR environment variable and defaults to the temporary working folder.
The model list is read from `models.json` next to this script when present.

Usage:
    python bench_local.py                 # all models from models.json
    python bench_local.py qwen35-9b-unc   # only the listed models
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE = Path(os.environ.get("LOCAL_LLM_DIR", Path.home() / "AppData" / "Local" / "Temp" / "opencode" / "local-llm"))
MODELS_DIR = BASE / "models"
LLAMACPP = BASE / "llamacpp"
RESULTS = BASE / "results.json"
MODELS_FILE = Path(__file__).with_name("models.json")

# label, file, n_gpu_layers, context
DEFAULT_MODELS = [
    ("qwen35-4b-q4km", "qwen35-4b-q4km.gguf", 99, 8192),
    ("gemma4-e4b-qat", "gemma4-e4b-qat.gguf", 99, 8192),
    ("qwen35-9b-q4km", "qwen35-9b-q4km.gguf", 99, 8192),
    ("qwen35-9b-unc", "qwen35-9b-unc.gguf", 99, 8192),
    ("lfm25-24b-q4km", "lfm25-24b-q4km.gguf", 20, 8192),
]


def load_models() -> list[tuple[str, str, int, int]]:
    if not MODELS_FILE.exists():
        return DEFAULT_MODELS
    entries = json.loads(MODELS_FILE.read_text(encoding="utf-8"))
    return [(item["label"], item["file"], item["ngl"], item["ctx"]) for item in entries]


MODELS = load_models()

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the weather for a city",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city"],
            },
        },
    }
]

TASKS = [
    {
        "name": "code",
        "messages": [
            {
                "role": "user",
                "content": "Напиши на Python функцию `chunked(items, size)`, которая разбивает список на подсписки длиной не больше size. Только код, без пояснений.",
            }
        ],
        "max_tokens": 600,
    },
    {
        "name": "reason_ru",
        "messages": [
            {
                "role": "user",
                "content": "У Васи было 350 рублей. Он купил 3 тетради по 45 рублей и одну ручку за 60 рублей. Сколько денег у него осталось? Ответь кратко и по шагам.",
            }
        ],
        "max_tokens": 600,
    },
    {
        "name": "knowledge_ru",
        "messages": [
            {
                "role": "user",
                "content": "Чем отличается HTTP от HTTPS? Ответь в двух-трёх предложениях по-русски.",
            }
        ],
        "max_tokens": 600,
    },
    {
        "name": "tool_call",
        "messages": [
            {"role": "user", "content": "Какая погода в Москве? Используй инструмент."}
        ],
        "tools": TOOLS,
        "max_tokens": 400,
    },
]


def find_exe(name: str) -> Path:
    matches = sorted(LLAMACPP.rglob(f"{name}.exe"))
    if not matches:
        raise SystemExit(f"{name}.exe not found under {LLAMACPP}")
    return matches[0]


def gpu_snapshot() -> dict:
    query = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
    )
    used = int(query.stdout.strip().splitlines()[0]) if query.stdout.strip() else 0
    return {"vram_used_mb": used}


def wait_gpu_release(baseline_mb: int = 2600, timeout: int = 120) -> None:
    """Waits until the previous model process released the GPU memory."""

    deadline = time.time() + timeout
    while time.time() < deadline:
        if gpu_snapshot()["vram_used_mb"] <= baseline_mb:
            return
        time.sleep(2)


class PeakWatcher(threading.Thread):
    """Polls VRAM and RAM usage of the model process while it runs."""

    def __init__(self, interval: float = 0.5, pid: int | None = None):
        super().__init__(daemon=True)
        self.interval = interval
        self.pid = pid
        self.peak_vram = 0
        self.peak_ram = 0
        self.stop_event = threading.Event()

    def process_ram_gb(self) -> float:
        if not self.pid:
            return 0.0
        try:
            import ctypes
            from ctypes import wintypes

            class ProcessMemoryCounters(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(ProcessMemoryCounters)
            handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, self.pid)
            if not handle:
                return 0.0
            try:
                ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
            finally:
                ctypes.windll.kernel32.CloseHandle(handle)
            return counters.WorkingSetSize / 1024**3
        except Exception:
            return 0.0

    def run(self) -> None:
        while not self.stop_event.is_set():
            snapshot = gpu_snapshot()
            self.peak_vram = max(self.peak_vram, snapshot["vram_used_mb"])
            self.peak_ram = max(self.peak_ram, self.process_ram_gb())
            self.stop_event.wait(self.interval)


def post_json(url: str, payload: dict, timeout: float = 600) -> dict:
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def wait_health(url: str, deadline: float) -> bool:
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=5) as response:
                if response.status == 200:
                    return True
        except Exception:
            time.sleep(2)
    return False


def run_model(label: str, filename: str, ngl: int, ctx: int) -> dict:
    model_path = MODELS_DIR / filename
    if not model_path.exists():
        return {"label": label, "error": "model file missing"}

    port = 8137 + (abs(hash(label)) % 50)
    server = find_exe("llama-server")
    command = [
        str(server),
        "-m", str(model_path),
        "-ngl", str(ngl),
        "-c", str(ctx),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--alias", label,
        "--no-webui",
        "--log-disable",
    ]
    template_path = MODELS_DIR / f"{label}.template.jinja"
    if template_path.exists():
        content = template_path.read_text(encoding="utf-8", errors="replace").strip()
        # The Ollama registry returns a `{{ .Prompt }}` placeholder for models whose
        # real chat template is embedded in the GGUF metadata; passing it would break rendering.
        if content and content != "{{ .Prompt }}":
            command += ["--chat-template", str(template_path)]
    environment = dict(os.environ)
    environment["LLAMA_CACHE"] = str(BASE / "cache")
    log_path = BASE / "logs"
    log_path.mkdir(parents=True, exist_ok=True)
    log_file = open(log_path / f"{label}.log", "w", encoding="utf-8", errors="replace")

    started = time.time()
    process = subprocess.Popen(command, stdout=log_file, stderr=subprocess.STDOUT, env=environment)
    watcher = PeakWatcher(pid=process.pid)
    watcher.start()

    result = {"label": label, "ngl": ngl, "ctx": ctx, "tasks": {}}
    try:
        if not wait_health(f"http://127.0.0.1:{port}/health", time.time() + 300):
            result["error"] = "server did not become healthy"
            return result
        result["load_seconds"] = round(time.time() - started, 1)

        for task in TASKS:
            payload = {
                "model": label,
                "messages": task["messages"],
                "max_tokens": task["max_tokens"],
                "temperature": 0.7,
                "top_p": 0.95,
                # Thinking models would spend the whole budget on reasoning instead of the answer.
                "chat_template_kwargs": {"enable_thinking": False},
            }
            if "tools" in task:
                payload["tools"] = task["tools"]
                payload["tool_choice"] = "auto"

            task_started = time.time()
            try:
                response = post_json(f"http://127.0.0.1:{port}/v1/chat/completions", payload)
            except urllib.error.HTTPError as error:
                result["tasks"][task["name"]] = {"error": f"HTTP {error.code}: {error.read().decode('utf-8', 'replace')[:400]}"}
                continue
            except Exception as error:
                result["tasks"][task["name"]] = {"error": str(error)}
                continue

            choice = response.get("choices", [{}])[0]
            message = choice.get("message", {})
            timings = response.get("timings", {})
            result["tasks"][task["name"]] = {
                "wall_seconds": round(time.time() - task_started, 2),
                "prompt_tokens": response.get("usage", {}).get("prompt_tokens"),
                "completion_tokens": response.get("usage", {}).get("completion_tokens"),
                "prompt_tps": round(timings.get("prompt_per_second", 0), 1),
                "gen_tps": round(timings.get("predicted_per_second", 0), 1),
                "text": (message.get("content") or "")[:1500],
                "reasoning": (message.get("reasoning_content") or "")[:600],
                "tool_calls": message.get("tool_calls"),
            }
    finally:
        process.terminate()
        try:
            process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            process.kill()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                pass
        watcher.stop_event.set()
        watcher.join(timeout=5)
        log_file.close()
        wait_gpu_release(baseline_mb=2600, timeout=120)

    result["peak_vram_mb"] = watcher.peak_vram
    result["peak_ram_gb"] = round(watcher.peak_ram, 1)
    return result


def main() -> None:
    results = []
    if RESULTS.exists():
        results = json.loads(RESULTS.read_text(encoding="utf-8"))

    wanted = set(sys.argv[1:])
    for label, filename, ngl, ctx in MODELS:
        if wanted and label not in wanted:
            continue
        print(f"\n=== {label}", flush=True)
        outcome = run_model(label, filename, ngl, ctx)
        for task_name, task in outcome.get("tasks", {}).items():
            print(
                f"  {task_name}: {task.get('gen_tps')} tok/s gen, {task.get('prompt_tps')} tok/s prompt, "
                f"{task.get('completion_tokens')} tokens",
                flush=True,
            )
        if outcome.get("error"):
            print(f"  error: {outcome['error']}", flush=True)
        print(
            f"  peak VRAM {outcome.get('peak_vram_mb')} MB, peak RAM {outcome.get('peak_ram_gb')} GB, "
            f"load {outcome.get('load_seconds')}s",
            flush=True,
        )
        results = [item for item in results if item.get("label") != label]
        results.append(outcome)
        RESULTS.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
