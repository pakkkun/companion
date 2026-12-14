"""Manages the local llama.cpp server as a background service.

The server is a separate process by design: OpenCode talks to it over the
OpenAI-compatible HTTP API, so it can also be used from anything else. This
script replaces "start a console window and keep it open" with start/stop/
status/logs commands and an optional autostart entry.

The model unloads itself after --sleep-idle seconds of idleness and wakes on the
next request, so leaving the service running does not hold VRAM permanently.

Usage:
    python llmctl.py start [--model qwen35-9b-unc] [--sleep-idle 600]
    python llmctl.py stop
    python llmctl.py restart
    python llmctl.py status
    python llmctl.py logs [--lines 40]
    python llmctl.py autostart on|off|status
"""

from __future__ import annotations

import argparse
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
MODELS_FILE = Path(__file__).with_name("models.json")
RUN_DIR = BASE / "run"
PID_FILE = RUN_DIR / "server.pid"
STATE_FILE = RUN_DIR / "server.json"
LOG_FILE = RUN_DIR / "server.log"

DEFAULT_PROFILE = {
    "model": "qwen35-9b-unc",
    "mmproj": "qwen35-9b-mmproj",
    "ctx": 32768,
    "ngl": 99,
    "port": 8080,
    "host": "127.0.0.1",
    "sleep_idle": 900,
    "no_mmproj_offload": True,
    "flash_attn": True,
    # f16 KV at 32k costs ~1 GB of VRAM; q8_0 halves it and is what makes 32k
    # fit with a usable margin on an 8 GB card.
    "kv_type": "q8_0",
}


def model_defaults(label: str) -> dict:
    """Returns the per-model defaults recorded in models.json."""

    if not MODELS_FILE.exists():
        return {}
    try:
        entries = json.loads(MODELS_FILE.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    for entry in entries:
        if entry.get("label") == label:
            return entry
    return {}


def run_dir() -> Path:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    return RUN_DIR


def read_state() -> dict:
    if not STATE_FILE.exists():
        return {}
    try:
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def process_alive(pid: int) -> bool:
    """Checks that the pid is still alive.

    The service is a python process that supervises llama-server, so the image
    name is not fixed; tasklist is asked only whether the pid exists at all.
    """

    if pid <= 0:
        return False
    result = subprocess.run(
        ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
        capture_output=True,
        text=True,
    )
    output = (result.stdout or "").strip()
    return bool(output) and "No tasks" not in output and "INFO:" not in output


def server_pid() -> int:
    """Finds our server process, trusting the pid file but verifying it."""

    if PID_FILE.exists():
        try:
            pid = int(PID_FILE.read_text(encoding="utf-8").strip())
        except ValueError:
            pid = 0
        if process_alive(pid):
            return pid
        PID_FILE.unlink(missing_ok=True)
    return 0


def health(port: int, timeout: int = 3) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=timeout):
            return True
    except Exception:
        return False


def model_info(port: int) -> dict:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5) as response:
            body = json.load(response)
        data = (body.get("data") or [{}])[0]
        return {
            "id": data.get("id", "?"),
            "ctx": (data.get("meta") or {}).get("n_ctx"),
            "input": ",".join(((data.get("architecture") or {}).get("input_modalities")) or []),
        }
    except Exception:
        return {}


def vram_mb() -> int | None:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
        )
        return int(result.stdout.strip().splitlines()[0])
    except Exception:
        return None


def python_exe() -> Path:
    return Path(sys.executable)


def serve_script() -> Path:
    return Path(__file__).with_name("serve_local.py")


def start(args: argparse.Namespace) -> int:
    pid = server_pid()
    if pid:
        print(f"already running (pid {pid})")
        print_status()
        return 0

    defaults = dict(DEFAULT_PROFILE)
    # models.json holds benchmark settings (small context for speed runs); the
    # service keeps its own context size, so only ngl is reused from there.
    defaults["ngl"] = int(model_defaults(args.model).get("ngl") or defaults["ngl"])
    if args.ctx is not None:
        defaults["ctx"] = args.ctx
    if args.ngl is not None:
        defaults["ngl"] = args.ngl
    if args.port is not None:
        defaults["port"] = args.port
    if args.sleep_idle is not None:
        defaults["sleep_idle"] = args.sleep_idle
    if getattr(args, "kv_type", None) is not None:
        defaults["kv_type"] = args.kv_type
    if args.no_mmproj:
        defaults["mmproj"] = ""
    elif args.mmproj is not None:
        defaults["mmproj"] = args.mmproj

    model_path = MODELS_DIR / f"{args.model}.gguf"
    if not model_path.exists():
        print(f"model file missing: {model_path}")
        return 1

    run_dir()
    command = [
        str(python_exe()),
        str(serve_script()),
        "--model",
        args.model,
        "--ngl",
        str(defaults["ngl"]),
        "--ctx",
        str(defaults["ctx"]),
        "--port",
        str(defaults["port"]),
        "--host",
        defaults["host"],
    ]
    if defaults["mmproj"]:
        command += ["--mmproj", defaults["mmproj"]]
        if defaults["no_mmproj_offload"]:
            command += ["--no-mmproj-offload"]
    if defaults["flash_attn"]:
        command += ["--flash-attn"]
    if defaults["sleep_idle"] > 0:
        command += ["--sleep-idle", str(defaults["sleep_idle"])]
    if defaults.get("kv_type"):
        command += ["--kv-type", defaults["kv_type"]]

    log = LOG_FILE.open("a", encoding="utf-8")
    log.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} start {' '.join(command)}\n")
    log.flush()

    creation_flags = 0
    if os.name == "nt":
        # Detach so the server outlives the terminal that started it.
        creation_flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP

    process = subprocess.Popen(
        command,
        stdout=log,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        creationflags=creation_flags,
        close_fds=True,
    )
    log.close()

    state = {
        "model": args.model,
        "port": defaults["port"],
        "mmproj": defaults["mmproj"],
        "ctx": defaults["ctx"],
        "ngl": defaults["ngl"],
        "sleep_idle": defaults["sleep_idle"],
        "kv_type": defaults.get("kv_type", ""),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "command": command,
    }
    PID_FILE.write_text(str(process.pid), encoding="utf-8")
    STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"starting {args.model} on port {defaults['port']} (pid {process.pid}) ...", flush=True)
    deadline = time.time() + 300
    while time.time() < deadline:
        if health(defaults["port"]):
            print("ready")
            print_status()
            return 0
        if not process_alive(process.pid):
            print("server exited during startup, see logs:")
            tail(20)
            return 1
        time.sleep(2)
    print("server did not become healthy in 300 s, see logs:")
    tail(20)
    return 1


def stop(args: argparse.Namespace | None = None) -> int:
    pid = server_pid()
    if not pid:
        print("not running")
        return 0
    subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, text=True)
    # The server reloads nothing on exit, but the pid file must not point at a
    # reused pid, so it is removed only after the process is really gone.
    for _ in range(30):
        if not process_alive(pid):
            break
        time.sleep(0.5)
    PID_FILE.unlink(missing_ok=True)
    print(f"stopped (pid {pid})")
    used = vram_mb()
    if used is not None:
        print(f"vram now: {used} MB")
    return 0


def tail(lines: int = 20) -> None:
    if not LOG_FILE.exists():
        print("no log yet")
        return
    content = LOG_FILE.read_text(encoding="utf-8", errors="replace").splitlines()
    for line in content[-lines:]:
        print(line)


def print_status() -> None:
    pid = server_pid()
    state = read_state()
    if not pid:
        print("status: stopped")
        used = vram_mb()
        if used is not None:
            print(f"vram:   {used} MB")
        return

    port = int(state.get("port") or DEFAULT_PROFILE["port"])
    info = model_info(port)
    used = vram_mb()
    print("status: running")
    print(f"pid:    {pid}")
    print(f"model:  {info.get('id', state.get('model', '?'))}")
    print(f"url:    http://127.0.0.1:{port}/v1")
    if info.get("ctx"):
        print(f"ctx:    {info['ctx']}")
    if info.get("input"):
        print(f"input:  {info['input']}")
    if used is not None:
        print(f"vram:   {used} MB")
    if state.get("started"):
        print(f"since:  {state['started']}")


def autostart(action: str) -> int:
    """Creates or removes a Startup-folder shortcut, no admin rights needed."""

    startup = Path(os.environ["APPDATA"]) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup"
    shortcut = startup / "companion-local-llm.cmd"
    if action == "status":
        print(f"autostart: {'on' if shortcut.exists() else 'off'}")
        if shortcut.exists():
            print(shortcut)
        return 0
    if action == "off":
        shortcut.unlink(missing_ok=True)
        print("autostart: off")
        return 0

    startup.mkdir(parents=True, exist_ok=True)
    script = f'@echo off\r\n"{python_exe()}" "{Path(__file__).resolve()}" start\r\n'
    shortcut.write_text(script, encoding="utf-8")
    print("autostart: on")
    print(shortcut)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    start_parser = sub.add_parser("start", help="start the server in the background")
    start_parser.add_argument("--model", default=DEFAULT_PROFILE["model"])
    start_parser.add_argument("--mmproj", help="vision projector label (default: the one matching the model)")
    start_parser.add_argument("--no-mmproj", action="store_true", help="disable vision")
    start_parser.add_argument("--ctx", type=int)
    start_parser.add_argument("--ngl", type=int)
    start_parser.add_argument("--port", type=int)
    start_parser.add_argument("--sleep-idle", type=int, help="unload after N idle seconds (0 = never)")
    start_parser.add_argument(
        "--kv-type",
        help="KV cache type (f16, q8_0, ...); q8_0 halves the cache and buys twice the context",
    )

    sub.add_parser("stop", help="stop the server")
    sub.add_parser("restart", help="stop then start with the previous settings")
    sub.add_parser("status", help="show model, port, context and VRAM")
    logs_parser = sub.add_parser("logs", help="print the tail of the server log")
    logs_parser.add_argument("--lines", type=int, default=40)
    autostart_parser = sub.add_parser("autostart", help="run the server at logon")
    autostart_parser.add_argument("action", choices=["on", "off", "status"])

    args = parser.parse_args()

    if args.command == "start":
        return start(args)
    if args.command == "stop":
        return stop()
    if args.command == "restart":
        previous = read_state()
        stop()
        if not previous.get("model"):
            previous = dict(DEFAULT_PROFILE)
            previous.setdefault("mmproj", DEFAULT_PROFILE["mmproj"])
        restart_args = argparse.Namespace(
            model=previous["model"],
            mmproj=previous.get("mmproj") or None,
            no_mmproj=not previous.get("mmproj"),
            ctx=previous.get("ctx"),
            ngl=previous.get("ngl"),
            port=previous.get("port"),
            sleep_idle=previous.get("sleep_idle"),
            kv_type=previous.get("kv_type"),
        )
        return start(restart_args)
    if args.command == "status":
        print_status()
        return 0
    if args.command == "logs":
        tail(args.lines)
        return 0
    if args.command == "autostart":
        return autostart(args.action)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
