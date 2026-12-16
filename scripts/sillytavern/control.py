"""Start, stop and inspect the bundled SillyTavern instance.

The web panel (scripts/control-panel/panel.py) and the CLI
(scripts/local-llm/llmctl.py st ...) both use this module, so the process
handling and the log location stay in one place.

Usage:
    python control.py start
    python control.py stop
    python control.py restart
    python control.py status
    python control.py logs --lines 40
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[2]
APP_DIR = REPO_ROOT / "data" / "sillytavern"
SERVE_SCRIPT = Path(__file__).with_name("serve.py")
LOG_DIR = Path(os.environ.get("LOCAL_LLM_DIR", Path.home() / "AppData" / "Local" / "Temp" / "opencode" / "local-llm")) / "run"
LOG_FILE = LOG_DIR / "sillytavern.log"

DEFAULT_PORT = 8000


def port() -> int:
    return int(os.environ.get("SILLYTAVERN_PORT", DEFAULT_PORT))


def alive(pid: int) -> bool:
    """Checks that the pid is still running.

    The answer of tasklist is parsed as CSV: the "no tasks" wording depends on
    the locale of Windows, and a Russian system would report a dead process as
    alive.
    """

    if pid <= 0:
        return False
    result = subprocess.run(
        ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
        capture_output=True,
        text=True,
        errors="replace",
    )
    for row in csv.reader((result.stdout or "").splitlines()):
        if any(field.strip() == str(pid) for field in row):
            return True
    return False


def process_ids() -> list[int]:
    """Finds the node process of this SillyTavern instance.

    The lookup goes through PowerShell and CIM: wmic is deprecated and is
    missing from current Windows builds, and without it the stop button would
    silently do nothing.
    """

    script = (
        "Get-CimInstance Win32_Process -Filter \"Name='node.exe'\" | "
        "ForEach-Object { \"$($_.ProcessId)|$($_.CommandLine)\" }"
    )
    result = subprocess.run(
        ["powershell", "-NoProfile", "-Command", script],
        capture_output=True,
        text=True,
        errors="replace",
    )
    pids = []
    for line in (result.stdout or "").splitlines():
        pid_text, _, command = line.strip().partition("|")
        if not pid_text.isdigit():
            continue
        if "server.js" not in command or f"--port {port()}" not in command:
            continue
        pids.append(int(pid_text))
    return pids


def wrapper_ids() -> list[int]:
    """Finds the python wrappers that launched this SillyTavern instance.

    The wrapper waits for node, so it usually exits with it. It is killed
    explicitly anyway: a wrapper left behind keeps the console and the log
    handle open.
    """

    script = (
        "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
        "ForEach-Object { \"$($_.ProcessId)|$($_.CommandLine)\" }"
    )
    result = subprocess.run(
        ["powershell", "-NoProfile", "-Command", script],
        capture_output=True,
        text=True,
        errors="replace",
    )
    pids = []
    for line in (result.stdout or "").splitlines():
        pid_text, _, command = line.strip().partition("|")
        if not pid_text.isdigit():
            continue
        if "sillytavern" in command.lower() and "serve.py" in command.lower():
            pids.append(int(pid_text))
    return pids


def http_ok(url: str, timeout: int = 5) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return response.status < 500
    except urllib.error.HTTPError as error:
        return error.code < 500
    except Exception:
        return False


def selected_profile() -> str:
    settings = REPO_ROOT / "data" / "sillytavern" / "data" / "default-user" / "settings.json"
    if not settings.exists():
        return ""
    try:
        data = json.loads(settings.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return ""
    manager = data.get("extension_settings", {}).get("connectionManager", {})
    selected = manager.get("selectedProfile")
    for item in manager.get("profiles", []):
        if item.get("id") == selected:
            return item.get("name", "")
    return ""


def status() -> dict:
    return {
        "running": http_ok(f"http://127.0.0.1:{port()}"),
        "profile": selected_profile(),
        "url": f"http://127.0.0.1:{port()}",
        "log": str(LOG_FILE),
    }


def start() -> str:
    if process_ids() or http_ok(f"http://127.0.0.1:{port()}", timeout=3):
        return "SillyTavern уже запущена"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    handle = LOG_FILE.open("a", encoding="utf-8")
    subprocess.Popen(
        [sys.executable, str(SERVE_SCRIPT)],
        cwd=str(REPO_ROOT),
        stdout=handle,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP,
        close_fds=True,
    )
    handle.close()
    return "SillyTavern запускается, подожди несколько секунд"


def stop() -> str:
    stopped = []
    for pid in process_ids() + wrapper_ids():
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, text=True)
        stopped.append(pid)
    for _ in range(30):
        if not any(alive(pid) for pid in stopped):
            break
        time.sleep(0.5)
    left = process_ids()
    if left:
        return f"остановлено: {stopped}, но остались процессы: {left}"
    return f"остановлено: {stopped}" if stopped else "SillyTavern не была запущена"


def restart() -> str:
    stop()
    return start()


def logs(lines: int = 40) -> str:
    if not LOG_FILE.exists():
        return "(лог пуст)"
    content = LOG_FILE.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(content[-lines:])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("start")
    sub.add_parser("stop")
    sub.add_parser("restart")
    sub.add_parser("status")
    logs_parser = sub.add_parser("logs")
    logs_parser.add_argument("--lines", type=int, default=40)

    args = parser.parse_args()
    if args.command == "start":
        print(start())
    elif args.command == "stop":
        print(stop())
    elif args.command == "restart":
        print(restart())
    elif args.command == "status":
        state = status()
        print("status: " + ("running" if state["running"] else "stopped"))
        print(f"url:    {state['url']}")
        print(f"profile: {state['profile'] or '—'}")
    elif args.command == "logs":
        print(logs(args.lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
