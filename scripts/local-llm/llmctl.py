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
    python llmctl.py st start|stop|restart|status|logs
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sillytavern"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import control as st_control  # noqa: E402
import vram_report  # noqa: E402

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


def stray_servers() -> list[tuple[int, str]]:
    """Returns the llama-server processes of this installation.

    The server is started as a child of the python wrapper, but llama.cpp can
    leave an instance behind when the wrapper dies: the process survives,
    keeps the port and the VRAM, and a later "stop" has no pid file to work
    with. The processes are therefore looked up by their own path, and only
    the ones from this installation are touched.
    """

    script = (
        "Get-Process -Name 'llama-server' -ErrorAction SilentlyContinue | "
        "ForEach-Object { \"$($_.Id)|$($_.Path)\" }"
    )
    result = subprocess.run(
        ["powershell", "-NoProfile", "-Command", script],
        capture_output=True,
        text=True,
        errors="replace",
    )
    found: list[tuple[int, str]] = []
    for line in (result.stdout or "").splitlines():
        pid_text, _, path = line.strip().partition("|")
        if not pid_text.isdigit():
            continue
        path = path.strip()
        if path and Path(path).is_relative_to(BASE):
            found.append((int(pid_text), path))
    return found


def kill_process_tree(pid: int) -> None:
    subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, text=True)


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
    The answer is parsed as CSV instead of matching the message text, because
    the "no tasks" wording depends on the locale of Windows.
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


def build_router_preset(ctx_override: int | None, kv_type: str, ngl: int | None) -> Path:
    """Writes the INI preset with per-model settings for the router server.

    llama.cpp overlays the router's own command-line options on top of every
    model preset, so the per-model values (context, projector) must live here
    and the router itself must be started without them.
    """

    lines = ["# generated by llmctl.py, do not edit by hand"]
    for entry in model_entries():
        label = entry.get("label")
        if not label:
            continue
        model_path = MODELS_DIR / f"{label}.gguf"
        if not complete(model_path, entry.get("size")):
            continue
        lines.append(f"\n[{label}]")
        lines.append(f"ctx-size = {ctx_override or entry.get('service_ctx') or entry.get('ctx') or 8192}")
        # ngl 99 means "put everything on the GPU". Writing it explicitly would
        # block llama.cpp from reducing the layer count when the KV cache does
        # not fit, and the model would end up with its cache on the CPU, which
        # is ten times slower. A smaller ngl is an explicit request and is kept.
        model_ngl = entry.get("ngl") or 99
        if ngl or model_ngl != 99:
            lines.append(f"gpu-layers = {ngl or model_ngl}")
        lines.append("flash-attn = on")
        # A model may ask for its own KV quantization: a bigger model with a
        # long context needs q4_0 to keep both the context and the speed.
        model_kv = entry.get("kv_type") or kv_type
        if model_kv:
            lines.append(f"cache-type-k = {model_kv}")
            lines.append(f"cache-type-v = {model_kv}")
        mmproj = entry.get("mmproj", "")
        if mmproj:
            projector_path = MODELS_DIR / f"{mmproj}.gguf"
            if not projector_path.exists():
                projector_path = MODELS_DIR / mmproj
            # A half-downloaded projector makes llama.cpp refuse the model, so
            # an incomplete file is ignored instead of breaking the preset.
            if complete(projector_path, entry.get("mmproj_size"), 100_000_000):
                lines.append(f"mmproj = {projector_path}")
                lines.append("no-mmproj-offload = on")

    run_dir()
    preset_path = RUN_DIR / "models.ini"
    preset_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return preset_path


def complete(path: Path, expected: int | None, minimum: int = 1_000_000_000) -> bool:
    """Checks that a weight file is fully downloaded.

    The expected size comes from the registry; without it only the presence of
    a plausible file is checked. A truncated GGUF makes llama.cpp fail to load
    the model, and the reason is not obvious from the error.
    """

    try:
        actual = path.stat().st_size
    except OSError:
        return False
    if expected:
        return actual == int(expected)
    return actual > minimum


def model_entries() -> list[dict]:
    if not MODELS_FILE.exists():
        return []
    try:
        entries = json.loads(MODELS_FILE.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    return [entry for entry in entries if isinstance(entry, dict)]


def start(args: argparse.Namespace) -> int:
    pid = server_pid()
    if pid and process_alive(pid):
        print(f"already running (pid {pid})")
        print_status()
        return 0
    if pid:
        # A leftover pid file after a crash would block every start.
        print(f"stale pid file (pid {pid}), the server is gone")
        PID_FILE.unlink(missing_ok=True)
        mark_stopped()

    # An orphan from an earlier session keeps the port, so the new server
    # could not bind it. Such leftovers are ours and are cleaned up first.
    leftovers = stray_servers()
    if leftovers:
        print(f"cleaning up leftover llama-server processes: {leftovers}")
        for leftover_pid, _ in leftovers:
            kill_process_tree(leftover_pid)
        for _ in range(30):
            if not stray_servers():
                break
            time.sleep(0.5)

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

    if getattr(args, "router", False):
        return start_router(args, defaults)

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


def start_router(args: argparse.Namespace, defaults: dict) -> int:
    """Starts llama-server in router mode: it loads the model named in the request."""

    # In router mode the context is a per-model setting (models.ini), and any
    # value on the command line would override every preset at once.
    preset_path = build_router_preset(
        ctx_override=getattr(args, "ctx_override", None),
        kv_type=defaults.get("kv_type", ""),
        ngl=args.ngl,
    )
    command = [
        str(python_exe()),
        str(serve_script()),
        "--router",
        "--models-preset",
        str(preset_path),
        "--models-max",
        str(args.models_max),
        "--models-memory-margin",
        str(args.models_memory_margin),
        "--port",
        str(defaults["port"]),
        "--host",
        defaults["host"],
    ]
    # One user with one chat needs a single slot. The extra slots of the auto
    # mode only reserve VRAM that the KV cache needs.
    if getattr(args, "parallel", None):
        command += ["--parallel", str(args.parallel)]

    log = LOG_FILE.open("a", encoding="utf-8")
    log.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} start router {' '.join(command)}\n")
    log.flush()

    creation_flags = 0
    if os.name == "nt":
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
        "mode": "router",
        "model": "",
        "port": defaults["port"],
        "ctx": defaults["ctx"],
        "ngl": defaults["ngl"],
        "sleep_idle": defaults["sleep_idle"],
        "kv_type": defaults.get("kv_type", ""),
        "preset": str(preset_path),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "command": command,
    }
    PID_FILE.write_text(str(process.pid), encoding="utf-8")
    STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"starting router on port {defaults['port']} (pid {process.pid}) ...", flush=True)
    deadline = time.time() + 300
    while time.time() < deadline:
        if health(defaults["port"]):
            print("ready")
            print_status()
            list_models(defaults["port"])
            return 0
        if not process_alive(process.pid):
            print("server exited during startup, see logs:")
            tail(20)
            return 1
        time.sleep(2)
    print("server did not become healthy in 300 s, see logs:")
    tail(20)
    return 1


def list_models(port: int) -> None:
    """Prints the models the router can serve and their load state."""

    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/models", timeout=15) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception as error:
        print(f"could not list models: {error}")
        return
    for item in payload.get("data", []):
        status = (item.get("status") or {}).get("value", "?")
        print(f"  {item.get('id'):28} {status}")


def mark_stopped() -> None:
    """Clears the "started" mark so no client keeps reporting a dead server.

    The state file keeps the settings of the last run (context, KV type, mode),
    they are needed by `restart`, but the start time must disappear together
    with the process.
    """

    state = read_state()
    if not state:
        return
    state["started"] = None
    state["stopped"] = time.strftime("%Y-%m-%d %H:%M:%S")
    STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def stop(args: argparse.Namespace | None = None) -> int:
    pid = server_pid()
    stopped: list[int] = []
    if pid:
        kill_process_tree(pid)
        # The server reloads nothing on exit, but the pid file must not point
        # at a reused pid, so it is removed only after the process is gone.
        for _ in range(30):
            if not process_alive(pid):
                break
            time.sleep(0.5)
        stopped.append(pid)

    # The python wrapper is not enough: llama.cpp can leave an instance
    # running after the wrapper dies. Such an orphan keeps the port and the
    # VRAM, so it is killed by its own path.
    for stray_pid, _ in stray_servers():
        kill_process_tree(stray_pid)
        stopped.append(stray_pid)

    for _ in range(30):
        if not stray_servers():
            break
        time.sleep(0.5)

    PID_FILE.unlink(missing_ok=True)
    mark_stopped()
    if stopped:
        print(f"stopped (pid {', '.join(str(item) for item in stopped)})")
    else:
        print("not running")
    left = stray_servers()
    if left:
        print(f"WARNING: llama-server is still alive: {left}")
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
    if pid and not process_alive(pid):
        print("status: crashed (the pid file is stale, the server process is gone)")
        PID_FILE.unlink(missing_ok=True)
        mark_stopped()
        return
    if not pid:
        leftovers = stray_servers()
        if leftovers:
            print("status: stopped (but orphan llama-server processes are alive)")
            for leftover_pid, path in leftovers:
                print(f"  pid {leftover_pid}: {path}")
            print("  run 'llmctl stop' to kill them")
        else:
            print("status: stopped")
        used = vram_mb()
        if used is not None:
            print(f"vram:   {used} MB (вся карта)")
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
        print(f"vram:   {used} MB (вся карта)")
    server = vram_report.server_usage()
    if server.get("total"):
        print(
            f"vram server: {server['total']} MB "
            f"(веса {server['weights']}, KV {server['kv']}, compute {server['compute']})"
        )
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
    # The router serves every model from models/ and loads the one the client
    # asks for, so the service survives a model change without a restart.
    script = (
        f'@echo off\r\n"{python_exe()}" "{Path(__file__).resolve()}" start --router\r\n'
    )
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
    start_parser.add_argument(
        "--ctx-override",
        type=int,
        help="router: use this context for every model instead of the per-model value",
    )
    start_parser.add_argument("--ngl", type=int)
    start_parser.add_argument("--port", type=int)
    start_parser.add_argument("--sleep-idle", type=int, help="unload after N idle seconds (0 = never)")
    start_parser.add_argument(
        "--kv-type",
        help="KV cache type (f16, q8_0, ...); q8_0 halves the cache and buys twice the context",
    )
    start_parser.add_argument(
        "--router",
        action="store_true",
        default=True,
        help="router mode (default): serve every model from models/ and load the one the client asks for",
    )
    start_parser.add_argument(
        "--single-model",
        dest="router",
        action="store_false",
        help="serve one fixed model instead of the router",
    )
    start_parser.add_argument("--models-max", type=int, default=1, help="router: models kept in VRAM at once")
    start_parser.add_argument(
        "--parallel",
        type=int,
        default=1,
        help="router: parallel slots (default 1, enough for one chat); every extra slot costs VRAM",
    )
    start_parser.add_argument(
        "--models-memory-margin",
        type=int,
        default=512,
        help="router: MiB of VRAM kept free, older models are unloaded to make room",
    )

    sub.add_parser("stop", help="stop the server")
    restart_parser = sub.add_parser("restart", help="stop then start with the previous settings")
    restart_parser.add_argument("--ctx", type=int, help="override the context of the restarted server")
    restart_parser.add_argument(
        "--ctx-override",
        type=int,
        help="router: use this context for every model instead of the per-model value",
    )
    restart_parser.add_argument("--kv-type", help="override the KV cache type (f16, q8_0, q4_0, ...)")
    restart_parser.add_argument(
        "--parallel",
        type=int,
        help="router: override the number of parallel slots",
    )
    restart_parser.add_argument(
        "--models-memory-margin",
        type=int,
        help="router: MiB of VRAM kept free",
    )
    sub.add_parser("status", help="show model, port, context and VRAM")
    models_parser = sub.add_parser("models", help="list the models the server can serve")
    models_parser.add_argument("--port", type=int, default=DEFAULT_PROFILE["port"])
    logs_parser = sub.add_parser("logs", help="print the tail of the server log")
    logs_parser.add_argument("--lines", type=int, default=40)
    autostart_parser = sub.add_parser("autostart", help="run the server at logon")
    autostart_parser.add_argument("action", choices=["on", "off", "status"])
    st_parser = sub.add_parser("st", help="manage the bundled SillyTavern instance")
    st_parser.add_argument("action", choices=["start", "stop", "restart", "status", "logs"])
    st_parser.add_argument("--lines", type=int, default=40)

    args = parser.parse_args()

    if args.command == "start":
        return start(args)
    if args.command == "stop":
        return stop()
    if args.command == "restart":
        previous = read_state()
        stop()
        # An explicit context or KV type wins over the remembered settings.
        ctx = getattr(args, "ctx", None) or previous.get("ctx")
        kv_type = getattr(args, "kv_type", None) or previous.get("kv_type")
        ctx_override = getattr(args, "ctx_override", None)
        parallel = getattr(args, "parallel", None) or previous.get("parallel") or 1
        if previous.get("mode") == "router":
            restart_args = argparse.Namespace(
                model=previous.get("model") or DEFAULT_PROFILE["model"],
                mmproj=None,
                no_mmproj=False,
                ctx=ctx,
                ctx_override=ctx_override,
                ngl=previous.get("ngl"),
                port=previous.get("port"),
                sleep_idle=previous.get("sleep_idle"),
                kv_type=kv_type,
                router=True,
                models_max=1,
                models_memory_margin=getattr(args, "models_memory_margin", None) or 512,
                parallel=parallel,
            )
            return start(restart_args)
        if not previous.get("model"):
            previous = dict(DEFAULT_PROFILE)
            previous.setdefault("mmproj", DEFAULT_PROFILE["mmproj"])
        restart_args = argparse.Namespace(
            model=previous["model"],
            mmproj=previous.get("mmproj") or None,
            no_mmproj=not previous.get("mmproj"),
            ctx=ctx,
            ctx_override=None,
            ngl=previous.get("ngl"),
            port=previous.get("port"),
            sleep_idle=previous.get("sleep_idle"),
            kv_type=kv_type,
            parallel=parallel,
        )
        return start(restart_args)
    if args.command == "status":
        print_status()
        return 0
    if args.command == "models":
        list_models(args.port)
        return 0
    if args.command == "logs":
        tail(args.lines)
        return 0
    if args.command == "autostart":
        return autostart(args.action)
    if args.command == "st":
        if args.action == "start":
            print(st_control.start())
        elif args.action == "stop":
            print(st_control.stop())
        elif args.action == "restart":
            print(st_control.restart())
        elif args.action == "status":
            state = st_control.status()
            print("status: " + ("running" if state["running"] else "stopped"))
            print(f"url:    {state['url']}")
            print(f"profile: {state['profile'] or '—'}")
        elif args.action == "logs":
            print(st_control.logs(args.lines))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
