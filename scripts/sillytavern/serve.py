"""Starts the bundled SillyTavern instance headless on the OpenAI-compatible endpoints.

The checkout lives in ``data/sillytavern`` (gitignored): it is a runtime, not part
of the repository. Node has to be installed; dependencies are already installed by
``npm install`` inside that directory.

Usage:
    python serve.py            # http://127.0.0.1:8000
    python serve.py --port 8001
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[2]
APP_DIR = REPO_ROOT / "data" / "sillytavern"
ENTRY_POINT = APP_DIR / "server.js"
DEFAULT_PORT = 8000


def find_node() -> str:
    node = shutil.which("node")
    if node:
        return node
    fallback = Path(r"C:\Program Files\nodejs\node.exe")
    if fallback.exists():
        return str(fallback)
    raise SystemExit("node.exe not found: install Node.js 20+ first")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="HTTP port")
    parser.add_argument("--host", default="127.0.0.1", help="whitelisted address")
    args = parser.parse_args()

    if not ENTRY_POINT.exists():
        raise SystemExit(
            f"{ENTRY_POINT} not found: clone SillyTavern into data/sillytavern first"
        )
    if not (APP_DIR / "node_modules").exists():
        raise SystemExit("node_modules missing: run `npm install` in data/sillytavern")

    command = [find_node(), "server.js", "--port", str(args.port)]
    # The whitelist is what keeps the server local; keep it in sync with --host.
    if args.host != "127.0.0.1":
        command += ["--listen", "--listenAddress", args.host]

    environment = dict(os.environ)
    environment["NODE_ENV"] = "production"
    # A console window would flash on start because node is a console program.
    creation_flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0

    print(f"[serve] {' '.join(command)}", flush=True)
    print(f"[serve] SillyTavern: http://{args.host}:{args.port}", flush=True)
    try:
        raise SystemExit(
            subprocess.call(
                command,
                cwd=str(APP_DIR),
                env=environment,
                creationflags=creation_flags,
            )
        )
    except KeyboardInterrupt:
        print("[serve] stopped", flush=True)


if __name__ == "__main__":
    main()
