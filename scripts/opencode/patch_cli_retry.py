"""Length-preserving patch of the OpenCode CLI retry schedule.

The built-in policy allows 10 retries per model call (~84s total). The needle below is the
minified `Schedule.max([Schedule.min([exponential, spaced]), Schedule.recurs(10)])` expression
from packages/core/src/model-retry.ts. Replacing `jg(10)` with `jg(99)` keeps the byte length
identical, so the patched binary stays a valid executable with the same layout.

The staged copy under the OpenCode Desktop user data directory is locked while the Desktop runs,
so patch it after closing the Desktop.

Usage:
    python patch_cli_retry.py            # dry-run, prints what would change
    python patch_cli_retry.py --apply    # patch both copies (backup kept next to the file)
    python patch_cli_retry.py --restore  # restore from the backup
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

NEEDLE = b'BP([mf([Ja("2 seconds"),yt("10 seconds")]),jg(10)])'
PATCHED = b'BP([mf([Ja("2 seconds"),yt("10 seconds")]),jg(99)])'

TARGETS = [
    Path(r"C:\Users\zer0puck\AppData\Roaming\ai.opencode.desktop\cli\2.4.3-x64\opencode-cli.exe"),
    Path(r"C:\Users\zer0puck\AppData\Local\Programs\@opencode-aidesktop\resources\opencode-cli.exe"),
]

BACKUP_SUFFIX = ".bak-retry"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def describe(path: Path) -> str:
    data = path.read_bytes()
    needle = data.count(NEEDLE)
    patched = data.count(PATCHED)
    return f"{path}\n    size={len(data)} sha256={sha256(path)[:16]} needle={needle} patched={patched}"


def apply(path: Path) -> int:
    data = path.read_bytes()
    if data.count(PATCHED) == 1 and data.count(NEEDLE) == 0:
        print(f"[skip] already patched: {path}")
        return 0
    count = data.count(NEEDLE)
    if count != 1:
        print(f"[fail] expected exactly one needle in {path}, found {count}")
        return 1
    backup = path.with_name(path.name + BACKUP_SUFFIX)
    if not backup.exists():
        shutil.copy2(path, backup)
        print(f"[backup] {backup}")
    # Write to a temporary file and swap it in, so a half-written executable is never staged.
    temp = path.with_name(path.name + ".retry-new")
    temp.write_bytes(data.replace(NEEDLE, PATCHED))
    try:
        os.replace(temp, path)
    except PermissionError:
        temp.unlink(missing_ok=True)
        raise
    print(f"[patched] {path}")
    return 0


def restore(path: Path) -> int:
    backup = path.with_name(path.name + BACKUP_SUFFIX)
    if not backup.exists():
        print(f"[fail] no backup for {path}")
        return 1
    shutil.copy2(backup, path)
    print(f"[restored] {path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--apply", action="store_true")
    group.add_argument("--restore", action="store_true")
    args = parser.parse_args()

    failures = 0
    for path in TARGETS:
        if not path.exists():
            print(f"[miss] {path}")
            failures += 1
            continue
        if args.apply:
            try:
                failures += apply(path)
            except PermissionError:
                print(f"[locked] {path}\n    close OpenCode Desktop (the CLI runs from this file) and retry")
                failures += 1
        elif args.restore:
            failures += restore(path)
        else:
            print(describe(path))
    return 1 if failures else 0


def wait_and_apply(seconds: int, interval: float = 1.0) -> int:
    """Patch every target as soon as the file is unlocked (the CLI only holds it while running)."""
    deadline = time.monotonic() + seconds
    pending = list(TARGETS)
    while pending and time.monotonic() < deadline:
        for path in list(pending):
            try:
                apply(path)
                pending.remove(path)
            except PermissionError:
                print(f"[waiting] {path.name} is locked by the running CLI", flush=True)
            except OSError as cause:
                print(f"[fail] {path.name}: {cause}", flush=True)
                pending.remove(path)
        if pending:
            time.sleep(interval)
    for path in pending:
        print(f"[timeout] {path.name} stayed locked for {seconds}s")
    return 1 if pending else 0


def wait_and_restore(seconds: int, interval: float = 1.0) -> int:
    """Restore every target from its backup as soon as the file is unlocked."""
    deadline = time.monotonic() + seconds
    pending = list(TARGETS)
    while pending and time.monotonic() < deadline:
        for path in list(pending):
            try:
                restore(path)
                pending.remove(path)
            except PermissionError:
                print(f"[waiting] {path.name} is locked by the running CLI", flush=True)
            except OSError as cause:
                print(f"[fail] {path.name}: {cause}", flush=True)
                pending.remove(path)
        if pending:
            time.sleep(interval)
    for path in pending:
        print(f"[timeout] {path.name} stayed locked for {seconds}s")
    return 1 if pending else 0


if __name__ == "__main__":
    if "--wait" in sys.argv:
        index = sys.argv.index("--wait")
        budget = int(sys.argv[index + 1]) if len(sys.argv) > index + 1 else 300
        raise SystemExit(wait_and_apply(budget))
    if "--wait-restore" in sys.argv:
        index = sys.argv.index("--wait-restore")
        budget = int(sys.argv[index + 1]) if len(sys.argv) > index + 1 else 300
        raise SystemExit(wait_and_restore(budget))
    raise SystemExit(main())
