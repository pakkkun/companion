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
import shutil
import sys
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
    path.write_bytes(data.replace(NEEDLE, PATCHED))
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


if __name__ == "__main__":
    raise SystemExit(main())
