"""Builds evaluation corpora for perplexity measurement from repository material."""

from __future__ import annotations

import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO = Path.home() / "Documents" / "companion"
OUT = Path.home() / "AppData" / "Local" / "Temp" / "opencode" / "local-llm" / "corpus"
OUT.mkdir(parents=True, exist_ok=True)

# Russian prose and technical documentation.
russian_parts: list[str] = []
for name in [
    "emotions-and-human-likeness.md",
    "model-routing.md",
    "free-providers.md",
    "opencode-long-retries.md",
    "companion-plan.md",
]:
    path = REPO / "docs" / name
    if path.exists():
        russian_parts.append(path.read_text(encoding="utf-8", errors="replace"))

russian = "\n\n".join(russian_parts)
(OUT / "corpus_ru.txt").write_text(russian, encoding="utf-8")
print(f"corpus_ru.txt: {len(russian) / 1024:.0f} KB")

# Python source code.
code_parts: list[str] = []
for path in sorted((REPO / "companion").rglob("*.py"))[:120]:
    code_parts.append(path.read_text(encoding="utf-8", errors="replace"))
code = "\n\n".join(code_parts)
(OUT / "corpus_code.txt").write_text(code, encoding="utf-8")
print(f"corpus_code.txt: {len(code) / 1024:.0f} KB")
