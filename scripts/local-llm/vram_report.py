"""Reports how much VRAM is used by the GPU and by the llama.cpp server itself.

The card-wide number from `nvidia-smi` includes every other application
(browser, games, editors), so it cannot be used to judge how much room the
model has. llama.cpp prints its own memory breakdown into the log, and those
numbers belong to the server alone:

    | - CUDA0 (RTX 4060) | 8187 = 7107 + ( 123 = 0 + 0 + 123) + 956 |

which reads as: total = free + (self + model + context + compute) + unaccounted.

Usage:
    python vram_report.py            # human readable summary
    python vram_report.py --json     # machine readable summary
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE = Path(os.environ.get("LOCAL_LLM_DIR", Path.home() / "AppData" / "Local" / "Temp" / "opencode" / "local-llm"))
LLAMA_LOG = BASE / "run" / "llama.log"

MIB_PER_UNIT = {
    "b": 1 / (1024 * 1024),
    "kib": 1 / 1024,
    "mib": 1.0,
    "gib": 1024.0,
    "kb": 1 / (1024 * 1024),
    "mb": 1 / 1024,
    "gb": 1 / 1024,
}

SIZE_RE = re.compile(r"(?P<value>\d+(?:[.,]\d+)?)\s*(?P<unit>[KMG]i?B)", re.IGNORECASE)

# | - CUDA0 (RTX 4060) |  8187 = 7107 + (  123 =     0 +       0 +     123) +         956 |
# The "unaccounted" part is negative when the model does not fit into VRAM.
BREAKDOWN_RE = re.compile(
    r"-\s*(?P<device>CUDA\d+)\s*\([^)]*\)\s*\|\s*"
    r"(?P<total>\d+)\s*=\s*(?P<free>\d+)\s*\+\s*\(\s*(?P<self>\d+)\s*=\s*"
    r"(?P<model>\d+)\s*\+\s*(?P<context>\d+)\s*\+\s*(?P<compute>\d+)\s*\)\s*\+\s*(?P<unaccounted>-?\d+)"
)


def _to_mib(value: str, unit: str) -> float:
    return float(value.replace(",", ".")) * MIB_PER_UNIT[unit.lower()]


def gpu_usage() -> dict:
    """Returns the card-wide VRAM usage in MiB."""

    query = "memory.used,memory.total,memory.free"
    try:
        result = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
        )
        used, total, free = (int(part) for part in result.stdout.strip().splitlines()[0].split(","))
    except Exception:
        return {"used": None, "total": None, "free": None}
    return {"used": used, "total": total, "free": free}


def _last_load_chunk(lines: list[str]) -> list[str]:
    """Only the last model load matters: the router swaps models between requests."""

    markers = [index for index, line in enumerate(lines) if "loading model" in line.lower()]
    return lines[markers[-1] :] if markers else lines


def _breakdown(lines: list[str]) -> dict:
    """Reads the memory breakdown table of the last fit.

    The table is printed while llama.cpp fits the parameters, that is before
    the weights are read, so it is looked up in the whole log and the last
    occurrence wins.
    """

    result: dict = {}
    for line in lines:
        match = BREAKDOWN_RE.search(line)
        if not match:
            continue
        result = {
            "device": match.group("device"),
            "card_total": int(match.group("total")),
            "card_free_at_load": int(match.group("free")),
            "self": int(match.group("self")),
            "model": int(match.group("model")),
            "context": int(match.group("context")),
            "compute": int(match.group("compute")),
            "unaccounted": int(match.group("unaccounted")),
        }
    return result


def _buffers(lines: list[str]) -> dict:
    """Reads the sizes of the buffers llama.cpp allocated on the GPU."""

    result: dict = {"weights": None, "kv": None, "compute": None, "weights_cpu": None, "kv_parts": []}
    kv_total = 0.0
    for line in lines:
        lowered = line.lower()
        match = SIZE_RE.search(line)
        if not match:
            continue
        value = _to_mib(match.group("value"), match.group("unit"))
        # "CUDA_Host" is a pinned host buffer, not the graphics card.
        on_gpu = re.search(r"\bcuda\d+\b", lowered) is not None
        if "model buffer size" in lowered:
            if on_gpu:
                result["weights"] = value
            elif "cpu_mapped" in lowered or "cpu buffer" in lowered:
                result["weights_cpu"] = value
        elif "kv buffer size" in lowered and on_gpu:
            kv_total += value
            result["kv_parts"].append(value)
        elif "compute buffer size" in lowered and on_gpu:
            result["compute"] = value
    if result["kv_parts"]:
        result["kv"] = kv_total
    return result


def _context(lines: list[str]) -> dict:
    context: dict = {}
    for line in lines:
        lowered = line.lower()
        match = re.search(r"n_ctx\s*=\s*(\d+)", line)
        if match and "n_ctx" not in context:
            context["n_ctx"] = int(match.group(1))
        match = re.search(r"n_ctx_slot\s*=\s*(\d+)", lowered)
        if match:
            context["n_ctx_slot"] = int(match.group(1))
        match = re.search(r"n_slots\s*=\s*(\d+)", lowered)
        if match:
            context["n_slots"] = int(match.group(1))
        if "creating non-swa kv cache" in lowered:
            match = re.search(r"size\s*=\s*(\d+)\s*cells", lowered)
            if match:
                context["kv_cells_non_swa"] = int(match.group(1))
        if "creating     swa kv cache" in lowered:
            match = re.search(r"size\s*=\s*(\d+)\s*cells", lowered)
            if match:
                context["kv_cells_swa"] = int(match.group(1))
    return context


def server_usage() -> dict:
    """Returns the VRAM the llama.cpp server itself reported, in MiB."""

    result = {
        "weights": None,
        "kv": None,
        "compute": None,
        "total": None,
        "model": None,
        "context": None,
    }
    if not LLAMA_LOG.exists():
        return result
    try:
        lines = LLAMA_LOG.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return result

    chunk = _last_load_chunk(lines)
    breakdown = _breakdown(lines)
    buffers = _buffers(chunk)

    for key in ("weights", "kv", "compute"):
        value = buffers.get(key)
        result[key] = round(value, 1) if value is not None else None
    # The same numbers under the names of the breakdown table, so both the
    # panel and the report can use either spelling.
    result["model"] = result["weights"]
    result["context"] = result["kv"]
    if breakdown:
        result["device"] = breakdown.get("device")
        result["card_total"] = breakdown.get("card_total")
        result["card_free_at_load"] = breakdown.get("card_free_at_load")
        result["self"] = breakdown.get("self")
        result["unaccounted"] = breakdown.get("unaccounted")
    # The total is summed from the buffers of the last load: the breakdown
    # belongs to the instance that was fitted last, and the router fits a
    # different model for every request.
    components = [value for value in (buffers.get("weights"), buffers.get("kv"), buffers.get("compute")) if value]
    if components:
        result["total"] = round(sum(components), 1)
    elif breakdown:
        result["total"] = breakdown.get("self")
    result.update(_context(chunk))
    return result


def summary() -> dict:
    return {"gpu": gpu_usage(), "llama": server_usage()}


def format_summary(data: dict) -> str:
    gpu = data["gpu"]
    llama = data["llama"]
    lines = []
    if gpu["total"]:
        lines.append(f"VRAM карты: {gpu['used']} / {gpu['total']} МБ (свободно {gpu['free']} МБ)")
    else:
        lines.append("VRAM карты: неизвестно")
    if llama.get("total"):
        lines.append(
            "llama.cpp: "
            f"веса {llama.get('model') or llama.get('weights')} МБ, "
            f"KV {llama.get('context') or llama.get('kv')} МБ, "
            f"compute {llama.get('compute')} МБ → всего {llama['total']} МБ"
        )
        if llama.get("n_ctx"):
            slot = llama.get("n_ctx_slot")
            suffix = f", слот {slot}" if slot else ""
            lines.append(f"контекст: {llama['n_ctx']} токенов{suffix}")
    else:
        lines.append("llama.cpp: буферы ещё не отчитались (модель не загружена или старый лог)")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="print raw JSON")
    args = parser.parse_args()
    data = summary()
    if args.json:
        print(json.dumps(data, ensure_ascii=False))
    else:
        print(format_summary(data))


if __name__ == "__main__":
    main()
