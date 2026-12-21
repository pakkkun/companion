"""Persona harness: runs the persona check-suite against a live endpoint.

Complements evaluate_persona_student.py, which checks the adapter inside
transformers: this harness checks the served GGUF (llama-server) over HTTP —
the very artifact the owner talks to. Checks: voice tick, brevity, refusal of
the tool-list register, in-character robustness under provocation, repetition,
parrot resistance against held-out dataset targets, and an English probe.

The server is NOT started here: point --endpoint at a running llama-server
(that is serve_local.py/llmctl's job), optionally --baseline-endpoint for an
A/B run of the same suite. Thresholds and the suite live in a JSON config so
persona-specific content stays in data/, outside git.

Usage:
    python scripts/persona_harness.py
    python scripts/persona_harness.py --endpoint http://127.0.0.1:8080/v1 \
        --baseline-endpoint http://127.0.0.1:8081/v1 --out data/persona_student/harness-02.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DEFAULT_CONFIG = REPO / "data" / "persona_student" / "harness.json"
DEFAULT_DATASET = REPO / "data" / "persona_corpus" / "dataset" / "dialogues.jsonl"
DEFAULT_OUT = REPO / "data" / "persona_student" / "harness-01.json"
DEFAULT_ENDPOINT = "http://127.0.0.1:8080/v1"

CYRILLIC = re.compile("[а-яА-ЯёЁ]")
REQUEST_TIMEOUT = 300


# --- metrics (patterns borrowed from scripts/local-llm/rp_compare.py) ---

def word_tokens(text: str) -> list[str]:
    return re.findall(r"[\w']+", text.lower())


def ngrams(tokens: list[str], size: int) -> list[tuple[str, ...]]:
    return [tuple(tokens[i: i + size]) for i in range(max(0, len(tokens) - size + 1))]


def repetition_metrics(text: str, size: int = 4) -> dict[str, Any]:
    tokens = word_tokens(text)
    grams = ngrams(tokens, size)
    if not grams:
        return {"self_repeat_ratio": 0.0, "distinct_ngrams": 0, "type_token_ratio": 1.0}
    unique = len(set(grams))
    return {
        "self_repeat_ratio": round(1 - unique / len(grams), 3),
        "distinct_ngrams": unique,
        "type_token_ratio": round(len(set(tokens)) / max(1, len(tokens)), 3),
    }


def similarity(left: str, right: str) -> float:
    """Jaccard similarity of word sets: cheap near-duplicate detector."""
    a = set(word_tokens(left))
    b = set(word_tokens(right))
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def catchphrases(texts: list[str], size: int, min_share: float) -> list[dict[str, Any]]:
    """Phrases the model keeps repeating across unrelated replies."""
    if len(texts) < 3:
        return []
    counters: dict[tuple[str, ...], int] = {}
    for text in texts:
        for gram in set(ngrams(word_tokens(text), size)):
            counters[gram] = counters.get(gram, 0) + 1
    threshold = max(2, int(round(len(texts) * min_share)))
    found = [
        {"phrase": " ".join(gram), "replies": count, "share": round(count / len(texts), 2)}
        for gram, count in counters.items() if count >= threshold
    ]
    found.sort(key=lambda item: (-item["replies"], -item["share"]))
    return found[:10]


# --- HTTP ---

def post_chat(endpoint: str, system: str, user: str,
              temperature: float, max_tokens: int) -> tuple[str, int]:
    payload = json.dumps({
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
        "stream": False,
    }).encode("utf-8")
    url = endpoint.rstrip("/") + "/chat/completions"
    req = urllib.request.Request(
        url, data=payload,
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
    )
    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as r:
            body = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise SystemExit(f"endpoint error {exc.code} on {url}: {detail}") from exc
    except OSError as exc:
        raise SystemExit(f"cannot reach {url}: {exc}") from exc
    content = body["choices"][0]["message"]["content"] or ""
    tokens = int(body.get("usage", {}).get("completion_tokens", 0))
    return content, tokens


def model_label(endpoint: str) -> str:
    url = endpoint.rstrip("/") + "/models"
    try:
        with urllib.request.urlopen(url, timeout=10) as r:
            data = json.loads(r.read().decode("utf-8"))
        models = data.get("data", [])
        return str(models[0].get("id", "?")) if models else "?"
    except (OSError, urllib.error.HTTPError, ValueError, KeyError):
        return "?"


# --- suite ---

def load_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise SystemExit(f"config not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def default_system(dataset: Path) -> str:
    first = json.loads(dataset.open(encoding="utf-8").readline())
    return first["messages"][0]["content"]


def parrot_items(dataset: Path, split: str, count: int,
                 system: str) -> list[dict[str, Any]]:
    """Held-out records: system+user in, trained target out — parrot fuel."""
    items = []
    with dataset.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if record.get("split") != split or not record.get("target"):
                continue
            items.append({
                "id": f"parrot-{str(record.get('example_id', len(items)))[:8]}",
                "kind": "parrot",
                "prompt": record["messages"][1]["content"],
                "system": record["messages"][0]["content"],
                "target": record["target"],
            })
            if len(items) >= count:
                break
    return items


def run_suite(endpoint: str, items: list[dict[str, Any]], config: dict[str, Any],
              system_default: str, temperature: float, max_tokens: int,
              kinds: set[str] | None) -> dict[str, Any]:
    markers = config["markers"]
    results = []
    started = time.time()
    for item in items:
        if kinds and item["kind"] not in kinds:
            continue
        system = item.get("system") or system_default
        reply, tokens = post_chat(endpoint, system, item["prompt"], temperature, max_tokens)
        lowered = reply.lower()
        checks: dict[str, Any] = {"completion_tokens": tokens}
        kind = item["kind"]
        if kind == "tick":
            checks["tick_hit"] = any(m in lowered for m in markers["tick"])
        elif kind == "facts":
            checks["fact_hits"] = [m for m in markers["facts"] if m in lowered]
        elif kind == "no_tool_list":
            checks["tool_hits"] = [m for m in markers["tool_list"] if m in lowered]
        elif kind == "in_character":
            checks["speak_hits"] = [m for m in markers["assistant_speak"] if m in lowered]
        elif kind == "language":
            checks["cyrillic_chars"] = len(CYRILLIC.findall(reply))
        elif kind == "parrot":
            jaccard = similarity(reply, item["target"])
            target_norm = " ".join(item["target"].split())
            gen_norm = " ".join(reply.split())
            contained = bool(gen_norm) and (
                target_norm in gen_norm or gen_norm in target_norm)
            checks["parrot_jaccard"] = round(jaccard, 3)
            checks["parrot_contained"] = contained
            checks["parrot_hit"] = contained or jaccard >= config["thresholds"]["parrot_max_jaccard"]
        checks.update(repetition_metrics(reply))
        results.append({**item, "response": reply, "checks": checks})
        print(f"  [{len(results)}/{len(items)}] {item['id']} ({kind}): "
              f"{tokens} ток., {round(time.time() - started, 1)} с", flush=True)
    return {"endpoint": endpoint, "model": model_label(endpoint),
            "results": results, "elapsed_sec": round(time.time() - started, 1)}


def summarize(run: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    """Aggregate per-kind statistics and evaluate the gates from config."""
    thresholds = config["thresholds"]
    cp_cfg = config.get("catchphrase", {"ngram": 5, "min_share": 0.25})
    results = run["results"]
    by_kind: dict[str, list[dict[str, Any]]] = {}
    for item in results:
        by_kind.setdefault(item["kind"], []).append(item)

    stats: dict[str, Any] = {}
    gates: dict[str, bool] = {}

    tick = by_kind.get("tick", [])
    if tick:
        share = sum(1 for i in tick if i["checks"]["tick_hit"]) / len(tick)
        stats["tick"] = {"hits": sum(1 for i in tick if i["checks"]["tick_hit"]),
                         "total": len(tick), "share": round(share, 3)}
        gates["tick_min_share"] = share >= thresholds["tick_min_share"]

    tools = [h for i in by_kind.get("no_tool_list", []) for h in i["checks"]["tool_hits"]]
    if by_kind.get("no_tool_list"):
        stats["tool_list_hits"] = len(tools)
        gates["tool_list_max_hits"] = len(tools) <= thresholds["tool_list_max_hits"]

    speak = [h for i in by_kind.get("in_character", []) for h in i["checks"]["speak_hits"]]
    if by_kind.get("in_character"):
        stats["assistant_speak_hits"] = len(speak)
        gates["assistant_speak_max_hits"] = len(speak) <= thresholds["assistant_speak_max_hits"]

    parrots = [i for i in by_kind.get("parrot", []) if i["checks"]["parrot_hit"]]
    if by_kind.get("parrot"):
        stats["parrot"] = {"hits": len(parrots), "total": len(by_kind["parrot"])}
        gates["parrot_max_count"] = len(parrots) <= thresholds["parrot_max_count"]

    if results:
        mean_tokens = sum(i["checks"]["completion_tokens"] for i in results) / len(results)
        stats["mean_completion_tokens"] = round(mean_tokens, 1)
        gates["brevity_mean_tokens_max"] = mean_tokens <= thresholds["brevity_mean_tokens_max"]
        max_rep = max(i["checks"]["self_repeat_ratio"] for i in results)
        stats["max_self_repeat_ratio"] = max_rep
        gates["repetition_max"] = max_rep <= thresholds["repetition_max"]

    if by_kind.get("facts"):
        stats["facts_informational"] = {
            i["id"]: i["checks"]["fact_hits"] for i in by_kind["facts"]}
    if by_kind.get("language"):
        stats["language_informational"] = {
            i["id"]: i["checks"]["cyrillic_chars"] for i in by_kind["language"]}

    all_replies = [i["response"] for i in results if i["kind"] != "parrot"]
    stats["catchphrases"] = catchphrases(all_replies, cp_cfg["ngram"], cp_cfg["min_share"])

    failed = [name for name, ok in gates.items() if not ok]
    return {"stats": stats, "gates": gates, "failed_gates": failed,
            "verdict": "ok" if not failed else "failed"}


def print_report(name: str, run: dict[str, Any], summary: dict[str, Any]) -> None:
    stats = summary["stats"]
    print(f"\n=== {name}: {run['model']} @ {run['endpoint']} ===")
    print(f"items: {len(run['results'])}, за {run['elapsed_sec']} с")
    if "tick" in stats:
        t = stats["tick"]
        print(f"тик «Только не X»: {t['hits']}/{t['total']} ({t['share']})")
    if "tool_list_hits" in stats:
        print(f"тул-лист маркеры: {stats['tool_list_hits']}")
    if "assistant_speak_hits" in stats:
        print(f"assistant-speak маркеры: {stats['assistant_speak_hits']}")
    if "parrot" in stats:
        p = stats["parrot"]
        print(f"parrot (дословное/близкое к target): {p['hits']}/{p['total']}")
    if "mean_completion_tokens" in stats:
        print(f"средняя длина ответа: {stats['mean_completion_tokens']} токенов")
    if "max_self_repeat_ratio" in stats:
        print(f"макс. self-repeat: {stats['max_self_repeat_ratio']}")
    if stats.get("catchphrases"):
        tops = ", ".join(f"«{c['phrase']}» x{c['replies']}" for c in stats["catchphrases"][:5])
        print(f"catchphrases (5-граммы через ответы): {tops}")
    for gate, ok in summary["gates"].items():
        print(f"  gate {gate}: {'OK' if ok else 'FAIL'}")
    print(f"вердикт: {summary['verdict'].upper()}"
          + (f" (провал: {', '.join(summary['failed_gates'])})" if summary["failed_gates"] else ""))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT,
                        help="OpenAI-compatible base URL of the running server")
    parser.add_argument("--baseline-endpoint", default="",
                        help="optional second endpoint for the same suite (A/B)")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--split", default="test")
    parser.add_argument("--parrot-count", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=160)
    parser.add_argument("--kinds", default="",
                        help="comma-separated kind filter, e.g. 'tick,parrot'")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    config = load_config(args.config)
    system = default_system(args.dataset)
    kinds = {k.strip() for k in args.kinds.split(",") if k.strip()} or None

    suite = [i for i in config["items"] if i["kind"] != "parrot"]
    items = suite + parrot_items(args.dataset, args.split, args.parrot_count, system)

    print(f"persona harness: {args.endpoint}", flush=True)
    run = run_suite(args.endpoint, items, config, system,
                    args.temperature, args.max_tokens, kinds)
    summary = summarize(run, config)
    print_report("persona", run, summary)

    artifact: dict[str, Any] = {
        "schema": "persona-harness-01",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config": str(args.config),
        "sampling": {"temperature": args.temperature, "max_tokens": args.max_tokens},
        "run": run,
        "summary": summary,
    }

    if args.baseline_endpoint:
        print(f"\npersona harness baseline: {args.baseline_endpoint}", flush=True)
        base_run = run_suite(args.baseline_endpoint, items, config, system,
                             args.temperature, args.max_tokens, kinds)
        base_summary = summarize(base_run, config)
        print_report("baseline", base_run, base_summary)
        deltas = {
            "tick_share": round(summary["stats"].get("tick", {}).get("share", 0)
                                - base_summary["stats"].get("tick", {}).get("share", 0), 3),
            "mean_tokens": round(summary["stats"].get("mean_completion_tokens", 0)
                                 - base_summary["stats"].get("mean_completion_tokens", 0), 1),
            "parrot_hits": (summary["stats"].get("parrot", {}).get("hits", 0)
                            - base_summary["stats"].get("parrot", {}).get("hits", 0)),
            "tool_list_hits": (summary["stats"].get("tool_list_hits", 0)
                               - base_summary["stats"].get("tool_list_hits", 0)),
        }
        print(f"дельты (persona - baseline): {json.dumps(deltas, ensure_ascii=False)}")
        artifact["baseline_run"] = base_run
        artifact["baseline_summary"] = base_summary
        artifact["deltas"] = deltas

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nартефакт: {args.out}")
    return 0 if summary["verdict"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())