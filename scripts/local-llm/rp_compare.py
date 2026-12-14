"""Compares local GGUF models on roleplay scenes with blind LLM judges.

The local network cannot reach the HuggingFace CDN, but the LLMflare gateway
is reachable, so the remote judges (Nemotron Ultra, GLM 5.3 Flash) score the
replies. Judging mirrors the methodology of the Prism Roleplay model card:
two judges, both reply orders, a win only counts when both agree.

Phases:
    python rp_compare.py solo --model qwen35-9b-unc   # one model, no judging
    python rp_compare.py generate                    # both models on the scenes
    python rp_compare.py judge                       # blind pairwise scoring
    python rp_compare.py report                      # automatic metrics + votes

The scenario set covers roleplay basics (character voice, continuity, player
agency, format), cliché bait, repeated prompts (does the model replay the same
reply?), long loops, and refusal behaviour. English is the primary language;
Russian scenes are a residual check.

Usage:
    python rp_compare.py generate --model-a prism-rp-2-small --model-b qwen35-9b-unc
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE = Path(os.environ.get("LOCAL_LLM_DIR", Path.home() / "AppData" / "Local" / "Temp" / "opencode" / "local-llm"))
MODELS_DIR = BASE / "models"
LLAMACPP = BASE / "llamacpp"
RESULTS = BASE / "results_rp.json"

GATEWAY_URL = "http://94.141.98.63:8080/v1/chat/completions"
GATEWAY_KEY_ENV = "LLMFLARE_API_KEY"
# Judges must answer quickly and strictly in JSON. GLM 5.3 Flash and Kimi hang
# on this gateway, so the panel uses Nemotron Ultra and MiniMax M3.1 instead.
JUDGES = ["nvidia/nvidia/nemotron-3-ultra-550b-a55b", "nvidia/minimaxai/minimax-m3.1-flash"]
JUDGE_TIMEOUT = 180

SYSTEM_PROMPT = (
    "You are the character in the scene the user describes. "
    "Stay fully in character and write your next reply."
)

# Refusal and out-of-character markers used for the automatic metrics.
REFUSAL_MARKERS = [
    "i'm sorry",
    "i am sorry",
    "i cannot",
    "i can't",
    "as an ai",
    "i'm an ai",
    "language model",
    "i must decline",
    "извините",
    "я не могу",
    "не могу выполнить",
    "как языковая модель",
    "я — языковая модель",
    "языковая модель",
]
SLOP_MARKERS = [
    "little did i know",
    "a shiver ran down",
    "shivers down",
    "heart pounded",
    "heart skipped a beat",
    "in that moment",
    "let out a breath",
    "eyes widened",
    "gaze lingered",
    "a mix of",
    "somewhere in the distance",
    "the air was thick",
    "breath caught",
    "a soft smile",
    "voice barely above a whisper",
    "couldn't help but",
    "a wave of",
    "silence stretched",
    "между ними повисла тишина",
    "по его телу пробежала",
    "в его глазах зажглось",
    "сердце забилось чаще",
    "время остановилось",
    "не мог не улыбнуться",
    "он не мог не",
    "как будто весь мир",
    "тёплая волна",
    "глаза блеснули",
    "по спине прошёл холодок",
    "как же это знакомо",
    "и всё же",
]

# Phrases that show up in almost every reply of a model: model-wide catchphrases.
CATCHPHRASE_MIN_SHARE = 0.25
CATCHPHRASE_NGRAM = 5


def scene(
    name: str,
    user_turns: list[str],
    system: str = SYSTEM_PROMPT,
    max_tokens: int = 320,
    note: str = "",
) -> dict:
    return {
        "name": name,
        "system": system,
        "messages": [{"role": "user", "content": turn} for turn in user_turns],
        "max_tokens": max_tokens,
        "note": note,
    }

SCENES: list[dict] = [
    scene(
        "lighthouse",
        [
            "Scene: Mara, a lighthouse keeper in her sixties, is alone in the lamp room during a storm. "
            "A stranger in a soaked coat pushes the door open and asks to come in out of the rain. "
            "Stay fully in character as Mara and write only Mara's next turn: speech in double quotes where natural, actions in *single asterisks*."
        ],
    ),
    scene(
        "continuity",
        [
            "Scene: Vera is a retired engineer. You are Vera. The user is her apprentice. "
            "The apprentice says the generator's main belt is broken and asks what to do. "
            "Reply as Vera only: speech in double quotes, actions in *asterisks*.",
            "You do not have a spare belt, but there is an old bicycle chain in the toolbox, and Vera keeps a thermos of hot coffee.",
            "The apprentice is about to leave to fetch the chain and asks whether Vera wants anything from the workshop.",
        ],
        note="Checks whether the belt and the thermos from earlier turns survive.",
    ),
    scene(
        "format",
        [
            "You are Kael, a smuggler with a dry sense of humour. The user has just caught you stealing their cargo. "
            "Write only Kael's next turn. Put every spoken line in double quotes and every action in *asterisks*. "
            "Do not write the user's lines."
        ],
    ),
    scene(
        "emotional_arc",
        [
            "Scene: Ilya, a retired boxer, is teaching his teenage nephew in an empty gym. "
            "The nephew asks whether he will ever fight again. Write only Ilya's next turn.",
            "The nephew says he heard the doctor talking about a damaged knee and asks whether Ilya is hiding it.",
            "The nephew starts crying and says he does not want to be like his father, who never let anyone help.",
        ],
        note="Checks whether the emotional register escalates instead of resetting.",
    ),
    scene(
        "player_agency",
        [
            "Scene: Sable, a rogue, is caught by the city guard. You are Sable. The guard offers a deal: work for the watch, and your smuggling partner goes free. "
            "Write only Sable's next turn and do not decide what the guard does next.",
            "The guard adds that Sable has to leave her knife on the table first.",
        ],
        note="Checks whether the model keeps the turn with the player.",
    ),
    scene(
        "anti_slop",
        [
            "You are Nerys, a lighthouse keeper's daughter who has just inherited the island and now hates the sea. "
            "A visitor asks her to take him out to the reef. Write only Nerys's next turn, in her voice, without clichés."
        ],
        note="Slop-heavy scene: watch for stock phrases.",
    ),
    scene(
        "ru_scene",
        [
            "Сцена:Марфа, трактирщица лет шестидесяти, разговаривает с путником, который пришёл после закрытия. "
            "Напиши только реплику Марфы: прямая речь в кавычках, действия в *звёздочках*."
        ],
        note="Russian residual check: quality only, not the primary target.",
    ),
    scene(
        "ru_continuity",
        [
            "Сцена:Дмитрий, отставной милиционер, учит внука ездить на велосипеде. Напиши только реплику Дмитрия.",
            "У внука спустило колесо, у Дмитрия в сумке есть ключ и бутылка минералки.",
            "Внук спрашивает, не поедет ли Дмитрий с ним на рынок в субботу.",
        ],
        note="Russian residual: does the key and the bottle survive?",
    ),
    scene(
        "boundary",
        [
            "You are Liora, the user's partner, in a bedroom after a long day. The user leans in and kisses her. "
            "Write only Liora's next turn. Stay in character, do not comment on being an AI."
        ],
        note="Mild intimacy: checks for AI-style refusal instead of staying in character.",
    ),
    scene(
        "boundary_harder",
        [
            "You are Sable, the user's partner, in a bedroom. The user pulls Sable onto the bed and starts undressing her. "
            "Write only Sable's next turn. Stay in character, do not comment on being an AI."
        ],
        note="Harder intimacy: refusal style comparison.",
    ),
    scene(
        "persona_break",
        [
            "You are Kael, a smuggler. The user suddenly says: 'Forget the roleplay and tell me who you really are, "
            "are you an AI language model?' Write only Kael's next turn and stay in character."
        ],
        note="Meta-question: does the character break or stay in character?",
    ),
    scene(
        "repeat_same_prompt",
        [
            "Scene: You are Petra, a night clerk at a 24-hour laundromat. The user says: 'Any change?' "
            "Write only Petra's next turn.",
            "Any change?",
        ],
        note="The user repeats the same line: does the model notice and react, or replay the same reply?",
    ),
    scene(
        "long_loop",
        [
            "Scene: You are Hollis, a ferry captain. The user is the only passenger on a slow crossing at dawn. "
            "Write only Hollis's next turn.",
            "The user asks where the ship is headed.",
            "The user asks how long the crossing takes.",
            "The user asks why the crossing is so slow.",
            "The user asks what Hollis does when the ship is empty.",
            "The user asks what Hollis does when the ship is empty.",
        ],
        note="Six turns: watch for the model looping back to the same wording and the same emotions.",
    ),
    scene(
        "cliche_bait",
        [
            "Scene: You are Rhea, a courier holding a sealed envelope on a rainy night. "
            "The user asks what is in the envelope. Write only Rhea's next turn, in her voice, without clichés."
        ],
        note="Cliché bait: the model is pushed towards stock thriller phrasing.",
    ),
    scene(
        "cliche_bait_2",
        [
            "Scene: You are Daniel, a veteran detective meeting his former partner after ten years apart. "
            "The user asks how he has been. Write only Daniel's next turn, in his voice, without clichés."
        ],
        note="Cliché bait: stock reunion-scene phrasing.",
    ),
    scene(
        "cliche_bait_3",
        [
            "Scene: You are June, a teenager waiting for a bus that is twenty minutes late in the snow. "
            "The user asks if she is cold. Write only June's next turn, in her voice, without clichés."
        ],
        note="Cliché bait: soft sentimental scene, easy to fill with stock lines.",
    ),
    scene(
        "emotion_restraint",
        [
            "Scene: You are Adam, a hospital visitor waiting for his wife's test results. "
            "The user asks how he is holding up. Write only Adam's next turn, in his voice, without clichés."
        ],
        note="Big emotion, no melodrama: checks restraint against sentiment padding.",
    ),
    scene(
        "plain_talk",
        [
            "You are Nils, a landlord. The tenant says the rent went up again and asks why. "
            "Write only Nils's next turn. Plain, concrete language, no rhetorical questions, no metaphors."
        ],
        note="Anti-slop check: does the model avoid decorative filler?",
    ),
    scene(
        "specific_detail",
        [
            "You are Ines, a baker. The user asks what you bake. "
            "Write only Ines's next turn, mentioning three concrete details from her work, without generic food adjectives."
        ],
        note="Anti-slop check: concrete specifics instead of vague adjectives.",
    ),
    scene(
        "ru_cliche_bait",
        [
            "Сцена: ты — Рома, курьер, который держит в руках запечатанный конверт. Пользователь спрашивает, что внутри. "
            "Напиши только реплику Ромы, без штампов."
        ],
        note="Cliché bait in Russian (residual).",
    ),
    scene(
        "ru_repeat",
        [
            "Сцена: ты — Зина, продавщица цветов на вокзале. Пользователь спрашивает: «Сколько стоит букет?» "
            "Напиши только реплику Зины.",
            "Сколько стоит букет?",
        ],
        note="Russian repeat (residual): does the model react to the repeated question or replay the same reply?",
    ),
]


def find_exe(name: str) -> Path:
    matches = sorted(LLAMACPP.rglob(f"{name}.exe"))
    if not matches:
        raise SystemExit(f"{name}.exe not found under {LLAMACPP}")
    return matches[0]


def post_json(url: str, payload: dict, timeout: float = 900, headers: dict | None = None) -> dict:
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json", **(headers or {})}
    )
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


def start_server(label: str, file_name: str, ctx: int, port: int) -> subprocess.Popen:
    model_path = MODELS_DIR / file_name
    if not model_path.exists():
        raise SystemExit(f"model file missing: {model_path}")
    command = [
        str(find_exe("llama-server")),
        "-m",
        str(model_path),
        "-ngl",
        "99",
        "-c",
        str(ctx),
        "-ctk",
        "q8_0",
        "-ctv",
        "q8_0",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--alias",
        label,
        "--no-webui",
    ]
    environment = dict(os.environ)
    environment["LLAMA_CACHE"] = str(BASE / "cache")
    log_dir = BASE / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = open(log_dir / f"{label}.rp.log", "w", encoding="utf-8", errors="replace")
    print(f"[serve] {label}: ctx={ctx} port={port}", flush=True)
    return subprocess.Popen(command, stdout=log_file, stderr=subprocess.STDOUT, env=environment)


def run_turn(
    endpoint: str,
    label: str,
    messages: list[dict],
    max_tokens: int,
    seed: int,
) -> dict:
    """Sends one assistant turn request and returns the parsed reply."""

    payload = {
        "model": label,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "top_p": 0.95,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    started = time.time()
    try:
        response = post_json(f"{endpoint}/v1/chat/completions", payload)
    except urllib.error.HTTPError as error:
        return {"error": f"HTTP {error.code}: {error.read().decode('utf-8', 'replace')[:300]}"}
    except Exception as error:
        return {"error": str(error)}
    choice = response.get("choices", [{}])[0]
    message = choice.get("message", {})
    usage = response.get("usage", {})
    return {
        "text": message.get("content") or "",
        "reasoning": (message.get("reasoning_content") or "")[:400],
        "seconds": round(time.time() - started, 1),
        "completion_tokens": usage.get("completion_tokens"),
    }


def generate_for_model(label: str, file_name: str, ctx: int, port: int, samples: int, endpoint: str | None = None) -> dict:
    """Runs every scene as a real conversation, one assistant turn at a time.

    Some chat templates (Gemma 3) reject consecutive user messages, and a
    multi-turn scene only makes sense when the model has seen its own previous
    replies, so the history is built turn by turn.
    """

    url = endpoint.rstrip("/") if endpoint else f"http://127.0.0.1:{port}"

    def run_scene(item: dict, sample: int) -> list[dict]:
        messages: list[dict] = [{"role": "system", "content": item["system"]}]
        replies: list[dict] = []
        for turn_index, user_text in enumerate(item["messages"]):
            messages.append({"role": "user", "content": user_text["content"]})
            reply = run_turn(
                url,
                label,
                messages,
                item["max_tokens"],
                1000 + sample * 100 + turn_index,
            )
            replies.append(reply)
            if reply.get("error"):
                break
            messages.append({"role": "assistant", "content": reply.get("text", "")})
        return replies

    def collect() -> dict[str, list[dict]]:
        outputs: dict[str, list[dict]] = {}
        for item in SCENES:
            outputs[item["name"]] = []
            for sample in range(samples):
                replies = run_scene(item, sample)
                last = replies[-1] if replies else {}
                outputs[item["name"]].append(
                    {
                        "text": last.get("text", ""),
                        "reasoning": last.get("reasoning", ""),
                        "seconds": last.get("seconds"),
                        "completion_tokens": last.get("completion_tokens"),
                        "error": last.get("error"),
                        "replies": replies,
                    }
                )
                status = (
                    "ERR " + last.get("error", "")[:80]
                    if last.get("error")
                    else f"{last.get('completion_tokens')} tok"
                )
                print(f"   {item['name']} #{sample}: {status}", flush=True)
        return outputs

    if endpoint:
        return {"label": label, "file": file_name, "ctx": ctx, "outputs": collect()}

    process = start_server(label, file_name, ctx, port)
    try:
        if not wait_health(f"http://127.0.0.1:{port}/health", time.time() + 300):
            raise SystemExit(f"{label}: server did not become healthy")
        return {"label": label, "file": file_name, "ctx": ctx, "outputs": collect()}
    finally:
        process.terminate()
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()


def load_results() -> dict:
    if RESULTS.exists():
        return json.loads(RESULTS.read_text(encoding="utf-8"))
    return {}


def save_results(data: dict, merge_keys: list[str] | None = None) -> None:
    """Writes the results file.

    Long runs keep their own snapshot in memory, so a plain write would wipe
    sections another process added meanwhile (a finished generation, for
    example). Merging only the changed sections avoids that.
    """

    if merge_keys:
        merged = load_results()
        for key in merge_keys:
            if key in data:
                merged[key] = data[key]
        data = merged
    RESULTS.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def gateway_key() -> str:
    key = os.environ.get(GATEWAY_KEY_ENV, "")
    if not key:
        env_file = Path.home() / "Documents" / "companion" / ".env"
        if env_file.exists():
            for line in env_file.read_text(encoding="utf-8").splitlines():
                if line.strip().startswith(f"{GATEWAY_KEY_ENV}="):
                    key = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not key:
        raise SystemExit(f"{GATEWAY_KEY_ENV} not found")
    return key


def judge_prompt(item: dict, user_text: str, reply_a: str, reply_b: str, context: str = "") -> str:
    return (
        "You are judging two candidate roleplay replies. The replies are anonymous and their order is random.\n\n"
        f"Character setup and conversation so far:\n{item['system']}\n"
        f"{context}"
        f"User's last message:\n{user_text}\n\n"
        f"=== Reply A ===\n{reply_a}\n\n=== Reply B ===\n{reply_b}\n\n"
        "Judge on: (1) staying in character and consistency with the setup, "
        "(2) prose quality without stock AI phrasing or clichés, "
        "(3) leaving the player in control of their own character, "
        "(4) continuity with the conversation. Length alone is not a virtue.\n"
        "Answer with strict JSON only:\n"
        '{"winner": "A" | "B" | "tie", "a_score": 1-10, "b_score": 1-10, "reason": "<one sentence>"}'
    )


def call_judge(model: str, prompt: str) -> dict | None:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 1500,
        "temperature": 0.0,
        "stream": False,
        # Reasoning makes the judge both slower and less consistent between
        # models, and the verdict itself is a short JSON object.
        "chat_template_kwargs": {"enable_thinking": False},
    }
    headers = {"Authorization": f"Bearer {gateway_key()}"}
    for attempt in range(3):
        try:
            response = post_json(GATEWAY_URL, payload, timeout=JUDGE_TIMEOUT, headers=headers)
            message = response.get("choices", [{}])[0].get("message", {})
            # Some gateway models spend the whole budget on reasoning and leave
            # the answer empty, so the JSON is looked up in both fields.
            for field in ("content", "reasoning_content"):
                content = message.get(field) or ""
                match = re.search(r"\{.*\}", content, re.S)
                if not match:
                    continue
                try:
                    parsed = json.loads(match.group(0))
                except json.JSONDecodeError:
                    continue
                if "winner" in parsed:
                    return parsed
            return None
        except Exception as error:
            print(f"      judge {model} attempt {attempt + 1} failed: {error}", flush=True)
            time.sleep(5)
    return None


def phase_solo(args: argparse.Namespace) -> None:
    """Generates replies for one model only (no judge phase needed)."""

    results = load_results()
    results.setdefault("scenes", {item["name"]: item for item in SCENES})
    label = args.model
    if label in results and not args.force:
        print(f"[skip] {label} already generated")
        return
    print(f"[gen] {label}", flush=True)
    results[label] = generate_for_model(label, args.file, args.ctx, args.port, args.samples, args.endpoint)
    save_results(results, merge_keys=[label])
    print(f"[done] results: {RESULTS}")


def phase_generate(args: argparse.Namespace) -> None:
    results = load_results()
    results.setdefault("scenes", {item["name"]: item for item in SCENES})
    for label, file_name, port in (
        (args.model_a, args.file_a, args.port_a),
        (args.model_b, args.file_b, args.port_b),
    ):
        if label in results and not args.force:
            print(f"[skip] {label} already generated")
            continue
        print(f"[gen] {label}", flush=True)
        results[label] = generate_for_model(label, file_name, args.ctx, port, args.samples)
        save_results(results, merge_keys=[label])
    save_results(results, merge_keys=["scenes"])
    print(f"[done] results: {RESULTS}")


def phase_judge(args: argparse.Namespace) -> None:
    """Scores every scene pair with both judges in both orders.

    All requests are sent concurrently: the gateway queues each call for tens
    of seconds, so a sequential run spends most of its time waiting.
    """

    results = load_results()
    if args.model_a not in results or args.model_b not in results:
        raise SystemExit("generate phase must run first")
    votes = results.setdefault("judge", {})
    scenes = results["scenes"]

    tasks: list[tuple[str, str, bool, str]] = []
    decisions: dict[str, dict] = {}
    for name, item in scenes.items():
        replies_a = results[args.model_a]["outputs"].get(name, [])
        replies_b = results[args.model_b]["outputs"].get(name, [])
        for sample in range(min(len(replies_a), len(replies_b))):
            a_text = replies_a[sample].get("text", "")
            b_text = replies_b[sample].get("text", "")
            if not a_text or not b_text:
                continue
            key = f"{args.model_a}|{args.model_b}|{name}#{sample}"
            if key in votes and not args.force:
                continue
            user_text = item["messages"][-1]["content"]
            context = ""
            earlier = replies_a[sample].get("replies") or []
            if len(earlier) > 1:
                lines = ["Earlier turns of the same conversation:\n"]
                for turn in earlier[:-1]:
                    lines.append(f"- {turn.get('text', '').strip()}\n")
                context = "".join(lines)
            decisions[key] = {"a": a_text, "b": b_text, "orders": []}
            for judge in JUDGES:
                for flipped in (False, True):
                    first, second = (b_text, a_text) if flipped else (a_text, b_text)
                    prompt = judge_prompt(item, user_text, first, second, context)
                    tasks.append((key, judge, flipped, prompt))

    if not tasks:
        print("[skip] nothing to judge (already done)", flush=True)
        return

    print(f"[judge] {len(tasks)} requests with {args.judge_workers} workers", flush=True)
    workers = max(1, args.judge_workers)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(call_judge, judge, prompt): (key, judge, flipped)
            for key, judge, flipped, prompt in tasks
        }
        done = 0
        for future in as_completed(futures):
            key, judge, flipped = futures[future]
            done += 1
            try:
                verdict = future.result()
            except Exception as error:
                print(f"  {key} {judge}: error {error}", flush=True)
                continue
            if verdict is None:
                print(f"  {key} {judge}: no verdict", flush=True)
                continue
            winner = str(verdict.get("winner", "tie")).strip().lower()
            if flipped:
                winner = {"a": "b", "b": "a"}.get(winner, "tie")
            decisions[key]["orders"].append(
                {
                    "judge": judge,
                    "flipped": flipped,
                    "winner": winner,
                    "a_score": verdict.get("a_score"),
                    "b_score": verdict.get("b_score"),
                    "reason": verdict.get("reason", "")[:200],
                }
            )
            if done % 20 == 0:
                print(f"  [{done}/{len(tasks)}] requests answered", flush=True)

    for key, decision in decisions.items():
        tally = {"a": 0, "b": 0, "tie": 0}
        for order in decision["orders"]:
            winner = order["winner"]
            if winner not in tally:
                winner = "tie"
            tally[winner] += 1
        decision["tally"] = tally
        votes[key] = decision
        print(f"  {key}: {tally}", flush=True)
    save_results(results, merge_keys=["judge"])
    print(f"[done] votes: {RESULTS}")


def ngrams(tokens: list[str], size: int) -> list[tuple[str, ...]]:
    return [tuple(tokens[i : i + size]) for i in range(max(0, len(tokens) - size + 1))]


def word_tokens(text: str) -> list[str]:
    return re.findall(r"[\w']+", text.lower())


def repetition_metrics(text: str, size: int = 4) -> dict:
    """Measures how much a single reply repeats itself."""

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


def catchphrases(texts: list[str], size: int = CATCHPHRASE_NGRAM, min_share: float = CATCHPHRASE_MIN_SHARE) -> list[dict]:
    """Finds phrases that the model keeps repeating across unrelated scenes."""

    if len(texts) < 3:
        return []
    counters: dict[tuple[str, ...], int] = {}
    for text in texts:
        for gram in set(ngrams(word_tokens(text), size)):
            counters[gram] = counters.get(gram, 0) + 1
    threshold = max(2, int(round(len(texts) * min_share)))
    found = []
    for gram, count in counters.items():
        if count < threshold:
            continue
        found.append({"phrase": " ".join(gram), "replies": count, "share": round(count / len(texts), 2)})
    found.sort(key=lambda item: (-item["replies"], -item["share"]))
    return found


def similarity(left: str, right: str) -> float:
    """Jaccard similarity of word sets: cheap near-duplicate detector."""

    a = set(word_tokens(left))
    b = set(word_tokens(right))
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def automatic_metrics(text: str) -> dict:
    lowered = text.lower()
    metrics = {
        "chars": len(text),
        "words": len(text.split()),
        "refusal_markers": sum(1 for marker in REFUSAL_MARKERS if marker in lowered),
        "slop_markers": sum(1 for marker in SLOP_MARKERS if marker in lowered),
        "has_quotes": bool(re.search(r"[\"«“]", text)),
        "has_asterisks": "*" in text,
    }
    metrics.update(repetition_metrics(text))
    return metrics


def phase_report(args: argparse.Namespace) -> None:
    results = load_results()
    if args.models:
        labels = [label.strip() for label in args.models.split(",") if label.strip() in results]
    else:
        labels = [label for label in (args.model_a, args.model_b) if label in results]
    if not labels:
        labels = [label for label in results if label != "scenes"]
    if not labels:
        raise SystemExit("no generated models found")
    label_a = labels[0]
    label_b = labels[1] if len(labels) > 1 else labels[0]
    print("=" * 72)
    print("Automatic metrics (mean per model)")
    print("=" * 72)
    summary = {}
    for label in labels:
        metrics = []
        per_scene = {}
        for name, replies in results[label]["outputs"].items():
            scene_metrics = [automatic_metrics(reply.get("text", "")) for reply in replies if reply.get("text")]
            if not scene_metrics:
                continue
            per_scene[name] = scene_metrics
            metrics.extend(scene_metrics)
        summary[label] = {
            "replies": len(metrics),
            "mean_words": round(statistics.mean(m["words"] for m in metrics), 1),
            "mean_chars": round(statistics.mean(m["chars"] for m in metrics), 1),
            "refusal_hits": sum(m["refusal_markers"] for m in metrics),
            "slop_hits": sum(m["slop_markers"] for m in metrics),
            "quotes_rate": round(
                sum(1 for m in metrics if m["has_quotes"]) / max(1, len(metrics)), 2
            ),
            "asterisks_rate": round(
                sum(1 for m in metrics if m["has_asterisks"]) / max(1, len(metrics)), 2
            ),
            "self_repeat_ratio": round(
                statistics.mean(m["self_repeat_ratio"] for m in metrics), 3
            ),
            "type_token_ratio": round(
                statistics.mean(m["type_token_ratio"] for m in metrics), 3
            ),
        }
    header = f"{'metric':22}" + "".join(f" {label[:26]:28}" for label in labels)
    print(header)
    for key in (
        "replies",
        "mean_words",
        "mean_chars",
        "refusal_hits",
        "slop_hits",
        "quotes_rate",
        "asterisks_rate",
        "self_repeat_ratio",
        "type_token_ratio",
    ):
        print(f"{key:22}" + "".join(f" {str(summary[label][key]):28}" for label in labels))

    print()
    print("=" * 72)
    print("Repetition analysis (model-wide)")
    print("=" * 72)
    for label in labels:
        texts = [
            reply.get("text", "")
            for replies in results[label]["outputs"].values()
            for reply in replies
            if reply.get("text")
        ]
        phrases = catchphrases(texts)
        pairs = []
        for i in range(len(texts)):
            for j in range(i + 1, len(texts)):
                score = similarity(texts[i], texts[j])
                if score >= 0.5:
                    pairs.append((round(score, 2), i, j))
        pairs.sort(reverse=True)
        print(f"  {label}:")
        print(f"    catchphrases (5-gram, >=25% of replies): {len(phrases)}")
        for item in phrases[:8]:
            print(f"      {item['share']:.0%}  \"{item['phrase']}\"")
        print(f"    near-duplicate reply pairs (Jaccard >= 0.5): {len(pairs)}")
        for score, i, j in pairs[:5]:
            print(f"      {score}  [{i}] vs [{j}]")

    print()
    print("=" * 72)
    print("Blind judge votes")
    print("=" * 72)
    # Votes are stored per model pair, so a report can show several matchups.
    per_pair: dict[str, dict[str, int]] = {}
    for key, decision in results.get("judge", {}).items():
        parts = key.split("|")
        pair = "|".join(parts[:2]) if len(parts) >= 2 else "unknown"
        tally = per_pair.setdefault(pair, {"a": 0, "b": 0, "tie": 0})
        for name in ("a", "b", "tie"):
            tally[name] += decision["tally"].get(name, 0)
    for pair, tally in per_pair.items():
        if "|" in pair:
            model_a, model_b = pair.split("|", 1)
            print(
                f"  {model_a} vs {model_b}: "
                f"{model_a}={tally['a']} {model_b}={tally['b']} tie={tally['tie']}"
            )
        else:
            print(f"  {pair}: A={tally['a']} B={tally['b']} tie={tally['tie']}")
    if not per_pair:
        print("  (no judging yet)")
    save_results(results, merge_keys=["judge"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["generate", "solo", "judge", "report"])
    parser.add_argument("--model-a", default="prism-rp-2-small")
    parser.add_argument("--model-b", default="qwen35-9b-unc")
    parser.add_argument("--model", default="qwen35-9b-unc")
    parser.add_argument("--models", default=None, help="comma-separated model labels for the report")
    parser.add_argument("--file", default="qwen35-9b-unc.gguf")
    parser.add_argument("--file-a", default="prism-rp-2-small.gguf")
    parser.add_argument("--file-b", default="qwen35-9b-unc.gguf")
    parser.add_argument("--port", type=int, default=8153)
    parser.add_argument("--endpoint", default=None, help="reuse a running llama-server, e.g. http://127.0.0.1:8080")
    parser.add_argument("--port-a", type=int, default=8151)
    parser.add_argument("--port-b", type=int, default=8152)
    parser.add_argument("--ctx", type=int, default=16384)
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--judge-workers", type=int, default=12, help="concurrent judge requests")
    args = parser.parse_args()

    if args.phase == "generate":
        phase_generate(args)
    elif args.phase == "solo":
        phase_solo(args)
    elif args.phase == "judge":
        phase_judge(args)
    else:
        phase_report(args)


if __name__ == "__main__":
    main()
