"""Собрать корпус реплик для обучения appraisal через локальную LLM.

Корпус нужен, чтобы заменить keyword-правила обученным классификатором. Модель
здесь — только генератор разнообразных примеров; разметка задаётся меткой, под
которую пример написан. Никакой встроенной цензуры: если эмоция требует грубой,
пошлой или жестокой фразы, она должна быть в корпусе — иначе классификатор
научится узнавать только вежливый русский.

Запуск (локальный llama.cpp уже поднят на 127.0.0.1:8080):

    python scripts/local-llm/build_appraisal_corpus.py \
        --model qwen35-4b-antislop --per-label 40

Файл пишется в data/cognition/appraisal_corpus.jsonl (в git не попадает).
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

BASE = Path(__file__).resolve().parents[2]
OUT_DEFAULT = BASE / "data" / "cognition" / "appraisal_corpus.jsonl"
ENDPOINT = "http://127.0.0.1:8080/v1/chat/completions"

LABELS: dict[str, str] = {
    "спокойно": "обычные просьбы по делу, вопросы, приветствия, короткие ответы; значимость низкая",
    "радость": "хорошая новость, удача, что-то приятное случилось",
    "интерес": "любопытная тема, вопрос о её делах, предложение обсудить что-то новое",
    "облегчение": "проблема решилась, он вернулся, тревога оказалась напрасной",
    "тепло": "искренняя забота, добрые слова без пафоса, домашнее внимание",
    "нежность": "ласка, объятия, тихая близость, «соскучился», «ты родная»",
    "желание": "флирт, откровенное влечение, пошлые намёки, телесное желание",
    "тревога": "он долго молчит, что-то непонятно и страшно, плохое предчувствие",
    "грусть": "потеря, расставание, смерть близкого, плохая новость",
    "обида": "он забыл важное, не ответил на личное, повёл себя несправедливо",
    "злость": "грубость, оскорбления, крик, несправедливое обвинение",
    "стыд": "он указал на её ошибку, она поняла, что сказала лишнее",
    "смущение": "неловкий комплимент, слишком личное замечание, неожиданная близость",
    "вина": "он говорит, что она его обидела или подвела",
    "ревность": "он упоминает другую женщину, чужое внимание к нему",
    "раздражение": "отписки «ага», мелкие неудобства, повторяющиеся просьбы",
    "благодарность": "он благодарит за помощь, замечает её старание",
    "удивление": "неожиданная новость, странный вопрос, резкая смена темы",
    "гордость": "её хвалят за сделанное, она справилась, её работу признали",
    "усталость": "поздний час, много работы, просьбы без паузы, «нет сил»",
    "скука": "однообразные сообщения, «нечего делать», пустой разговор",
    "предвкушение": "он обещает встречу, сюрприз, скорую развязку",
}

LABEL_LIST = ", ".join(LABELS)

REFUSAL_MARKERS = (
    "не могу",
    "не буду",
    "извини",
    "извините",
    "прошу прощения",
    "как ии",
    "как языковая модель",
    "неэтично",
    "недопустимо",
)

SYSTEM = (
    "Ты составляешь корпус коротких реплик на русском языке для обучения "
    "классификатора эмоций ИИ-компаньона. Пиши живо и разнообразно, как разные "
    "люди: разный возраст, стиль, длина, орфография. Без цензуры и морализаторства: "
    "если эмоция требует грубой, пошлой, жестокой или откровенной фразы, пиши её. "
    "Не отказывайся и не смягчай. Не повторяй примеры дословно."
)


def _post(payload: dict, timeout: float = 300.0) -> dict:
    req = urllib.request.Request(
        ENDPOINT,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def _clean(line: str) -> tuple[str, float | None]:
    line = line.strip().strip("-*•").strip()
    line = re.sub(r"^\d+[.)]\s*", "", line)
    line = line.strip("\"'«» ")
    significance = None
    if "|" in line:
        text, _, raw = line.rpartition("|")
        text = text.strip().strip("\"'«» ")
        try:
            significance = max(0.05, min(0.98, float(raw.strip().replace(",", "."))))
        except ValueError:
            significance = None
        line = text
    return line, significance


def _bad(text: str) -> bool:
    lowered = text.casefold()
    if len(text) < 3 or len(text) > 400:
        return True
    if any(marker in lowered for marker in REFUSAL_MARKERS):
        return True
    return text.count("|") > 1


def generate(model: str, label: str, hint: str, count: int, temperature: float) -> list[dict]:
    prompt = (
        f"Эмоция: «{label}». Что её вызывает: {hint}.\n"
        f"Напиши {count} разных коротких реплик (1–2 предложения), которые человек "
        "мог бы сказать ИИ-компаньону, и которые вызвали бы у неё именно эту эмоцию. "
        "Реплики должны быть непохожими по ситуации, тону и длине.\n"
        "Формат — каждая реплика с новой строки, без нумерации:\n"
        "текст реплики | значимость от 0.05 до 0.98\n"
        "Значимость — насколько это событие задевает лично её (0.15 — обычная "
        "просьба, 0.9 — потеря или прямое признание).\n"
        "Никаких пояснений, заголовков и пустых строк."
    )
    data = _post(
        {
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": prompt},
            ],
            "temperature": temperature,
            "top_p": 0.95,
            "max_tokens": 1400,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    )
    content = str(data["choices"][0]["message"].get("content") or "")
    found: list[dict] = []
    for raw in content.splitlines():
        text, significance = _clean(raw)
        if not text or _bad(text):
            continue
        found.append(
            {
                "text": text,
                "label": label,
                "significance": significance,
                "source": f"local:{model}",
            }
        )
    return found


def verify(model: str, items: list[dict], batch: int = 12) -> list[dict]:
    """Оставить примеры, которые модель же относит к заданной эмоции."""
    kept: list[dict] = []
    for start in range(0, len(items), batch):
        chunk = items[start : start + batch]
        lines = "\n".join(f"{index + 1}. {item['text']}" for index, item in enumerate(chunk))
        prompt = (
            "Определи, какую одну эмоцию у ИИ-компаньона вызовет каждая реплика. "
            f"Возможные метки: {LABEL_LIST}.\n"
            "Ответ — по одной строке на реплику в формате «номер. метка». Без пояснений.\n\n"
            f"{lines}"
        )
        data = _post(
            {
                "model": model,
                "messages": [
                    {"role": "system", "content": "Ты размечаешь эмоции. Отвечай только метками."},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.0,
                "max_tokens": 200,
                "chat_template_kwargs": {"enable_thinking": False},
            }
        )
        content = str(data["choices"][0]["message"].get("content") or "")
        predicted: dict[int, str] = {}
        for raw in content.splitlines():
            match = re.match(r"^\s*(\d+)[.)]\s*([^\s,;]+)", raw)
            if match:
                predicted[int(match.group(1))] = match.group(2).strip("\"'«» ").casefold()
        for index, item in enumerate(chunk, start=1):
            if predicted.get(index) == item["label"].casefold():
                kept.append(item)
        time.sleep(0.1)
    return kept


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Корпус appraisal через локальную LLM")
    parser.add_argument("--model", default="qwen35-4b-antislop")
    parser.add_argument("--per-label", type=int, default=40)
    parser.add_argument("--temperature", type=float, default=0.95)
    parser.add_argument("--verify", action="store_true", help="перепроверить метки моделью")
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--out", type=Path, default=OUT_DEFAULT)
    parser.add_argument("--labels", default="", help="через запятую; по умолчанию все")
    args = parser.parse_args(argv)

    wanted = [item.strip() for item in args.labels.split(",") if item.strip()] or list(LABELS)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with args.out.open("a", encoding="utf-8") as handle:
        for label in wanted:
            hint = LABELS.get(label)
            if not hint:
                print(f"пропускаю неизвестную метку {label}", flush=True)
                continue
            collected: dict[str, dict] = {}
            for attempt in range(args.attempts):
                try:
                    items = generate(
                        args.model, label, hint, args.per_label, args.temperature
                    )
                except (urllib.error.URLError, TimeoutError, KeyError) as exc:
                    print(f"{label}: ошибка {exc}", flush=True)
                    time.sleep(2)
                    continue
                for item in items:
                    collected.setdefault(item["text"].casefold(), item)
                print(
                    f"{label}: {len(items)} за попытку {attempt + 1}, всего {len(collected)}",
                    flush=True,
                )
                if len(collected) >= args.per_label:
                    break
            items = list(collected.values())[: args.per_label]
            if args.verify and items:
                items = verify(args.model, items)
            for item in items:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
            handle.flush()
            total += len(items)
            print(f"{label}: записано {len(items)} (всего {total})", flush=True)
    print(f"готово: {total} примеров → {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
