"""Генеративная evaluation persona-студента на test-сплите.

Загружает 4-bit базу и LoRA-адаптер, генерирует ответ на каждый пример test
сплита и пишет JSON для ручного разбора: example_id, scenario, target,
generation. Автометрики только вспомогательные (длина, пустые генерации,
паррот); решение принимает человек — та же дисциплина, что у persona-корпуса.

Паррот-проверка важна: критерий варианта B в §94 — «поверхностное заучивание
характера». Если модель дословно воспроизводит target на всех примерах, это
признак запоминания, а не усвоения голоса.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Any

# Тот же fragmentation-killer, что у train_persona_student.py: линейное
# внимание Qwen3.5 на Windows рвёт блоки без expandable_segments.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from companion.persona.int8_embeddings import apply_int8_embeddings
from companion.persona.training import (
    enable_efficient_gqa_fallback,
    free_vision_tower,
    load_persona_examples,
    persona_base_sha256,
    resolve_compute_dtype,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Persona student generation eval")
    parser.add_argument("--base", type=Path, required=True, help="HF-база (каталог весов)")
    parser.add_argument("--dataset", type=Path, required=True, help="persona-датасет")
    parser.add_argument(
        "--adapter",
        type=Path,
        required=True,
        help="каталог адаптера или run-каталог с last_checkpoint.json",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=0, help="0 — все примеры")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0, help="0 — greedy")
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=1702)
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["bfloat16", "float16"],
        help="precision весов/4-bit compute; float16 для Colab T4 (Turing без bf16)",
    )
    parser.add_argument(
        "--int8-embeddings",
        action="store_true",
        help="int8-квантование эмбеддингов (обязательно, если обучение шло с int8_embeddings: true)",
    )
    parser.add_argument(
        "--amp",
        action="store_true",
        help="autocast bf16 при генерации (обязательно, если обучение шло с amp: true — нумерика должна совпадать)",
    )
    return parser


def _resolve_adapter(adapter: Path) -> Path:
    """Каталог адаптера: сам каталог или run-каталог через last_checkpoint.json."""
    adapter = Path(adapter)
    if (adapter / "adapter_config.json").is_file():
        return adapter
    last = adapter / "last_checkpoint.json"
    if last.is_file():
        meta = json.loads(last.read_text(encoding="utf-8"))
        candidate = adapter / str(meta["path"])
        if (candidate / "adapter_config.json").is_file():
            return candidate
    raise FileNotFoundError(f"не найден adapter_config.json в {adapter}")


def _load_model(
    base: Path, adapter_dir: Path, compute_dtype: Any, *, int8_embeddings: bool = False
) -> tuple[Any, Any]:
    from peft import PeftModel
    from transformers import AutoTokenizer, BitsAndBytesConfig, Qwen3_5ForConditionalGeneration

    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    base_model = Qwen3_5ForConditionalGeneration.from_pretrained(
        base,
        quantization_config=quantization,
        dtype=compute_dtype,
        device_map="auto",
        local_files_only=True,
    )
    if int8_embeddings:
        # Нумерика evaluation должна совпадать с обучением: адаптер обучался
        # поверх int8-эмбеддингов — и оцениваем поверх тех же.
        apply_int8_embeddings(base_model)
    model = PeftModel.from_pretrained(base_model, adapter_dir)
    model.eval()
    return model, tokenizer


def _prompt_for(tokenizer: Any, example: dict[str, Any]) -> str:
    try:
        return tokenizer.apply_chat_template(
            example["messages"],
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            example["messages"], add_generation_prompt=True, tokenize=False
        )


def _generate(
    model: Any,
    tokenizer: Any,
    prompt: str,
    *,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    amp: bool = False,
) -> str:
    import contextlib

    import torch

    inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to(model.device)
    generate_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if temperature > 0:
        generate_kwargs.update(
            {"do_sample": True, "temperature": temperature, "top_p": top_p}
        )
    else:
        generate_kwargs["do_sample"] = False
    # AMP при генерации — только если обучение шло с autocast: нумерика eval
    # должна совпадать с training (те же bf16-ядра для дельты LoRA).
    autocast_context = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if amp and torch.cuda.is_available()
        else contextlib.nullcontext()
    )
    with torch.inference_mode(), autocast_context:
        generated = model.generate(**inputs, **generate_kwargs)
    new_tokens = generated[0, inputs["input_ids"].shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def _parrot_ratio(target: str, generation: str) -> bool:
    """Дословное совпадение или генерация-подстрока target — признак запоминания."""
    target_norm = " ".join(target.split())
    generation_norm = " ".join(generation.split())
    if not generation_norm:
        return False
    return target_norm in generation_norm or generation_norm in target_norm


def main() -> int:
    args = _parser().parse_args()
    random.seed(args.seed)
    # Баг GQA@hd256 на Windows-сборке torch — см. enable_efficient_gqa_fallback.
    enable_efficient_gqa_fallback()
    examples, manifest = load_persona_examples(args.dataset, args.split)
    if args.limit > 0:
        examples = examples[: args.limit]
    adapter_dir = _resolve_adapter(args.adapter)
    base_sha256 = persona_base_sha256(args.base)

    compute_dtype = resolve_compute_dtype(args.dtype)
    model, tokenizer = _load_model(
        args.base, adapter_dir, compute_dtype, int8_embeddings=args.int8_embeddings
    )
    # Text-only генерация: зрение не используется, а стоит VRAM.
    free_vision_tower(model)
    results: list[dict[str, Any]] = []
    started = time.time()
    for index, example in enumerate(examples, start=1):
        prompt = _prompt_for(tokenizer, example)
        generation = _generate(
            model,
            tokenizer,
            prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            amp=args.amp,
        )
        results.append(
            {
                "example_id": example["example_id"],
                "task_id": example["task_id"],
                "scenario_id": example["scenario_id"],
                "language": example["language"],
                "target": example["target"],
                "generation": generation,
                "gen_tokens": len(
                    tokenizer(generation, add_special_tokens=False)["input_ids"]
                ),
                "parrot": _parrot_ratio(example["target"], generation),
            }
        )
        print(
            json.dumps(
                {"progress": f"{index}/{len(examples)}", "example_id": example["example_id"]},
                ensure_ascii=False,
            ),
            flush=True,
        )
    parrots = sum(1 for item in results if item["parrot"])
    empty = sum(1 for item in results if not item["generation"].strip())
    payload = {
        "schema": "persona-student-eval-v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base": str(args.base),
        "base_sha256": base_sha256,
        "adapter": str(adapter_dir),
        "dataset_sha256": manifest["dataset_sha256"],
        "split": args.split,
        "int8_embeddings": args.int8_embeddings,
        "amp": args.amp,
        "sampling": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_new_tokens": args.max_new_tokens,
            "seed": args.seed,
        },
        "summary": {
            "examples": len(results),
            "parrot": parrots,
            "empty": empty,
            "mean_gen_tokens": round(
                sum(item["gen_tokens"] for item in results) / len(results), 1
            )
            if results
            else 0,
            "elapsed_sec": round(time.time() - started, 1),
        },
        "examples": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"summary": payload["summary"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())