"""Проверить полный student+processor на RU тексте и маленьком изображении."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from transformers import Qwen3VLForConditionalGeneration

from companion.embodiment.processor import ProceduralProcessor


def main() -> int:
    parser = argparse.ArgumentParser(description="Student processor smoke")
    parser.add_argument("--student", type=Path, default=Path("data/students/empty-qwen3vl-pilot"))
    parser.add_argument("--processor", type=Path)
    args = parser.parse_args()
    processor_path = args.processor or args.student / "processor"
    processor = ProceduralProcessor(processor_path)
    prepared = processor.prepare(
        "Осмотри неизвестную сигнатуру и верни одно действие.",
        Image.new("RGB", (32, 32), color=(30, 60, 90)),
    )
    model = Qwen3VLForConditionalGeneration.from_pretrained(args.student)
    model.eval()
    with torch.no_grad():
        output = model(
            input_ids=torch.tensor([prepared["input_ids"]], dtype=torch.long),
            pixel_values=torch.tensor(prepared["pixel_values"], dtype=torch.float32),
            image_grid_thw=torch.tensor(prepared["image_grid_thw"], dtype=torch.long),
            mm_token_type_ids=torch.tensor(
                [prepared["mm_token_type_ids"]], dtype=torch.long
            ),
        )
    print(
        json.dumps(
            {
                "input_tokens": len(prepared["input_ids"]),
                "patches": len(prepared["pixel_values"]),
                "logits": list(output.logits.shape),
                "ok": True,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
