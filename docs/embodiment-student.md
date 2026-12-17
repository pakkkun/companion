# Пустой multimodal студент

Создан 17 декабря 2026 как первая воспроизводимая исходная точка, не как
обученная модель.

## Артефакт

Путь вне git: `data/students/empty-qwen3vl-pilot`.

- Архитектура: Qwen3VLForConditionalGeneration, текст+vision encoder+projector.
- Параметры: **268 403 712**.
- Состояние: `empty_random`, seed=1701.
- `base_weights=null`, `teacher_outputs=false`, `training_examples=0`,
  `political_examples=0`.
- Веса: `model.safetensors`, SHA-256
  `2748813ea83ccc4d368e82e54fca139e5b5e3d5b48085a7dbd990ca1be60eb3e`.
- Манифест: `student_manifest.json` со спецификацией и ограничениями.
- Контекст: 8192, vocab 32768. Длинный контекст учителя не наследуется.

Воспроизведение:

```powershell
.venv\Scripts\python.exe scripts\create_empty_student.py
```

Проверка `smoke_student` заново загружает safe tensors и выполняет text forward и
native vision forward. Обе формы logits: `[1, 3, 32768]`. Это доказывает только
исполняемость, а не качество. Случайная модель ещё не понимает язык и изображения.
Tokenizer/processor уже создан в `processor/`: собственный RU+EN ByteLevel BPE,
8000 процедурных строк, teacher_outputs=false, political_examples=0. Reserved ID
выравнивают vocab с multimodal special tokens модели.

Полная проверка `scripts/check_student_processor.py`: русская инструкция и RGB
32×32 → 31 token, 4 patch, logits `[1, 31, 32768]`. Это integration smoke, не
языковое или визуальное качество.

## Ближайшие гейты

1. Воспроизводимость hash на tiny и отсутствие teacher provenance — уже есть.
2. Tokenizer/processor и RU+EN procedural smoke corpus.
3. Teacher bakeoff и data gate.
4. Возобновляемый pilot training с прямыми baseline-экспериментами.
5. Отложенные text/vision tasks, bias audit и deployment на RTX 4060.
