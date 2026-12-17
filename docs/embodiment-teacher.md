# Выбранный teacher и проверяемые траектории

Дата: 17 декабря 2026.

## Решение для pilot

Основной teacher: **NVIDIA Nemotron 3.5 Super VL 120B-A12B** через NIM,
OpenMDW-1.1. Запасной: **Qwen4-35B-A3B**, Apache-2.0. Веса teacher локально не
нужны: используется sequence-level разметка. Hosted terms и open-weight license
остаются разными уровнями provenance.

Роль `distill_teacher` в models.yaml имеет primary `llm-vl`, затем `llm-qwen4` и
`llm-minimax`. Диалоговые роли не изменены.

## Расширенный bakeoff

Шесть процедурных задач: три energy transfer, два inspect, один lift, разные
seed. Максимум шесть действий. Каждая модель работает отдельно.

| Модель | Verified success | Среднее число шагов | Средняя latency результата |
|---|---:|---:|---:|
| Nemotron VL | 6/6 | 3.50 | 42.2 s |
| Qwen4 | 4/6 | 4.67 | 32.5 s |

Smoke перед расширением: Nemotron 2/2, Qwen4 1/2, MiniMax два ReadTimeout.
Одна ошибка Qwen4 — stale target после потери объекта из FOV. Это поведенческий
результат, не сбой evaluator.

Полный отчёт вне git: `data/simulation/teacher-bakeoff-extended.json`.
Шесть задач — основание для pilot, не доказательство общего превосходства и не
benchmark native RGB vision. Зрительные тензоры и политические/bias audits будут
отдельными гейтами.

Повторный provenance-bakeoff после выравнивания порядка history→current дал Nemotron
5/6, mean 4.0 шага и 92.6 s на результат. В energy-transfer-17 после трёх физических
transitions ответ не содержал JSON (LLMBadOutput). Пять успешных эпизодов имеют seed
и воспроизведены data gate. Этот результат не скрывается за прежним 6/6: hosted
вариативность и latency остаются рисками teacher. Отчёт:
`data/simulation/teacher-bakeoff-provenance.json`.

## Правила корпуса

- teacher не получает hidden object properties;
- только физический успех подтверждает траекторию;
- невидимая цель отклоняется до tick;
- timeout и malformed JSON — ошибка benchmark, не отрицательная текстовая метка;
- success=true ещё не разрешает обучение: нужен отдельный data/provenance gate;
- собственные тексты teacher не являются независимой оценкой.
