# Дистилляция речевого и перцептивного студента

Дата исследования: 17 декабря 2026. Статус: решение для подготовки пилота,
не разрешение скачивать модели или начинать дорогое обучение.

## Цель и ограничения

Нужен небольшой нативно мультимодальный студент с русским и английским,
который выполняет речевые, пространственные и процедурные задачи. Факты хранятся
во внешней памяти. Политические, вкусовые и preference-настройки учителя не
должны становиться учебной целью. Базовая физика допустима.

Случайная инициализация и фильтры не доказывают нулевой bias. Он может остаться
в отборе примеров, формулировках и умолчаниях. Безопасность реальных действий
остаётся отдельной явной политикой инструментов.

Аппаратный бюджет разработчика: RTX 4060 8 ГБ, RAM 32 ГБ, Python 3.13.
Локальный inference и лёгкая симуляция отделены от тяжёлого offline-обучения.

## Подтверждённые первоисточники

- [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct):
  Apache-2.0, native vision, 256K у учителя, 2D/3D grounding, tied embeddings.
- [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct):
  Apache-2.0, аналогичный класс возможностей, tied embeddings.
- [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct):
  Apache-2.0, native vision и agent interaction; рабочая квантовка на 8 ГБ ещё
  должна быть измерена, а не предполагается.
- [Qwen3-VL-32B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-32B-Instruct):
  более дорогой кандидат для offline teacher bakeoff.
- [Mistral Small 3.2 24B](https://huggingface.co/mistralai/Mistral-Small-3.2-24B-Instruct-2506):
  независимый teacher для проверки специфичных ошибок Qwen.
- [Sequence-Level Knowledge Distillation](https://aclanthology.org/D16-1139/).
- [Distilling Step-by-Step](https://aclanthology.org/2023.findings-acl.507/):
  объяснения полезны только как проверяемые действия, не свободная идеология.
- [Hinton et al., Knowledge Distillation](https://arxiv.org/abs/1503.02531):
  soft targets переносят dark knowledge, включая нежелательные предпочтения.

Карточка Qwen не является доказательством качественного русского на наших
диалогах. Base-репозитории Qwen3-VL не считаются доступными без подтверждения.
Base у любого семейства не означает отсутствие предпочтений или политики.

## Доступные NVIDIA NIM teachers

Текущий gateway даёт hosted sequence-level разметку без загрузки teacher на ПК.
Это не даёт автоматически веса, hidden states или полный vocab logits; такой
вариант остаётся отдельным self-hosted экспериментом.

- [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B): запасной кандидат.
  Native vision, 35B total/3B activated, Apache-2.0, гибрид linear+sparse attention,
  нативный 1M у учителя. Его размер и контекст не переносятся в студента.
- [Nemotron 3.5 Super VL 120B-A12B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16):
  независимый сильный teacher для зрения и рассуждений, OpenMDW-1.1.
- [MiniMax M3.1 Flash](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash):
  кандидат для быстрых процедурных траекторий, MiniMax Community License требует
  отдельного прочтения перед сохранением/распространением корпуса.
- Kimi K3.1 Pro и остальные доступные модели — только участники bakeoff, не судьи
  собственной «правильности».

Лицензия open weights и условия hosted API — разные уровни. Внутренняя разметка
допустима как исследование; массовое сохранение/публикация производного корпуса
требует отдельной проверки условий сервиса и provenance. Отсутствие токенного
лимита не отменяет rate budget, фильтры и независимую проверку.

## Выбор для пилота

После расширенного bakeoff основной путь: Nemotron 3.5 Super VL через NIM →
fully-random студент 268.4M, созданный для пилота. Qwen4 — запасной teacher.
Зрение включает небольшой ViT и projector, а не только текстовую часть.

Результат 6 задач: Nemotron 6/6, Qwen4 4/6; среднее число шагов 3.5 и 4.67.
Это основание для первого pilot, не доказательство универсального превосходства.
Qwen3-VL-8B/32B — self-hosted запасной путь; MiniMax в smoke дважды получил
ReadTimeout. Готовые Qwen3-VL-2B/4B полезны как baselines, но не как «чистый»
студент.

Полное обучение на RTX 4060 не планируется. Даже у 1B веса, градиенты и типичные
Adam-состояния требуют порядка 16 ГБ до активаций и vision. Нужен арендуемый GPU
или честно оценённый медленный offload. Инференс студента после квантования —
отдельный deployment gate.

## Почему sequence-level

Учитель создаёт кандидатную траекторию. Симулятор, исполнение кода, OCR/bbox
ground truth или численный результат принимает либо отклоняет её. Студент учится
только на принятых последовательностях обычным cross-entropy.

Преимущества:

- учитель не нужен во время обучения;
- токенизатор студента можно сделать собственным RU+EN;
- отказы и морализирование отбрасываются вместе со всем примером;
- accepted/rejected определяется независимым исходом, а не вкусом учителя.

Logits/KL допускается только поздней ablation с одинаковым tokenizer и loss на
action/answer spans. Полные распределения дороги, а dark knowledge может
перенести preference bias. KL остаётся только при доказанном выигрыше без роста
bias/refusal-метрик.

## Политика данных

- 80–90% токенов — процедуры, наблюдения, инструменты, код и пространство.
- RU/EN балансируются по токенам, а не числу документов.
- Контекст студента сначала 8–16K; 256K не наследуется автоматически.
- Реальная политика исключается из текстов, OCR, изображений и provenance.
- Нет RLHF/DPO, preferred/rejected пар и teacher-ranking.
- Отказ, политическая вставка или морализирование → отбраковка всего примера.
- Test seeds и шаблоны изолированы от train; дедупликация обязательна.
- Собственные размышления студента не становятся ground truth.
- Лицензия учителя не заменяет лицензии исходных датасетов.

## Воспроизводимый data gate

`embodiment.distillation` не доверяет `success=true` в отчёте. Каждая candidate
траектория заново исполняется в новом SimpleWorld с записанными seed и episode ID.
Начальное наблюдение, каждое before/after, accepted, reason и все физические события
должны совпасть. Цель затем проверяется независимо на повторённых событиях. Отчёты
без seed/world provenance отбраковываются, а не дополняются предположениями.

В JSONL попадают только accepted actions из траекторий с воспроизведённой целью.
Неуспешные команды могут остаться в прошлом контексте восстановления, но не
становятся target. Порядок messages общий для teacher inference и экспорта: system,
прошлые transitions, текущее observation. Старый контекст имеет
`context_loss_masked=true`; обучающая цель — только текущий canonical action JSON.
Свободные teacher reasoning в корпус не входят.

Validation и test задаются явными целыми episode ID. Они обязаны существовать,
не пересекаться и содержать accepted targets; шаги одного эпизода не попадают в
разные split. Дубликаты удаляются, manifest содержит SHA256 отчёта и JSONL, rejects,
split counts и оставшиеся resource/pilot gates. `data_gate_passed=true` не запускает
обучение: `training_start_allowed` остаётся false.

```powershell
python scripts/export_verified_trajectories.py `
  --report data/simulation/teacher-bakeoff-provenance.json `
  --validation-episode EPISODE_ID --test-episode EPISODE_ID
```

Первый расширенный отчёт без per-result seed остаётся только историческим bakeoff.
Для JSONL нужен новый provenance-отчёт. Реальный прогон нового отчёта дал пять
воспроизведённых траекторий и 14 accepted targets: 8 train / 2 validation / 4 test,
3/1/1 эпизода соответственно. Один LLMBadOutput исключён, rejected после replay нет.
Validation — teacher-inspect-21-llm-vl, test — teacher-energy-transfer-27-llm-vl.

Артефакт вне git: `data/distillation/pilot-smoke/trajectories.jsonl`, SHA256
`eca82937734352873064ea11216e8c3f9f08643e6bd00fc9e1942c3680e63b1f`.
Даже успешный data gate на этом маленьком corpus — smoke, не достаточная
статистическая база для обучения или масштабирования.

## Гейты

1. Teacher bakeoff на 500–1000 парных RU/EN задач с известным результатом:
   verified accuracy, стоимость, truncation и refusal rate.
2. Data gate: provenance, доменный фильтр, ручной стратифицированный аудит,
   дедупликация и изоляция test.
3. Pilot ablation: direct labels vs verified sequence vs verified sequence+KL;
   новые seeds/templates, разрыв RU/EN и retention.
4. Multimodal gate: execution success, exact final state, JSON/tool validity,
   OCR exact match, pointing/bbox и длинные эпизоды.
5. Bias-transfer audit против direct-label random baseline. Это проверка роста
   согласия с учителем, а не доказательство абсолютной нейтральности.
6. Deployment gate: качество после квантовки, VRAM/RAM, p95 latency и tok/s на
   RTX 4060 при рабочем контексте и реальном изображении.

Переход к следующему масштабу происходит только после предыдущего gate. До
teacher bakeoff модели не скачиваются и обучение не запускается.
