# Дистилляция в бесплатном Google Colab

Дата: 18 декабря 2026. Pipeline подготовлен, но полноценный pilot ещё не разрешён
и не запускался.

## Подтверждённый phone smoke

Пользователь выполнил `companion_phone_smoke.ipynb` в своём Colab через GitHub.
Финальный результат: `memory_probe_ok=true`, `main_weights_changed=false`,
`peak_allocated_gib=1.9764`, `tiny_checkpoint=checkpoint-1`, `pilot_started=false`,
`quality_claimed=false`. Это первый подтверждённый внешний GPU run pipeline.

Полученные 1.9764 GiB относятся к одному короткому forward+backward batch без
optimizer states и не гарантируют память полного AdamW step или длинного контекста.

Следующий запуск optimizer-inclusive probe также успешен: `optimizer_step=true`,
`weights_restored=true`, `main_weights_changed=false`, `peak_allocated_gib=4.3319`.
AdamW действительно изменил веса, после чего CPU backup полностью восстановил их.
Это снимает ресурсный риск для короткого pilot batch. Для длинных trajectories gate
дополнительно требует `input_tokens >= distillation.yaml:min_probe_tokens` (1024);
CLI выбирает самый длинный доступный example, поэтому короткого probe недостаточно.

## Что реализовано

- `training_data.py`: проверка SHA256 JSONL, episode split, RU+EN chat formatting,
  target-only labels, padding/truncation, native image patches и mm_token_type_ids.
- `training.py`: AdamW, FP16 autocast на CUDA, gradient checkpointing/accumulation,
  validation loss, deterministic DataLoader, atomic checkpoints и resume.
- Checkpoint содержит model safetensors, optimizer, scheduler, GradScaler, Python/
  NumPy/Torch/CUDA RNG, global micro-batch, settings и dataset hash.
- `resource_probe.json`: `--probe` измеряет backward, а `--optimizer-probe` выполняет
  один AdamW step с CPU backup, измеряет peak allocated/reserved и восстанавливает
  каждый weight tensor. Полный запуск требует optimizer-inclusive probe с
  `weights_restored=true` и совпадающими settings/dataset/initial weights.
- `training_bundle.py`: перенос exact random weights, processor, dataset и config с
  per-file hashes и защитой от path traversal. Модель не скачивается из интернета.
- `evaluation.py`: checkpoint сам генерирует команды на held-out episodes. Teacher
  history не передаётся; SimpleWorld проверяет физическую цель и JSON/action validity.
  Отчёт содержит две честные метрики: `successes` — только строгий вывод модели без
  починки формата, `successes_repaired` — с мягким разбором (`action_repair.py`, чинит
  обвязку текстом, fences, python-константы и обрыв на полуслове, но не выдумывает
  смысл). Сырой вывод невалидных действий сохраняется в `raw_output` для диагностики.
- `data_audit.py` + `scripts/audit_corpus.py` / `approve_corpus.py`: проверка
  целостности и стратифицированный sample для ручного аудита; одобрение только явным
  `--confirm` и только при совпадении SHA. Одобрение открывает лишь data gate.
- `notebooks/companion_colab.ipynb`: отдельные флаги probe, tiny smoke, pilot и
  evaluation. Команды печатают stdout сразу, `MIN_FREE_DISK_GIB` применяется к
  фактическому `paths['config']`, а повторный pilot при наличии checkpoint требует
  явный resume или новый `RUN_DIR`.

## Почему resume переносим

Состояние micro-batch позволяет повторить тот же порядок examples после разрыва.
Checkpoint можно делать только на границе gradient accumulation. При resume
сверяются settings и dataset hash. Tiny CPU integration доказывает, что resumed
веса побитово совпадают с непрерывным двухшаговым запуском.

## Локальная подготовка bundle

```powershell
.venv\Scripts\python.exe scripts\package_training_bundle.py
```

Результат вне git: `data/distillation/training-bundle.zip`. Текущий bundle собран
с `data/distillation/bundle-data-v3` (копия `real-pilot-v3`: 1085 verified
trajectories, 2733 examples):
1 092 323 216 bytes, SHA256
`975a6d8a70fa2bf444b1a35fed571d8f8950e30c4771baa52a67c22dc9e14ffa`.
Корпус одобрен вручную (`training_start_allowed=true`, reviewer `owner`).
Внутри:

```text
student/              random safetensors + config + student_manifest
student/processor/  RU+EN tokenizer и processor manifests
data/                trajectories.jsonl + manifest (+ images, если появятся)
distillation.yaml
bundle_manifest.json
```

В bundle нет teacher weights, NVIDIA/Google keys, живой SQLite или личной переписки.
До ручного одобрения corpus имел `training_start_allowed=false`; сейчас одобрение
внутри bundle, но `resource_gate` и `pilot_gate` ещё требуют optimizer-inclusive
probe на GPU.

## Только телефон: без ПК и Drive

Для запуска без редактирования флагов используйте
`notebooks/companion_phone_smoke.ipynb`: «Выполнить все» автоматически создаёт
артефакты, делает main memory probe и один tiny step. В нём нет Drive, bundle,
RUN_PILOT или evaluation. Итоговая ячейка печатает memory_probe_ok,
main_weights_changed, optimizer_step, weights_restored, tiny_checkpoint и
quality_claimed=false.

Основной notebook `companion_colab.ipynb` остаётся вариантом с ручными флагами и
Drive resume; по умолчанию в нём `USE_GOOGLE_DRIVE=False`. Если bundle остался на
домашнем ПК, для проверки концепта используйте отдельный phone smoke notebook.
При `USE_GOOGLE_DRIVE=False` основной notebook по-прежнему умеет создать random
student по seed, processor и шесть direct-label действий через
`create_smoke_dataset`. Этот corpus проходит физический replay, но имеет
`smoke_only=true` и не является hosted teacher разметкой. Он пригоден только для
memory probe и одного tiny optimizer step.

Порядок с телефона:

1. Заново открыть notebook из GitHub после обновления, выбрать GPU runtime.
2. Выполнить setup, ячейку optional Drive (она ничего не запросит) и создание
   артефактов. Создание 268.4M random weights займёт место во временном `/content`.
3. Выполнить dry-run, затем при желании `RUN_MEMORY_PROBE=True` или
   `RUN_TINY_SMOKE=True` в соответствующей ячейке.
4. Не включать `RUN_PILOT`: generated smoke corpus имеет
   `training_start_allowed=false`, а локальный `/content` исчезнет после отключения.

Это проверка инфраструктуры, а не обученный компаньон. Для реального pilot всё ещё
нужны полный approved corpus и постоянные checkpoints в Drive.

## Запуск в Colab с bundle

1. Открыть `notebooks/companion_colab.ipynb` в Google Colab через собственный
   браузер и аккаунт. Пароль, 2FA и cookies в чат или код не передаются.
2. Выбрать GPU runtime. Бесплатный тариф не гарантирует тип GPU, доступность или
   длительность. torch не переустанавливается notebook, чтобы не сломать CUDA.
3. В Google Drive создать `MyDrive/companion-distillation/` и загрузить туда
   `training-bundle.zip` под именем `training-bundle.zip`.
4. Проверить `MIN_FREE_DISK_GIB`: `None` сохраняет порог bundle, число явно меняет
   `paths['config']`. После изменения settings probe пересоздаётся, а не подменяется.
5. Выполнить setup, интерактивно разрешить Drive и проверить bundle/dry-run.
6. Явно установить `RUN_MEMORY_PROBE=True` и выполнить probe. OOM означает изменение
   resource plan (меньше context/batch или другой GPU), а не обход gate.
7. По желанию выполнить одношаговый `RUN_TINY_SMOKE=True`. Он проверяет только
   исполняемость и не делает основной студент обученным.
8. Полный `RUN_PILOT=True` имеет смысл только после достаточного corpus, аудита,
   `training_start_allowed=true` и успешного probe. При существующем
   `last_checkpoint.json` notebook потребует `RESUME_CHECKPOINT` или новый `RUN_DIR`.
9. Для оценки завершённого run установить `RUN_PILOT=False`, `RUN_EVALUATION=True`
   и выполнить только evaluation-ячейку; она читает `last_checkpoint.json`.

## После отключения

Colab может разорвать сессию и удалить `/content`; Drive остаётся источником
возобновления. Поэтому checkpoints пишутся в:

```text
MyDrive/companion-distillation/runs/pilot-01/checkpoint-N/
```

После reconnect повторить setup/extract, прочитать `last_checkpoint.json` и задать:

```python
RESUME_CHECKPOINT = RUN_DIR / "checkpoint-N"
RUN_PILOT = True
```

Нельзя менять dataset или training settings при resume. Незавершённый `.tmp` не
считается checkpoint. Несколько полных checkpoints требуют десятки ГБ; лимит Drive
и фактический размер проверяются до запуска. Автоматического фонового выполнения
после закрытия бесплатного Colab нет.

## Google Drive на 15 ГБ

Один полный checkpoint студента — около 2.7 ГБ, а бесплатный Drive даёт 15 ГБ на
всё хранилище. Поэтому:

- `training.keep_last_checkpoints` задаёт, сколько последних `checkpoint-*` держать.
  Старые удаляются сразу после успешной записи нового и только после обновления
  `last_checkpoint.json`. Для Drive ставьте `1`, `0` — хранить все.
- Удалённые в Drive файлы попадают в корзину и продолжают занимать квоту, пока
  корзина не очищена: https://drive.google.com/drive/trash → «Очистить корзину».
- Запись checkpoint в Drive через FUSE идёт минутами. Для длинных запусков быстрее
  держать `RUN_DIR` в `/content/...` (110 ГБ, локальный диск) и копировать на Drive
  только финальный checkpoint и небольшие JSON-отчёты. Помните, что `/content`
  исчезает при отключении runtime, поэтому копировать надо до отключения.
- Публикация проверенного checkpoint из локального run в Drive:

  ```bash
  python scripts/publish_checkpoint.py \
    --source /content/companion-runs/pilot-03/checkpoint-1500 \
    --destination /content/drive/MyDrive/companion-distillation/runs/pilot-03 \
    --keep 1
  ```

  Скрипт сверяет размер каждого скопированного файла, обновляет
  `last_checkpoint.json` и только после этого удаляет старые `checkpoint-*` в
  назначении. При ошибке копирования старые точки остаются на месте.
- Бесплатный Colab отключает среду при исчерпании вычислительных единиц, и весь
  `/content` пропадает. Длинный run нельзя держать только на локальном диске:
  публикуйте промежуточный checkpoint в Drive каждые 200-300 шагов. `--keep 1`
  оставляет в Drive только последнюю точку, поэтому 11 ГБ свободного места хватает
  с запасом.

## Troubleshooting

`ModuleNotFoundError: No module named 'companion'` в subprocess означает, что script
получил `/content/companion/scripts` вместо корня репозитория. В актуальном notebook
`run_command` передаёт `PYTHONPATH=REPO_DIR`. В старой уже загруженной версии можно
один раз выполнить `os.environ['PYTHONPATH'] = str(REPO_DIR)`, не пересоздавая веса.

Если probe показывает один `min_free_disk_gib`, а gate другой, в старом notebook
изменён не тот YAML. В актуальном notebook override применяется к `paths['config']`;
этот путь печатается перед dry-run. Не редактируйте сохранённый probe вручную:
после смены settings нужен новый optimizer probe.

## Проверка результата

`validation_loss` — диагностика, не признак полезного поведения. После checkpoint:

```powershell
python scripts/evaluate_student.py --student CHECKPOINT `
  --processor data/students/empty-qwen3vl-pilot/processor `
  --data data/distillation/pilot-smoke --output data/distillation/test-report.json
```

Evaluator начинает каждый held-out episode с reset, использует только сгенерированную
студентом историю и засчитывает только физическую цель. Для настоящего pilot нужны
новые seeds/templates, достаточный test split и отдельный native RGB benchmark.
Переход в живой Dialogue запрещён: сначала offline evaluation, shadow/canary и
rollback. Случайная или прошедшая один smoke-step модель не считается компаньоном.
