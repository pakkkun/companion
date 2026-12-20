# Проверяемый RU/EN corpus для pilot

Дата: 18 декабря 2026. Статус: первая серия генерации запущена, обучение не
запускалось.

## Curriculum v2

Каждый эпизод имеет отдельный seed, повёрнутые вокруг тела объекты, разные
расстояния и один из пяти физических goals:

- energy_transfer;
- inspect;
- lift;
- lift→drop;
- lift→throw.

RU и EN чередуются так, чтобы каждый goal встречался на обоих языках. Train,
validation и test используют разные seed ranges и task IDs. Teacher видит только
Observation и локализованную цель, не hidden properties. Свободные рассуждения не
сохраняются.

`goal_succeeded` принимает только физические events: energy_transferred, inspected,
lifted, dropped, thrown либо измеренный energy_gain. Drop/throw требуют реального
предварительного lift. Неуспешная команда остаётся в benchmark, но не становится
обучающим target.

## Возобновление и rate budget

```powershell
python scripts/generate_teacher_corpus.py --split train --offset 0 --count 24 `
  --concurrency 4 --model llm-vl --out data/distillation/corpus/train
```

Каждый завершённый результат атомарно сохраняется как отдельный JSON. Повтор той же
команды пропускает существующие task IDs без нового API-запроса. Новые попытки
требуют нового offset. Concurrency ограничивается явно; latency, malformed output и
timeouts остаются в результатах, а не скрываются fallback внутри измерения.

Первая серия: 24 попытки, по 8 train/validation/test, Nemotron VL, concurrency 4.
Фактический результат: 16/24 verified, mean latency 77.25 s. По goals:
energy_transfer 2/6, inspect 5/6, lift 4/6, drop 2/3, throw 3/3. Два malformed
JSON остались benchmark failures. Это слишком мало для вывода о RU/EN разрыве.

Replay сначала остановил все curriculum rows: отсутствовала world recipe provenance.
Теперь TeacherTask/Result хранят world_recipe. Legacy v2 rows принимаются только при
точном совпадении regenerated initial Observation, затем повторяются все transitions.
После исправления 16 trajectories и 42 accepted targets прошли без rejected:
16 train/15 validation/11 test, episodes 6/6/4, 21 RU + 21 EN. Dataset SHA256
`dfb5fa9f4d10bfcee732e34838e664ac16724c88c432cf9e263c753ab2c4b1ea`.

Energy 2/6 показывает перекос curriculum, поэтому длинная генерация v2 не запускается.
Следующий v3 сделает ресурс видимым в начальном FOV, не раскрывая edibility. V2 и его
replay останутся неизменными.

## Curriculum v3 и retry

V3 — новая recipe `simple-3d-curriculum-v3-visible-resource`, не версия студента и не
начало обучения. entity-a виден после reset, но Observation не содержит edible.
Первая серия дала 20/24 success за 43.43 s mean (V2: 16/24, 77.25 s). Lift/drop/
throw — 100%; energy 3/6, оставшиеся failures были malformed JSON. RU и EN по 10/12.

Добавлен однократный `--retry-failed`: исходная ошибка не перезаписывается, retry
получает новый task/episode ID и повторяется не более одного раза. Retry добавил два
verified energy/inspect. Итог после replay: **22 trajectories, 52 accepted targets**,
7 train/7 validation/8 test trajectories, RU/EN баланс сохранён. Dataset SHA256
`ca725e7e437535065aa999d8b41fd6ba80d544233d1d857128c8e585a503aa63`.
Это доказывает лучший throughput curriculum, но не достаточный размер corpus.

### Расширенная V3-серия и retry

Дополнительно запущены 96 train-, 16 validation- и 16 test-эпизодов, затем один
retry для failed. Итог после физического replay: **150 verified trajectories,
377 examples** (train 103/260, validation 23/57, test 24/60), 15 skipped_unverified,
duplicates 0. RU 189 / EN 188; objectives: energy_transfer 37, inspect 32, lift 36,
drop 32, throw 28. Retry добавил 8 train и 1 validation success, не перезаписав
исходные ошибки. Dataset SHA256
`97d1dafb462fdd3c26be5691d92f2fcaca4bc9edf0c4f1c9fb441598f2f4f5f1`.

`data_gate_passed=true`, но `training_start_allowed=false`: до минимального
train-gate (1000 эпизодов) ещё далеко, нужны стратифицированный аудит и
optimizer-inclusive probe на representative context.

Все examples этого corpus текстовые: native_vision_evaluated=false. Для RGB добавлены
отдельные renderer и benchmark (ниже), но image memory probe на реальном кадре и
обучение зрения ещё не запускались.

## RGB vision gate

`companion/embodiment/vision.py`: детерминированная egocentric RGB-камера для
SimpleWorld (перспектива, отсечение near plane, painter's occlusion). В кадр попадают
только пиксели: без entity_id, подписей signature и hidden properties. Ground-truth
bbox считается по маске видимых пикселей после occlusion и остаётся evaluator-only.

`companion/embodiment/vision_benchmark.py`: два независимых RGB-gate.

**Pointing** (`--task pointing`): найти объект по цвету/форме и вернуть 2D bbox.
Новые seed (3M/4M/5M, вне teacher ranges), RU/EN промпты вида «найди бирюзовую
призму», JSON `{"bbox":[x0,y0,x1,y1]}`. Есть разбор ответа, IoU и агрегация
accuracy/parse_failures. Видимый цвет и внешний вид не связаны с signature.

**Spatial** (`--task spatial`): прочитать 3D-раскладку сцены — различить передний,
средний и задний план, сопоставить объекты относительно друг друга и упорядочить от
ближнего к дальнему. Генератор `randomized-egocentric-spatial-v1` ставит 3–5 объектов
на пол в три диапазона расстояний (`front` 1.5–2.2 м, `middle` 2.6–3.3 м, `back`
3.8–4.6 м; случайные ракурс, позиции, формы, размеры и цвета), гарантирует видимость
всех трёх планов и даёт новые seed 10M/11M/12M. Ответ-цель:
`{"objects":[{"bbox":[x0,y0,x1,y1],"layer":"front|middle|back"}]}` от ближнего к
дальнему. Ground truth (bbox, layer, distance_m, dimensions_m) — только evaluator.
Evaluator считает detection_recall, layer_accuracy, pairwise_depth_accuracy по парам с
разницей глубины ≥0.3 м и scene_accuracy. В промпте нет entity_id, скрытых свойств и
расстояний.

```powershell
python scripts/build_vision_benchmark.py --task spatial --train 8 --validation 4 `
  --test 4 --out data/vision/spatial
```

Renderer также отдаёт evaluator-only `dimensions_m` и `volume_m3` в метаданных цели
(геометрия для spatial-проверок и будущих volumetric-задач, не часть промпта). Оба
бенчмарка не являются обучением и не меняют `native_vision_evaluated=false` до
реального прогона.

## Стратифицированный аудит и одобрение

`scripts/audit_corpus.py` проверяет SHA256 JSONL/manifest, provenance-флаги, отсутствие
rejected, целостность каждой строки, скрытые свойства (они допустимы только в
`inspected/properties_observed` event), изоляцию эпизодов, holdout-списки, языки и
recipes. Затем детерминированно (seed 20261218) выбирает sample по стратам
split × language × objective.

```powershell
python scripts/audit_corpus.py --dataset data/distillation/real-pilot-v3 `
  --sample-per-stratum 1 --out data/distillation/real-pilot-v3/audit-report.json
```

Текущий V3: `ok=true`, 377 examples / 150 episodes, 30 страт, 30 примеров в sample;
SHA256 отчёта `d5bbdbfa0121249bce52a0a3c980f633d4e081cae6d7030136e0a845127b5104`.
Аудит сам ничего не разрешает. После ручного просмотра sample:

```powershell
python scripts/approve_corpus.py --dataset data/distillation/real-pilot-v3 `
  --audit data/distillation/real-pilot-v3/audit-report.json `
  --reviewer "owner" --confirm
```

Без `--confirm`, при изменении manifest/JSONL или несовпадении sample approval
отклоняется. Одобрение выставляет `training_start_allowed=true` только для data gate;
resource/pilot gates и минимальные размеры split по-прежнему проверяются отдельно.

## Сборка и data gate

```powershell
python scripts/build_corpus_dataset.py `
  --train data/distillation/corpus/train `
  --validation data/distillation/corpus/validation `
  --test data/distillation/corpus/test `
  --report data/distillation/corpus/combined-report.json `
  --out data/distillation/real-pilot
```

Все successful trajectories заново исполняются. Dataset сохраняет language в каждом
example, canonical action targets, masked context, SHA256 и episode-disjoint splits.
Manifest включает attempts/verified, objectives, languages и rejects. Даже после
физического data gate `training_start_allowed=false`: нужны достаточные split sizes,
стратифицированный аудит и optimizer-inclusive memory probe.

## Квантование действий (corpus-v3-quantized)

Evaluation pilot-03 показала, что главная форматная проблема — float'ы полной
точности: LLM-учитель копирует из наблюдений 16-значные дроби, студент учится
воспроизводить этот мусор (`0.0.0`, пропущенные ключи, double decimal points).
Решение: `ACTION_DECIMALS = 2` в `teacher.py` — `parse_action` квантует direction
и amount на входе, поэтому вся новая LLM-генерация сразу пишет чистые действия
(два знака на масштабе мира ~2 единицы ≈ 1 см, физике достаточно).

Существующий корпус ре-симулируется без LLM-запросов:
`scripts/resimulate_teacher_corpus.py` сохраняет решения teacher'а (глагол,
сущность, направление) и пересчитывает физику с квантованными действиями —
отчёт остаётся честным: каждый transition это ровно то, что мир произвёл из
записанных действий, а не округлённая копия чужого результата.

```powershell
python scripts/resimulate_teacher_corpus.py --src data/distillation/corpus-v3 `
  --dst data/distillation/corpus-v3-quantized
python scripts/build_corpus_dataset.py `
  --train data/distillation/corpus-v3-quantized/train `
  --validation data/distillation/corpus-v3-quantized/validation `
  --test data/distillation/corpus-v3-quantized/test `
  --report data/distillation/corpus-v3-quantized-report.json `
  --out data/distillation/dataset-v3-quantized
```

Итог ре-симуляции: 1085/1085 успешных эпизодов перезапускены, цель потеряна у
0, ошибок 0. Dataset `dataset-v3-quantized`: 2733 examples / 1085 episodes
(train 1038, validation 23, test 24), SHA256
`1b43cc6916d9c0348fd29c334c898ad8f95e3b1bf22f286b2f85ce888a943c70`.
Аудит `ok=true` (18 структурных проверок), одобрен с `reviewer=owner`.

## Компактный формат действий (action_format=compact)

JSON-обёртка (`{"amount":...,"direction":{...}}`, ~40 токенов) — оставшаяся
синтаксическая нагрузка для маленькой студент-модели. Компактный формат
представляет то же действие одной строкой: `move dir=1.99,-0.29,0`,
`lift entity=entity-a`. Нулевые значения опускаются, точность та же —
`ACTION_DECIMALS=2`.

Формат выбирается при сборке датасета:
`build_corpus_dataset.py --action-format compact`. Выбранный формат пишется в
манифест датасета (`action_format`), а evaluation и аудит читают его оттуда —
flags в рантайме не нужны. Корпус (эпизоды) формат-агностичен: действия хранятся
структурными объектами, компактный формат меняет только рендер target'ов,
assistant-истории в промптах и разбор ответа модели.

Модуль `action_format.py`: serialize_action / parse_action_text /
repair_action_text и единый источник квантования (teacher.py ре-экспортирует
quantize_vector / quantize_amount / ACTION_DECIMALS).
