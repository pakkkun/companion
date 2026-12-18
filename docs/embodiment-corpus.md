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
