# Persona-корпус: отдельный контур для голоса и характера

Дата: 18 декабря 2026. Статус: инфраструктура готова, наполнение не запускалось.

Persona-корпус не является продолжением embodiment-корпуса. В action-корпусе
учитель размечает действия и физический результат в `SimpleWorld`; здесь же
проверяется только происхождение, структура и формат ответа, а смысл реплик
проходит через ручной стратифицированный аудит. Поэтому у контура свой каталог
ситуаций, свой результат-стор, своя роль модели и свой data gate.

## Состав

- `prompts/persona_corpus/scenarios.json` — нейтральные бытовые ситуации RU/EN
  с `category` и списком пауз `gaps`. Каталог фиксируется SHA256; сценарии не
  содержат личных данных и не привязаны к embodiment-задачам.
- `companion/persona/corpus.py` — загрузка каталога и настроек, детерминированные
  `PersonaTask` по split/offset, сообщения (`system` из живого `build_system_prompt`
  + `user` с ситуацией), teacher protocol, атомарный `PersonaResultStore`,
  resume/retry-failed, сборка target-only датасета.
- `companion/persona/audit.py` — fail-closed аудит `manifest.json` и
  `dialogues.jsonl`, стратифицированная выборка `split × language × category`,
  явное одобрение только по `--confirm`.
- `persona_corpus.yaml` — пороги split, лимит длины реплики, параметры вызова и
  имя роли `persona_teacher`. Роль объявлена в `models.yaml` отдельно и не входит
  в fallback-цепочку живого диалога.
- `scripts/generate_persona_corpus.py`, `scripts/build_persona_dataset.py`,
  `scripts/audit_persona_corpus.py`, `scripts/approve_persona_corpus.py`.

## Протокол и защита от загрязнения

1. Каждая задача детерминирована: `train`/`validation`/`test` используют разные
   диапазоны seed и префиксы `task_id`, поэтому split не пересекаются.
2. Системный промпт для задачи совпадает с системным промптом живого диалога.
   В результат пишется `persona_sha256` (характер, инструкции, сцена, примеры) и
   `scenarios_sha256`; после правки характера старый store отвергается, а не
   смешивается с новым.
3. Один ответ учителя — один атомарный JSON. Уже готовые задачи пропускаются,
   `--retry-failed` делает один повтор с `-retry1` и не перезаписывает исходную
   ошибку.
4. Проверка ответа: непустая строка, лимит `max_reply_chars`, отсутствие
   role-маркеров, NUL и специальных токенов. В датасет попадает только `target`
   (`loss: target_only`, `context_loss_masked: true`).
5. `build_persona_dataset.py` всегда пишет `training_start_allowed=false`.
   Ручное одобрение `--confirm` открывает только `persona_audit` и требует
   совпадения `dataset_sha256`, `persona_sha256`, `scenarios_sha256` и `strata`
   с отчётом аудита; остальные gate остаются.
6. Аудит проверяет целостность JSONL и manifest, уникальность `example_id` и
   `task_id`, изоляцию split, совпадение счётчиков, минимальные размеры split и
   даёт sample для ручного просмотра.

## Команды

```powershell
# Генерация (по умолчанию НЕ запускается автоматически; параметры ниже — пример)
python scripts/generate_persona_corpus.py --split train --offset 0 --count 24 `
  --concurrency 4 --out data/persona_corpus/train
python scripts/generate_persona_corpus.py --split train --offset 0 --count 24 `
  --concurrency 4 --retry-failed --out data/persona_corpus/train

# Сборка и аудит
python scripts/build_persona_dataset.py `
  --train data/persona_corpus/train `
  --validation data/persona_corpus/validation `
  --test data/persona_corpus/test `
  --out data/persona_corpus/dataset
python scripts/audit_persona_corpus.py --dataset data/persona_corpus/dataset `
  --sample-per-stratum 1 --out data/persona_corpus/audit-report.json

# Одобрение — только после ручного просмотра sample
python scripts/approve_persona_corpus.py --dataset data/persona_corpus/dataset `
  --audit data/persona_corpus/audit-report.json --reviewer owner --confirm
```

## Границы

- Наполнение корпуса и обучение persona-студента в этот шаг не входят.
- Пороги `persona_corpus.yaml` — стартовые; перед реальным наполнением их нужно
  согласовать с владельцем характера.
- Пайплайн проверяет формат и происхождение, но не заменяет смысловой аудит:
  без ручного просмотра sample датасет не должен считаться одобренным.
