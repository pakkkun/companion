# Обученный appraisal

Слой заменяет ручные keyword-правила оценки события. На вход — реплика человека,
на выходе — метка эмоции, значимость и уверенность. Если слой не уверен, он
молчит, и решение уходит дальше: в fast path и, при необходимости, в LLM.

## Из чего состоит

- `companion/cognition/dataset.py` — сбор примеров из
  `machine_observations(kind='appraisal')`, старых `kind='emotion'` и JSONL;
- `companion/cognition/learned.py` — энкодер и обученная голова;
- `companion/cognition/train.py` — обучение на CPU;
- `companion cognition-train` — CLI.

Каждый ход диалога пишет appraisal в `machine_observations(kind='appraisal')`:
текст, метка, значимость, повод и источник (`learned | fast | model | heuristic`).
Это и есть основной источник будущих данных: чем дольше живёт сервис, тем больше
реальных формулировок.

## Энкодеры

- `hashing:4096` — по умолчанию. Слова, word bigrams и char n-граммы хешируются
  в вектор. Ничего не скачивается, работает офлайн, занимает десятки миллисекунд.
- `cointegrated/rubert-tiny2` — маленький трансформер (~120 МБ). Даёт более
  глубокое понимание, но требует загрузки с Hugging Face и больше памяти.
  Если модель уже лежит в кеше, её можно указать в `config.yaml`.

Артефакт хранит имя энкодера, поэтому после обучения переключать конфиг не нужно.

## Обучение

```bash
# корпус из data/cognition/*.jsonl + история сервиса
python -m companion cognition-train

# только конкретные файлы
python -m companion cognition-train --data data/cognition/appraisal_corpus.jsonl

# больше эпох и другой порог доверия
python -m companion cognition-train --epochs 120 --trusted-precision 0.75
```

Результат:

- `data/cognition/appraiser.pt` — голова;
- `data/cognition/appraiser.metrics.json` — accuracy, macro-F1, MAE значимости,
  precision/recall по меткам и список доверенных меток.

## Доверенные метки

На проверочной части считается precision каждой метки. В артефакт попадают
только метки, у которых достаточно примеров и precision выше порога. На живых
репликах слой отвечает только по ним. Это защита от уверенных, но неверных
ответов: лучше отдать событие fast path или LLM, чем сдвинуть состояние не туда.

## Корпус

`scripts/local-llm/build_appraisal_corpus.py` генерирует примеры локальной
моделью через llama.cpp. Скрипт не фильтрует содержание: грубые, пошлые и
жестокие реплики нужны, иначе классификатор выучит только вежливый русский.

```bash
python scripts/local-llm/build_appraisal_corpus.py \
    --model qwen35-4b-antislop --per-label 40
```

## Честное ограничение

На примерно 1,2 тыс. примеров и 22 метках слой уверенно закрывает лишь несколько
меток. Это не замена LLM и не «понимание» в человеческом смысле, а обучаемая
замена keyword-слоя. Качество растёт двумя путями: больше реальных appraisal-логов
и более сильный энкодер, когда его можно загрузить.
