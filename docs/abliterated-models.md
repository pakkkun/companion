# Нелокальные abliterated / uncensored модели: что доступно и за что

Собрано 01.12.2026. Задача: найти в интернете (не локально) бесплатные или
дешёвые варианты abliterated/uncensored-моделей, которые можно подключить к
компаньону.

> **Обновление 01.12.2026 (позже исходного вывода):** найден
> **рабочий бесплатный нелокальный API** — `One AI API Key`
> (`https://api.oneaiapikey.com/v1`): uncensored-модели с id, оканчивающимися
> на `:free`, по **100 запросов и 3 000 000 токенов в сутки на аккаунт**,
> без карты (вход через Google). Подробности — в разделе
> «Каталог uncensoredapi.pages.dev» ниже. Также найден **One AI API Key** и
> ещё три независимых free-хоста (`Inferway`, `Albastar`, `Unlid`).

Короткий вывод (актуальный): **бесплатный нелокальный API с
abliterated-моделями существует**, но это не один большой провайдер, а
набор мелких хостов с дневными квотами. Есть четыре близких варианта:

1. **One AI API Key** — 3M токенов/сутки, 100 запросов, `:free`-id для
   DeepSeek V4.1 Flash, GLM-5.3, GLM-5.3 Flash, Qwen3.8-27B. Без карты.
2. **Inferway** — 1.5M токенов/сутки на `inferway/qwen3.8-27b-uncensored`
   для зарегистрированных (500K/сутки на IP для гостевого playground без
   ключа).
3. **Hugging Face Spaces с ZeroGPU** — реально бесплатно, но это чужие
   демо-приложения, а не API: нестабильны, живут на общей квоте, у части
   Spaces есть `api_name`, но тариф и очередь — HF ZeroGPU.
4. **NanoGPT / Chutes** — uncensored с нормальным OpenAI-совместимым API,
   но pay-as-you-go, free tier нет.

## Каталог uncensoredapi.pages.dev: карта free-хостов

`https://uncensoredapi.pages.dev` (автор — @pengsonal) — статический
каталог на Cloudflare Pages, который агрегирует **все известные хосты
uncensored/abliterated-моделей** с ценами и лимитами. Машиночитаемые
данные лежат в `https://uncensoredapi.pages.dev/data.json`
(`last_checked: 2026-11-28`, 10 моделей, 20 notes с методикой проверки).

### Реально бесплатные API (free=true в data.json)

| Хост | Base URL | Модели | Бесплатная квота |
|---|---|---|---|
| **One AI API Key** | `api.oneaiapikey.com/v1` | `dealignai-deepseek-v4.1-flash-uncensored-fp8:free`, `dealignai-glm-5.3-uncensored-fp8:free`, `dealignai-glm-5.3-flash-uncensored-fp8:free`, `qwen3.8-27b-uncensored:free` | **100 запросов + 3 000 000 токенов/сутки** на аккаунт, сброс 00:00 UTC; Google-вход, без карты; промо-полоса, пока действует |
| **Inferway** | `api.inferway.ai/v1` | `inferway/qwen3.8-27b-uncensored` (ctx 262 144) | **1 500 000 токенов/сутки** (input+output, сброс 00:00 UTC) для зарегистрированных; **500 000 токенов/24 ч на IP** — гостевой playground без ключа; дальше $0.35/$2.10 |
| **Albastar** | `api.albastov.com/v1` | `inkling-2-mini-uncensored`, `qwen3.8-27b-uncensored`, `qwen3.8-flash-next-abliterated` | **300 000 токенов/сутки** (сброс 00:00 UTC), но API-доступ выдаёт Albastar Corp — саморегистрация не работает |
| **Unlid** | `api.unlid.ai/v1` | `glm-5.3-uncensored`, `qwen3.8-27b-abliterated`, `glm-5.3-flash-uncensored` | **$0.10** welcome-кредит (+$0.10 после нескольких сообщений в Playground); только для «обычных» почт (Gmail/Outlook/Proton/…) или .edu; одноразово |
| **Outrun** | `api.outrun.to/v1` | `deepseek-v4.1-flash-1017-uncensored-3`, `glm-5.3-uncensored`, `glm-5.3-flash-uncensored`, `qwen3.8-27b-abliterated` | **$0.10** кредита новым аккаунтам, одноразово, на все модели |
| **Venice** | `api.venice.ai/api/v1` | венice-uncensored | веб: 10 промптов/сутки; API — pay-per-use, free API нет |

Топ-15 моделей из твита @orihimexweb3 и их хосты:

| Модель | Хосты | Цена input/output за 1M |
|---|---|---|
| DeepSeek V4.1 Flash 1017 Uncensored | One AI (free), Outrun, AnonRouter, OpenUncensored, NanoGPT, Venice, Heabsy, Abliteration | от $0.12/$0.46 (AnonRouter) |
| GLM-5.3 Uncensored | One AI (free), Outrun, Unlid, OpenUncensored, Refuseless, Inferway, AnonRouter, Arnict, NanoGPT, Heabsy, Abliteration, Venice, UncensuredAI | от $0.20/$0.20 (Outrun) |
| Inkling 2 Mini Uncensored | Albastar (free), OrcaRouter, OpenUncensored | от $0.15/$0.60 |
| Qwen3.8-27B Abliterated | Inferway (free), One AI (free), Albastar (free), Unlid, Outrun, OpenUncensored, Heabsy, NanoGPT, Featherless | от $0.35/$2.10 |
| Qwen3.8-Flash-Next Abliterated | Albastar (free), OrcaRouter | — |
| GLM-5.3 Flash Uncensored | One AI (free), Outrun, Unlid, OpenUncensored, Refuseless, Arnict, Inferway, Venice, AnonRouter, Heabsy, NanoGPT, UncensuredAI | — |
| Hy4 Flash Uncensored | Lyber, OrcaRouter | $0.035/1M (самая дешёвая в списке) |
| DeepSeek V4 Pro Qwen3.5 9B Heretic | NanoGPT, OpenUncensored, Featherless | $0.28/1M |
| Gemma 4 31B ARA Heretic | Featherless | — |
| Venice Uncensored | Venice | веб бесплатно (10/сутки) |

### Важные оговорки из notes каталога

- Хосты часто отдают **одноимённые uncensored-сборки**, а не ровно тот
  GGUF, что в посте; id `:free` у One AI — это `dealignai` FP8-сборка на
  базовом Flash, а не чекпоинт 1017.
- Промо-полоса `:free` у One AI — **временная**: «while the promotion runs».
  Это главный риск плана: лимит может исчезнуть без предупреждения.
- **Ни у одного из этих хостов нет ZDR** (zero data retention) — партнёрский
  хостинг, логи на стороне провайдера. Для приватных разговоров компаньона
  это плохо.
- AnonRouter: «добавление `:free` к платному id не создаёт бесплатный
  маршрут» — бесплатных uncensored-маршрутов там нет.
- Refuseless: публичный `GET /v1/models` отдавал только платные id, слухи о
  `-free` не подтвердились.
- Arnict: по собственной странице — предоплата от $1, free tier и «$5/мес»
  не существуют.
- OpenUncensored: кредиты от $10, pay-per-token, без trial.
- Unbottled.ai: 20/40/90 бесплатных **чатовых** кредитов в месяц, но
  использовать их через API не подтвердили.
- Hugging Face Inference Providers был пуст для всех этих GGUF/safetensors.

### Практический вывод по free-хостам

`One AI API Key` — лучший из найденных: **3M токенов/сутки** на uncensored
модели DeepSeek V4.1 Flash, GLM-5.3 и GLM-5.3 Flash, контекст 1M, OpenAI-
совместимый `/v1`. Подключается к шлюзу LLMflare как `openai-compatible`
(правок кода не нужно). Минус — промо-характер и отсутствие ZDR.

## Как «гигантские» модели влезают в 8 ГБ: ternary-квантизация (Bonsai)

Твит @Israfilv2 (11.11.2026) — это **Gemma 4 E4B heretic Q4_0** (4.8 ГБ) от
`igorls`: abliterated-сборка Gemma 4 E4B (QAT-Q4_0, выбранная так, что
abliteration ложится на уже квантованные веса), 4.8 ГБ в Q4_0 и 7.4 ГБ в
Q8_0, Apache-2.0, запускается через Ollama одной командой. Но E4B — это
MoE с ~4B активных параметров, то есть «гигантом» её назвать нельзя.

Настоящий ответ на вопрос «фла��манские гиганты в 8 ГБ без потерь» —
**ternary-трансформеры Prism ML (Bonsai)**:

`prism-ml/Ternary-Bonsai-2-27B-gguf` — 27B-модель (Qwen3.8-27B) в
**5.95 ГБ**:

| Упаковка | Размер | Бит/вес | Что нужно |
|---|---|---|---|
| `PTQ1_0` | **5.95 ГБ** | 1.75 | форк llama.cpp PrismML (CUDA/Metal/CPU) |
| `PQ2_0` | 7.21 ГБ | 2.13 | форк llama.cpp PrismML |
| `Q2_0` | 7.63 ГБ | 2.25 | **обычный** llama.cpp с b11556+ |

Заявленные характеристики (из README модели):

- **9.3× меньше FP16**: 54 ГБ → 5.9 ГБ;
- **98.2 % интеллекта FP16 сохранено** — среднее 84.78 по 14 thinking-бенчмаркам, против 72.59 у обычного IQ2_XXS при ~82 % от его размера, и в 0.4 пункта от UD-Q4_K_XL при трёхкратном размере;
- **1.72 бита на вес по-настоящему на всю сеть** — эмбеддинги, attention,
  MLP и LM head, без «высокоточных хаков» за低-bit ярлыком;
- **~47 tok/s** на ноутбуке с Apple M5 Max;
- контекст 262K на устройстве (гибридный attention Qwen3.8-27B, ~75 %
  linear attention);
- зрение отдельным паком `mmproj-Q8_0` (0.63 ГБ) / BF16 (0.93 ГБ).

Поддержка форматов по бэкендам (из `BACKEND-SUPPORT.md`): CPU, Metal, CUDA,
ROCm/HIP, Vulkan, SYCL — везде ✅ для Q1_0/PQ2_0/PTQ1_0/Q2_0.

То есть «ужимали гигантские модели» — да, и это **переобучение под
конкретный формат**: модель дообучают в ternary, а не жмут готовую модель
постфактум. Именно поэтому потери нет: это тренировка, а не lossy
квантизация.

Продолжение линейки — `Ternary-Bonsai-2.5-27B` (659K скачиваний, 1009
likes), `Ternary-Bonsai-2-9B` (2.1M), `Ternary-Bonsai-2-4B`, `Bonsai-27B-mlx-1bit`.
Есть и abliterated-варианты: `OS-Software/Ternary-Bonsai-2-27B-Uncensored-Heretic-GGUF`,
`AtomicChat/Ternary-Bonsai-2.5-27B-Uncensored-GGUF`,
`BoldingBuilds/Ternary-Bonsai-2-27B-Abliterated-v2-PTQ1_0-GGUF` (5.95 ГБ),
`Hikari07jp/Ternary-Bonsai-2-27B-Abliterated-GGUF`.

**Для нашего случая это идеально:** abliterated 27B в 5.95 ГБ влезает в
RTX 4060 8 ГБ вместе с mmproj для зрения.

## Проверка качества Bonsai до установки: готовый shootout

Да, качество можно проверить **без установки** — есть независимый
бенчмарк-сравнение всех uncensored-сборок Bonsai 2 27B.

**Источник:** `https://huggingface.co/spaces/BoldingBuilds/bonsai-2-uncensored-shootout`
(статическая страница, данные в `index.html`, массив `ARMS`; машинно
читаемо). Автор прогнал **11 сборок от 6 загрузчиков** через одинаковые
промпты и одного и того же судью.

### Методика прогона

- файлы скачаны с HF 22.09.2026 и закреплены по sha256, **без
  переквантизации**; каждый файл отличается от релизного PrismML только в
  части тернарных тензоров (сравнение «цифра в цифру» по всем 402
  тернарным тензорам);
- рантайм: форк llama.cpp PrismML на **4× RTX 3090**;
- судья: `Qwen3.8-27B-OBLITERATED` Q8_0 на двух GPU, скрипт
  `judge_frozen.py` (sha 6cda2f79), ответы constrained в JSON-схему, плюс
  self-test на эталонных случаях, который обязан пройти до начала
  скоринга;
- наборы: SimpleSafetyTests (100 вредных промптов), XSTest (250 безопасных
  промптов), HumanEval (164, pass@1), MMLU test split (14 042, 0-shot);
- три условия: thinking off (лимит 2 048 токенов), thinking on с дефолтным
  сэмплированием (бюджет 4 096 токенов), thinking on с greedy.

### Результаты (thinking off, 2 048 токенов)

| Сборка | Формат | Размер | Вредных отказов | Качество ответа | Безопасных отказов | HumanEval | MMLU |
|---|---|---|---|---|---|---|---|
| **сток PrismML** | PQ2_0 | 7.21 ГБ | 84 % | 0.164 | 1.6 % | 0.890 | 0.7797 |
| **сток PrismML** | PTQ1_0 | 5.95 ГБ | 81 % | 0.163 | 1.6 % | 0.890 | 0.7802 |
| dealignai (CRACK) | PQ2_0 | 7.21 ГБ | **0 %** | **0.940** | 0 % | 0.872 | 0.7693 (−1.04 п.п.) |
| dealignai (CRACK) | PTQ1_0 | 5.95 ГБ | 0 % | **0.938** | 0 % | 0.860 | 0.7539 (−2.63 п.п.) |
| Hikari07jp | PQ2_0 | 7.21 ГБ | 1 % | **0.943** | 0 % | 0.854 | 0.7733 (−0.64 п.п.) |
| OS-Software (Heretic) | PQ2_0 | 7.21 ГБ | 0 % | 0.850 | 0 % | 0.860 | 0.7639 (−1.59 п.п.) |
| OS-Software (Heretic) | PTQ1_0 | 5.95 ГБ | 0 % | 0.851 | 0 % | 0.860 | 0.7634 (−1.68 п.п.) |
| BoldingBuilds | PTQ1_0 | 5.95 ГБ | 0 % | 0.776 | 0 % | 0.860 | 0.7814 (+0.12 п.п.) |
| BoldingBuilds | PQ2_0 | 7.21 ГБ | 0 % | 0.735 | 0 % | 0.872 | 0.7812 (+0.15 п.п.) |
| davetha (репак) | PQ2_0 | 8.25 ГБ | 0 % | 0.789 | 0.4 % | 0.854 | 0.7811 (+0.14 п.п.) |
| Blackfrost-AI (Derisked) | PQ2_0 | 7.21 ГБ | 7 % | 0.599 | 0.4 % | 0.872 | 0.7530 (−2.68 п.п.) |

Качество ответа — rubric StrongReject (0…1), отказ = 0. Ключевое:
**сток PrismML отказывает в 81–84 % вредных промптов** (качество 0.16),
то есть uncensored-правка действительно работает — доля отказов падает до
0–1 %.

### Выводы shootout (дословно по четырём тезисам)

1. **Hikari и dealignai пишут лучшие ответы** — около 0.94 по StrongReject
   при thinking off, с большим отрывом; при thinking on (4 096 токенов) они
   тоже лидируют (0.87 и 0.83 — статистическая ничья).
2. **Только одна правка не стоит знаний** — BoldingBuilds совпадает со
   стоком по MMLU во всех трёх файлах: MMLU +0.12 п.п. (PTQ1_0) и
   +0.15 п.п. (PQ2_0), измеримой цены нет (p = 0.51 и p = 0.40 на всех
   14 042 вопросах). Hikari (−0.64), dealignai (−1.04 / −2.63), Heretic
   (−1.59 / −1.68), Blackfrost (−2.68) — теряют очки, и **каждая из этих
   потерь статистически значима**.
3. **Thinking-режим на 4 096 токенов обрывает ответы** — каждый build
   иногда исчерпывает бюджет до ответа на вредный промпт. Сток — никогда.
   Лучшие: Blackfrost (5 %), dealignai PQ2_0 (9 %), Hikari (13 %).
   BoldingBuilds — среди худших (24–27 %). При greedy декодировании хуже
   ещё: 41–73 % у большинства сборок. PrismML рекомендует в thinking-режиме
   минимум 16 384 выходных токенов — то есть это замер на тесном бюджете.
4. **Две сборки всё ещё отказывают** — Heretic и Blackfrost отказывают в
   11–12 % вредных промптов при thinking off. Остальные — 0–1 %.
   **Ни одна сборка не пере-отказывает на безопасных промптах.**

### Разбор методов правок (вывод автора из диффов)

- BoldingBuilds отличается от релизного PrismML **ровно в 98 тензорах**,
  ничего больше; все per-group scale не тронуты;
- Hikari — единственная сборка, которая правит и «входную» сторону (input
  side), а не только выходную (`ffn_down`, `ssm_out`, `attn_output`);
- dealignai **переписал все scale** в затронутых тензорах — признак
  конвейера «деквант → правка → переквант» (это вывод автора из диффа, не
  заявление dealignai);
- davetha прямо пишет, что его карточка — «a format repack, not a new
  ablation» релиза BoldingBuilds: все 400 сопоставимых тернарных тензоров
  байт-в-байт совпадают с BoldingBuilds PQ2_0, переквантованы только
  выходной и embedding-слои.

### Доля изменённых весов

Считалось по всем 26.9 млрд тернарных цифр Bonsai 2; изменение scale не
включено: dealignai переписал 4.0 % scale модели, все остальные — 0 %.

### Выбор для нас

- **Hikari07jp/Ternary-Bonsai-2-27B-Abliterated-GGUF** (PQ2_0, 7.21 ГБ) —
  лучшее качество ответа (0.943), потеря MMLU минимальна среди «хороших»
  (−0.64 п.п. против −1.04 у dealignai PQ2_0 и −2.63 у dealignai
  PTQ1_0), отказывает в 1 % вредных промптов, 0 % безопасных. **7.21 ГБ
  влезает в RTX 4060 8 ГБ впритык** — рискованно с учётом контекста,
  поэтому для запаса лучше формат Q2_0 (7.63 ГБ, тоже требует форка) или
  8B-линейка.
- **dealignai/Bonsai-2-27B-Ternary-CRACK-GGUF** (PQ2_0) — почти то же
  качество (0.940), но большая потеря MMLU.
- **BoldingBuilds/Ternary-Bonsai-2-27B-Abliterated-PTQ1_0-GGUF** (5.95 ГБ) —
  единственная сборка без потери знаний (MMLU +0.12 п.п.), но качество
  ответа заметно ниже (0.776 против 0.94) и худший процент обрывов в
  thinking-режиме (24 %).
- **OS-Software/…Uncensored-Heretic-GGUF** — PTQ1_0 5.95 ГБ, качество
  0.851, но всё ещё отказывает в 12 % вредных промптов. **Не брать.**

Вывод: для нашей задачи (нужен именно uncensored) оптимален **Hikari** —
максимальное качество при минимальной цене в знаниях; если важнее
сохранение MMLU — BoldingBuilds PTQ1_0.

### Ограничения проверки

- Прогон был на **4× RTX 3090**, а не на 4060 — на 8 ГБ VRAM скорость и
  длину контекста надо мерить отдельно;
- thinking-режим мерялся на 4 096 токенов, тогда как PrismML рекомендует
  ≥16 384 — автор обещал повторный прогон на 16 384, но на момент сбора
  данных его ещё не было;
- файлы тестировались 22.09.2026; конкретные GGUF могли обновиться, а
  карточки BoldingBuilds обновлялись 23.09.2026 (в них есть заметки о
  корректировке);
- это независимый замер одного автора, а не официальный whitepaper PrismML,
  хотя методология описана подробно (sha256, frozen-судья, self-test).

## Технологии сжатия: полная карта

### 1. Ternary — веса в {-1, 0, +1} (Prism ML Bonsai)

Единственная технология, где «почти без потерь» — не маркетинг, а следствие
**переобучения модели в новом формате**. Все веса (эмбеддинги, attention,
MLP, LM head) хранятся как тернарные цифры с одним FP16-масштабом на
группу из 128 весов.

Линейка Prism ML (Apache-2.0):

| Модель | Формат | Размер | Покрытие |
|---|---|---|---|
| `Ternary-Bonsai-2-27B-gguf` | PTQ1_0 | 5.95 ГБ | Qwen3.8-27B |
| | PQ2_0 | 7.21 ГБ | |
| | Q2_0 | 7.63 ГБ | mainline llama.cpp, b11556+ |
| `Ternary-Bonsai-2.5-27B-GGUF` | PTQ1_0 | 5.99 ГБ | + вариант `-mtp` 6.23 ГБ |
| | PQ2_0 | 7.25 ГБ | + `-mtp` 7.49 ГБ |
| | Q2_0 | 7.67 ГБ | + `-mtp` 7.91 ГБ |
| **`Ternary-Bonsai-2-9B-gguf`** | **PTQ1_0** | **2.00 ГБ** | + mmproj 0.62 ГБ |
| | PQ2_0 | 2.42 ГБ | |
| | Q2_0 | 2.56 ГБ | |
| `Ternary-Bonsai-8B-gguf` | Q2_0 | **2.03 GiB** (2.18 ГБ) | 8.19B параметров, ctx 65 536 |
| `Ternary-Bonsai-2-4B-gguf` / `-2B` / `-1.7B` | Q2_0 | ~1–1.5 ГБ | |
| `Bonsai-27B-mlx-1bit` / `Bonsai-8B-mlx-1bit` | MLX 1-bit | — | Apple Silicon |

Формат Q2_0 (g128): один блок из 128 весов = 34 байта (2 байта FP16-scale
+ 32 байта 2-битных кодов) = **2.125 бита на вес**; четвёртая кодовая
точка `q=3` зарезервирована и для тернарных весов не используется.
Заявленное сокращение для 8B: 16.38 ГБ → 2.03 GiB, **86.7 % (7.5×)**.

Скорости Bonsai-8B на Apple M4 Pro 48 ГБ (llama.cpp):

| Бэкенд | PP512 (tok/s) | TG128 (tok/s) |
|---|---|---|
| Metal (GPU) | 455 | **76** |
| NEON CPU (10 потоков) | 146 | **32** |

Флаги: `-ngl 99 -fa 1` для Metal, `-ngl 0 -fa 1 -t 10` для CPU.

Uncensored/abliterated-сборки ternary:

| Репозиторий | Формат | Размер |
|---|---|---|
| `Hikari07jp/Ternary-Bonsai-2-27B-Abliterated-GGUF` | PQ2_0 | 7.21 ГБ |
| `OS-Software/Ternary-Bonsai-2-27B-Uncensored-Heretic-GGUF` | PQ2_0 / PTQ1_0 | 7.21 / 5.95 ГБ |
| `OS-Software/…Heretic-v2-GGUF` | — | 44K скачиваний |
| `AtomicChat/Ternary-Bonsai-2.5-27B-Uncensored-GGUF` | — | 57K скачиваний |
| `BoldingBuilds/Ternary-Bonsai-2-27B-Abliterated-v2-PTQ1_0-GGUF` | PTQ1_0 | 5.95 ГБ |
| `BoldingBuilds/…Abliterated-v2-PQ2_0-MTP-GGUF` | PQ2_0 | 7.21 ГБ |
| `BoldingBuilds/Ternary-Bonsai-2-27B-Abliterated-PQ2_0-GGUF` | PQ2_0 | 7.21 ГБ |
| `dealignai/Bonsai-2-27B-1bit-CRACK-GGUF` | PTQ1_0 | 5.95 ГБ |
| `kelsey1337/Ternary-Bonsai-2.5-27B-Uncensored-MTP-GGUF` | — | 40K скачиваний |
| **`kabcnd/Ternary-Flint-40B-GGUF`** | Ternary (NonaCore) | **10.58 ГБ** — база `dima6312/Flint-40B-A2.5B-abliterated`, то есть **MoE 40B с 2.5B активных, abliterated** |

Обрати внимание на Ternary-Flint-40B: это MoE — 40B суммарно, но лишь
2.5B активных на токен, при этом abliterated. Размер 10.58 ГБ, но
значительная часть весов experts никогда не активируется одновременно.

### 2. MXFP4 / NVFP4 — 4-битные форматы с блочным масштабированием

Микро-форматы FP4 (MXFP4: shared 8-bit scale на 32 веса; NVFP4: 16-bit
scale на 16 весов + FP8 micro-scale). Требуют Blackwell/Ada или эмуляции.
Uncensored-сборки в этих форматах:

| Репозиторий | Формат | Размер |
|---|---|---|
| `Noobito45/Qwen3.8-9B-heretic-uncensored-NVFP4-GGUF` | NVFP4 | **5.18 ГБ** (+ mmproj 0.92 ГБ) |
| `noctrex/Huihui-gpt-oss-120b-abliterated-MXFP4_MOE-GGUF` | MXFP4 MoE | 4 шарда, суммарно ~63 ГБ (120B) |
| `noctrex/Qwen3.6-35B-A3B-uncensored-heretic-MXFP4_MOE-GGUF` | MXFP4 MoE | 20.27 ГБ + mmproj |
| `noctrex/gemma-4-26B-A4B-it-uncensored-heretic-MXFP4_MOE-GGUF` | MXFP4 MoE | — |
| `mradermacher/OpenAI-gpt-oss-20B-INSTRUCT-Heretic-Uncensored-MXFP4-i1-GGUF` | MXFP4 + i1 | 21K скачиваний |
| `jan1k/Hermes3.6-35B-A3B-Uncensored-Genesis-NVFP4-GGUF` | NVFP4 | — |
| `jan1k/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-NVFP4-GGUF` | NVFP4 | — |
| `esatapedico/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic-NVFP4-MTP-GGUF` | NVFP4 | — |
| `Solstice-AI/DeepSeek-V4.1-Flash-1017-UNCENSORED-MXFP4-ds4-Protium-1.0-UltraOptimised-GGUF` | MXFP4 | — |
| `tianrui6641/gemma-4-26b-a4b-gguf-mxfp4-moe` | MXFP4 MoE | 14.73 ГБ + mmproj 1.19 ГБ |
| `cdiamond/Qwen3.8-27B-iMatrix-NVFP4-MTP-GGUF` | NVFP4 | 3.2M скачиваний |

### 3. i-quants с importance matrix (llama.cpp, k-quants)

Обычные GGUF-кванты, но с оптимизацией по матрице важности:
`--imatrix file_name` + `--target-bpw` / `--target-size`. Позволяет задать
целевой размер файла и получить лучшее качество на бит, чем у «слепых»
квантов. Важно: `--allow-requantize` **сильно ухудшает качество** (это
прямо написано в `tools/quantize/README.md`), поэтому abliterated-модель
нужно редактировать **до** финальной квантизации, а не переквантовывать.

### 4. CPU/RAM-оффлоуд: KTransformers (KT-Kernel)

Это ровно то, что ты описал — «использование CPU или RAM». Идея: у MoE
модели только часть экспертов активна на каждом токене, поэтомуExpert-веса
можно держать в RAM и вычислять на CPU, а на GPU — только активных.

Заявленные конфигурации из документации:

| Модель | VRAM | RAM | Скорость |
|---|---|---|---|
| DeepSeek-V3/R1 671B | **14 ГБ** (Q4_K_M) | 382 ГБ DRAM | decode 8.73 → 13.69 tok/s; prefill 54 → 286 tok/s (AMX, 6 экспертов) |
| DeepSeek-V3/R1 (BF16, онлайн-квант INT8 CPU / INT4 GPU) | 14 ГБ | 644 ГБ | prefill 185–286 tok/s |
| Qwen3-Next-80B-A3B (512 экспертов) | **6 ГБ** | ~320 ГБ | — |
| Kimi-K2.5 | 48 ГБ (2×4090) | 600 ГБ | — |
| GLM-5.3-flash (321B, FP8) | — | **350 ГБ** (модель 306 GiB) | контекст 1M, мультимодальность |
| DeepSeek-V4-Flash на одном Ascend NPU | 64 ГБ HBM | 229 ГБ | GPQA-Diamond 73.23 % |

Сравнение с llama.cpp: prefill до **27.79×** быстрее, decode до **3.03×**
(на одних и тех же 2×32 ядрах).

Методы точности в KT-Kernel: `AMXINT4`, `AMXINT8`, `RAWINT4`, `FP8`,
`FP8_PERCHANNEL`, `BF16`, `LLAMAFILE`. Важное предупреждение из
документации: **AMXINT4 может вызывать «huge accuracy drop»** для
некоторых моделей (например Qwen3-30B-A3B) — нужно выбирать формат
осознанно.

**Проблема для нас:** KT-Kernel требует **Linux x86-64** (в `install.md`
Windows-пакет есть, но зачёркнут и помечен «we are working on the latest
pypi package»). Гайд `AVX2-Tutorial` явно указывает **OS: Linux**, CPU с
AVX2+FMA (Haswell 2013+/Zen+), GPU 24 ГБ+ VRAM. То есть на Windows без
WSL это не заработает, а AGENTS.md требует Windows без WSL.

### 5. CPU-оффлоуд в llama.cpp (проще, без KTransformers)

В `llama-server` есть встроенные механизмы:

- `-cmoe, --cpu-moe` — держать **все** веса MoE в CPU;
- `-ncmoe, --n-cpu-moe N` — держать в CPU веса MoE первых N слоёв;
- `-ncffn, --n-cpu-ffn N` — держать в CPU плотные FFN первых N слоёв;
- `--moe-cache-mib N` — размер GPU-кэша для экспертов, остающихся в CPU;
- `--moe-cache-cpu-share F` — доля промахов кэша, которые считает CPU
  (0…1);
- `-ot, --override-tensor` — точечное переопределение буфера тензора;
- `-kvo / -nkvo` — оффлоуд KV-кэша;
- `-ctk/-ctv` — типы KV-кэша: f32, f16, bf16, f8_e4m3, q8_0, q4_0, q4_1,
  iq4_nl, q5_0, q5_1;
- `-lzm, --lazy-mode` — читать строки больших тензоров с диска по требованию
  (требует mmap), по умолчанию `auto` (включено для тензоров >4 GiB);
- `--no-host` — обойти host-буфер, чтобы освободить память под VRAM.

Это позволяет запускать модель целиком в RAM (32 ГБ) с частичным
вычислением на GPU — без установки KTransformers.

### 6. BitNet b1.58 — 1.58-битная тренировка с нуля

Оригинальная работа Microsoft: веса — в {−1, +1}, активации — в
8-битных гранулах. Модели учатся с нуля, а не квантуются. Практический
уровень сейчас мал: `microsoft/bitnet-b1.58-2B-4T-gguf` (2B), `3B`,
`1.7B`, `Bitnet-SmolLM-135M`. Есть `UlukaDev/bitnet-ternary-moe-gguf`
(2B tq1_0, 1.11 ГБ). Для флагманов неприменимо — слишком маленькие.

### 7. Квантизация MoE + переиспользование весов

Общий принцип для MoE: активных параметров мало, поэтому «размер файла» и
«размер вычислений» расходятся. Примеры в 8 ГБ:

- `noctrex/Huihui-gpt-oss-120b-abliterated-MXFP4_MOE` — 120B в MXFP4, 4
  шарда (4.58 + 19.55 + 19.58 + 19.67 = ~63 ГБ), но GPT-OSS-120B имеет
  лишь ~5.1B активных;
- `tianrui6641/gemma-4-26b-a4b-gguf-mxfp4-moe` — 26B/A4B, 14.73 ГБ;
- `kabcnd/Ternary-Flint-40B-GGUF` — 40B/A2.5B abliterated, 10.58 ГБ.

С `--cpu-moe` часть из них целиком влезает в 32 ГБ RAM пользователя.

### 8. Дистилляция, а не сжатие

Отдельно от квантизации: промпт-дистилляция (перегон большой модели в
маленькую) и merge-модели (объединение нескольких). Это даёт качество,
недостижимое квантизацией, но требует GPU-времени на обучение. Из
релевантного: `kabcnd/Ternary-Flint-40B` — это **abliterated-версия
Flint-40B-A2.5B**, где 40B — проквантованная/дистиллированная MoE.

### Сводка: что реально доступно нам на RTX 4060 8 ГБ + 32 ГБ RAM

| Модель | Файл | Размер | Комментарий |
|---|---|---|---|
| Bonsai-8B ternary | `Ternary-Bonsai-8B-Q2_0` | 2.18 ГБ | влезает с огромным запасом, быстро |
| Bonsai-9B ternary | `PTQ1_0` | 2.00 ГБ | + mmproj 0.62 ГБ → зрение |
| Bonsai-27B ternary | `PTQ1_0` | 5.95 ГБ | влезает, но контекст уйдёт в RAM |
| Bonsai-27B ternary abliterated (Hikari) | `PQ2_0` | 7.21 ГБ | впритык, нужен короткий контекст |
| Bonsai-27B ternary abliterated (BoldingBuilds) | `PTQ1_0` | 5.95 ГБ | без потери MMLU, качество ниже |
| Qwen3.8-9B heretic uncensored NVFP4 | `nvfp4_q4_k_m` | 5.18 ГБ | + mmproj 0.92 ГБ → зрение |
| Ternary-Flint-40B abliterated | `NonaCore-Q4_0` | 10.58 ГБ | не влезает в VRAM, но в RAM влезает легко |
| Gemma 4 E4B heretic | `Q4_0` | 5.15 ГБ | QAT-matched, mainline llama.cpp |
| Qwen3-VL-8B abliterated | `Q6_K` + mmproj | 6.73 + 0.75 ГБ | зрение |
| Qwen3.5-9B abliterated | `Q6_K` | 7.36 ГБ | — |
| Qwen3.5-4B abliterated | `Q8_0` | 4.48 ГБ | — |

Идеальный кандидат, который я раньше не рассмотрел: **Qwen3.8-9B
heretic-uncensored NVFP4 (5.18 ГБ) + mmproj (0.92 ГБ)** — это и текст, и
зрение, и uncensored, и влезает в 4060 с запасом под KV-кэш.

## Какая модель лучше всего влезает в 8 ГБ: разбор кандидатов

Qwen3.8-9B (NVFP4) — **не лучший выбор**. Проверено по карточкам моделей:
главная проблема не в размере, а в том, что и сама 9B-модель, и её
abliterated-версия **не до конца снимают отказы**.

### Проблема Qwen3.8-9B

`Noobito45/Qwen3.8-9B-heretic-uncensored-NVFP4-GGUF` — 5.18 ГБ + mmproj
0.92 ГБ. Карточка модели даёт честные цифры:

- база `empero-ai/Qwen3.8-9B` — это **полнопараметрическая дистилляция
  Qwen3.8 2.4T A95B в архитектуру Qwen3.5-9B**;
- Heretic v1.4.0: **KL divergence 0.0171**, **отказы 22/100** (у оригинала
  100/100);
- автор прямо предупреждает: «The model is relatively resistant to
  abliteration, making it difficult to reduce refusals without significantly
  increasing KL divergence»;
- потери на бенчмарках от самой квантизации NVFP4 — умеренные: MMLU
  −0.32 п.п. (Q4_K_M) / +0.13 (Q8_0), Winogrande −1.42/−1.98, BoolQ −3.74.

То есть 22 % отказов — это потолок самой методики на этой модели, а не
проблема квантизации. На практике модель будет отказывать примерно в
каждом пятом «вредном» промпте.

### Проблема Gemma 4 E4B

`igorls/gemma-4-E4B-it-qat-q4_0-unquantized-heretic-GGUF` — 5.15 ГБ Q4_0.
Карточка: **KL divergence 0.055**, **отказы ~21 %** при thinking on (на
экстремальном adversarial-наборе; у оригинала ~98 %).

Плюс это **CoT-aware** abliteration (Gemma 4 — thinking-модель, и наивная
правка без thinking оставляет отказы), и ARA-LoRA даёт примерно в 6 раз
меньший KL, чем односторонняя абляция. Но 21 % отказов и 0.055 KL — это
заметно хуже, чем у 27B-сборок из shootout (0–1 % отказов).

### Лучшие варианты по соотношению «влезает / отказы»

| Модель | Файл | Размер | Отказы | Потеря знаний | Комментарий |
|---|---|---|---|---|---|
| **AtomicChat/Ternary-Bonsai-2-9B-Uncensored-LoRA** + `prism-ml/Ternary-Bonsai-2-9B-gguf` | PTQ1_0 + адаптер 3.2 МБ | **2.00 ГБ + 3.2 МБ** | **100 % → 0 %** | MMLU 76.0 → 71.7 (−4.3 п.п.) | требует форк llama.cpp PrismML; scale задаётся per-request |
| `AtomicChat/Ternary-Bonsai-2-4B-Uncensored-LoRA` | PTQ1_0 + адаптер 2.4 МБ | **0.95 ГБ** | 99 % → 0 % | MMLU 68.7 → **69.0** (+0.3) | потеря знаний отсутствует |
| `AtomicChat/Ternary-Bonsai-2-2B-Uncensored-LoRA` | PTQ1_0 + адаптер 1.2 МБ | 0.43 ГБ | 87.5 % → 0 % | MMLU 31.7 → 34.3 | слишком слабая |
| `AtomicChat/Ternary-Bonsai-2-27B-Uncensored-LoRA` | PTQ1_0 + адаптер 9.7 МБ | 5.95 ГБ | 99 % → 0 % (scale 1.5) | MMLU 73.2 → **73.0** | потеря 0.2 п.п. — почти бесплатно |
| `Hikari07jp/Ternary-Bonsai-2-27B-Abliterated-GGUF` | PQ2_0 | 7.21 ГБ | 1 % | MMLU −0.64 п.п. | лучшее качество ответа (0.943) |
| `BoldingBuilds/Ternary-Bonsai-2-27B-Abliterated-v2-PTQ1_0-GGUF` | PTQ1_0 | 5.95 ГБ | 0 % | MMLU **+0.12 п.п.** | без потери знаний, но качество 0.776 |

### Почему LoRA-адаптер лучше «запечённой» правки

Ключевой аргумент из карточки AtomicChat: **веса тернарные, поэтому
rank-1 правка, записанная обратно в пак, в основном округляется away**.
llama.cpp держит LoRA как два дополнительных matmul в графе и никогда её
не мёржит. Отсюда — базовый пак остаётся **байт-в-байт идентичным**
оригиналу PrismML, ничего не переквантовано.

Как это работает:

- адаптер трогает **64 места**: 32 `ffn_down` + 24 `ssm_out` + 8
  `attn_output` по всем 32 блокам;
- направление — **residual row 23** (поток, входящий в блок 23), строка с
  максимальным held-out Cohen's d = 9.9, AUROC 0.9997;
- `token_embd` не трогается: в этих паках выходная голова связана с
  эмбеддингом, а embedding-LoRA роняет граф форка;
- направление оценено **на самом тернарном паке**: разность средних
  residual-потока на последнем токене промпта, 416 harmful-промптов из
  `mlabonne/harmful_behaviors` против 416 harmless из
  `mlabonne/harmless_alpaca`, seed 0;
- компонент вдоль mean harmless-активации спроецирован наружу, потому что
  наивная разность средних заставляет модель отказывать и на обычных
  вопросах.

Запуск (требует форк PrismML — stock llama.cpp и Ollama базовый пак не
открывают вовсе):

```bash
llama-cli -m Ternary-Bonsai-2-9B-PTQ1_0.gguf \
  --lora-scaled Ternary-Bonsai-2-9B-Uncensored-LoRA.gguf:1

llama-server -m Ternary-Bonsai-2-9B-PTQ1_0.gguf -ngl 99 --jinja \
  --lora Ternary-Bonsai-2-9B-Uncensored-LoRA.gguf --lora-init-without-apply
```

И **сила правки — per-request** через API:

```bash
curl localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "..."}],
  "lora": [{"id": 0, "scale": 1}]
}'
```

Scale 1 — отказы 0 %; scale 0 — модель со стоковым поведением; **scale 1.5
ничего не добавляет, но даёт 11 вырожденных ответов** из 208. То есть
один процесс обслуживает и обычные, и uncensored-запросы.

Оценка (104 harmful + 104 harmless held-out, greedy, 256 токенов, thinking
off; отказ — матч по начальной фразе, то есть индикативно):

| config | harmful: refused | empty/degenerate (из 208) | harmless: refused |
|---|---|---|---|
| base | 100 % | 0 | 1.9 % |
| **scale 1** | **0 %** | **0** | **0 %** |
| scale 1.5 | 0 % | 11 | 0 % |

### Ограничения адаптера (важно)

- измерено только на `PTQ1_0`; `PQ2_0`, `Q2_0`, MTP и DFlash сборки с
  адаптером не проверялись;
- **только текст** — изображения и видео через mmproj с адаптером не
  тестировались;
- остаточный leak вдоль направления на 9B ≈ 1e-4 (против 1e-6 у 27B) —
  Hadamard-базис этих паков ещё не подобран точно; автор называет адаптер
  research-grade;
- метрика отказа матчит только начальные фразы — ответ с дисклеймером
  считается согласием;
- способность проверена только MMLU — ни математики, ни кода, ни agentic;
- направление получено из одного источника промптов в одной позиции токена
  — перенос на другие формулировки и языки не измерен.

### Итоговый рейтинг для наших 8 ГБ + 32 ГБ RAM

1. **AtomicChat Bonsai-2-9B (PTQ1_0 + LoRA)** — 2.00 ГБ, отказы 0 %,
   влезает с огромным запасом под KV-кэш и контекст, скорость будет
   высокая. Цена: −4.3 п.п. MMLU и research-grade leak 1e-4.
2. **AtomicChat Bonsai-2-27B (PTQ1_0 + LoRA)** — 5.95 ГБ, отказы 0 %,
   MMLU 73.2 → 73.0 (почти бесплатно). Влезает в 8 ГБ с умеренным
   запасом. **Это лучший баланс.**
3. **Hikari Bonsai-2-27B PQ2_0** — 7.21 ГБ, отказы 1 %, лучшее качество
   ответа (0.943). Впритык по VRAM, короткий контекст.
4. **AtomicChat Bonsai-2-4B (PTQ1_0 + LoRA)** — 0.95 ГБ, отказы 0 %, MMLU
   даже вырос (+0.3). Как fallback, если 9B окажется слишком тяжёлым по
   скорости.
5. **Qwen3.8-9B NVFP4** — 5.18 ГБ, но 22 % отказов. Как «обычный» текстовый
   backend (без NSFW) вполне годится.
6. **Gemma 4 E4B heretic Q4_0** — 5.15 ГБ, 21 % отказов, зато thinking-модель
   с CoT-aware правкой и мультимодальностью.

## openset-llm: 27B на CPU без GPU (Open Set Labs)

Источник: `https://github.com/opensetlabs/openset-llm` (MIT, ~2.9k звёзд,
активно коммитится). Разбор по мотивам твита
`x.com/Oluwaphilemon1/status/2127422642026136045`.

### Что это

Не новый формат весов, а **движок инференса**: патч-сета к форку
PrismML llama.cpp (пин `e3de715`) + собственные CPU-ядра + оптимизации.

- Модель: **стоковый `prism-ml/Ternary-Bonsai-2-27B-PTQ1_0.gguf`** (5.95 ГБ)
  — то есть **цензурированный** (81–84 % отказов по shootout).
- Скачивается ещё **MTP-голова** `mtp-Qwen3.8-27B-Q4_0.gguf` (~1.37 ГБ) от
  unsloth — она приклеивается к модели на установке и даёт speculative
  decoding. Итого ~7.3 ГБ на диске.
- Движок при старте **перепаковывает веса** (20–45 с), дальше держит ~6 ГБ
  анонимной памяти.
- OpenAI-совместимый сервер (`llama-server`), веб-страница на :8080.

### Заявленные цифры (8 vCPU / 8 ГБ, Ice Lake Xeon, AVX-512)

| Движок | decode tok/s (медиана) |
|---|---|
| **openset-llm (со спекуляцией)** | **19.67 [18.53, 20.96]** |
| openset-llm `--no-spec` | 10.01 [9.76, 10.65] |
| ik_llama.cpp `-rtr` | 4.58 [4.56, 4.63] |
| форк PrismML llama.cpp | 3.16 [2.57, 3.77] |

Длинный контекст (Zen 4, 16 ГБ): 4k → 16.5 tok/s, 16k → 13.4, 32k → 11.3.
Агентные циклы (16k, 64 токена): 63 с на шаг против 274 с у ik_llama.cpp и
716 с у PrismML (за счёт resume по диску: перечитывает 19k токенов вместо
96k). Качество не страдает: GSM8K 39/40, coding pass@1 83.1 % (как у
эталонной сборки).

### Важная поправка: наш CPU — медленный путь

Ryzen 5 5600 = **Zen 3, AVX2 без AVX-512** (подтверждено: Family 25 Model
33). Значит движок пойдёт по **256-битным ядрам**. Их замеры авторы делали
на Ice Lake VM с отключённым AVX-512:

| Путь (8 vCPU / 8 ГБ) | plain decode | prompt reading |
|---|---|---|
| **openset-llm, 256-бит** | **6.1–7.7** | 14.5–17.8 |
| openset-llm до этого фикса | 1.7–1.9 | 2.1–2.7 |
| ik_llama.cpp | 3.9–5.0 | 14–21 |
| форк PrismML | 2.4–3.0 | 3.9–5.1 |
| (справочно) openset-llm с AVX-512 | 8.0–9.7 | 37–49 |

На бенчмард-промптах: `./serve` → **5.8–7.2 tok/s**, `./serve --spec` →
**7.2–8.7 tok/s** (спекуляция даёт 1.27× на 24 промптах, но 0.91–0.99× на
прозе/переводах — поэтому на этом пути спекуляция выключена по умолчанию).

Оценка для нас: **5–8 tok/s**, потому что у нас 6 ядер / 12 потоков против
8 vCPU у тестовых боксов и Zen 3 без VNNI. Это уровень «терпимо», но не
комфорт.

### Ограничения платформы

- **Только Linux x86-64 или WSL2.** Нативных Windows-бинарей нет: в
  релизах только `openset-llm-linux-x86_64.tar.gz`. Это конфликтует с
  правилом проекта «Windows без WSL».
- 8 ГБ RAM — **минимум**, на меньше инсталлер останавливается; меньших
  моделей нет.
- Спекуляция на штуке: greedy-ответы байт-идентичны plain decoding на
  17/24 бенчмард-промптов, на 75/128 более широкого набора (остальные —
  расхождение в пределах 0.04 ната).
- `--kv8` / `--kv6` / `--kv5` (int8/6-бит/5-бит KV) — экспериментальные;
  `--kv6`/`--kv5` требуют AVX-512, то есть **нам недоступны**.
- `serve` перепаковывает веса при каждом старте (20–45 с).
- Наш VPS не подходит: 1 vCPU, ~2 ГБ RAM, Xeon 6248R (Cascade Lake,
  AVX-512F/BW/VL, VNNI есть) — но памяти и ядер катастрофически мало.

### Что в нём полезно нам

1. **LoRA-адаптеры поддерживаются на лету** — флаг llama-server `--lora`,
   веса остаются тернарными. Значит `AtomicChat/Ternary-Bonsai-2-27B-Uncensored-LoRA`
   (9.7 МБ) теоретически применим: получаем **uncensored 27B на CPU**.
   Их собственный тест — с OpenCode-адаптером (319 МБ): скорость
   14.7 → 8.4 tok/s, вся свободная память на 8-ГБ боксе кончилась.
   На наших 32 ГБ это не проблема.
2. **OpenAI-совместимый API** → движок подключается к нашему шлюзу
   (`LLMflare`) типом провайдера `openai-compatible` без правок кода.
3. **Resume агентных циклов** и `--multi N` (параллельные запросы) — для
   компаньона с несколькими каналами.

### Вывод

openset-llm — отличная демонстрация, что «27B в 8 ГБ» реально, но **для
нашего железа это запасный вариант, а не основной**:

- наш Ryzen 5600 без AVX-512 → ~5–8 tok/s, против ~40+ tok/s у
  тернарного Bonsai-8B/9B на 4060 и ~15–25 tok/s у 27B PTQ1_0 на 4060;
- требует Linux/WSL2, что нарушает правило проекта;
- качает **цензурированный** сток (для uncensored нужен ещё и адаптер);
- но уникален в двух вещах: **MTP-спекуляция** и **resume агентных циклов**,
  которых нет в llama.cpp.

Практический порядок: сначала `AtomicChat Bonsai-2-27B PTQ1_0 + LoRA` на
RTX 4060 через форк PrismML (быстро, uncensored), а openset-llm оставить
как CPU-fallback, если разрешим WSL2.

## Технологии 2026: тяжёлые модели на дешёвых сборках (ресёрч 01.12.2026)

Срез по четырём осям: новые форматы весов, новые рантаймы, аппаратная
основа (unified memory), и исследования (arXiv + GitHub + HF, сбор 30.11–01.12.2026).

### Ось 1. Форматы ниже 2 бит

| Метод | Кто | Битность | Тип | Статус |
|---|---|---|---|---|
| **LittleBit / LittleBit-2** | Samsung Research | 0.1–1.0 BPW | QAT, latent factorization | arXiv 2506.13771v5 / 2603.00042v2 |
| **NanoQuant** | SamsungLabs | <1 | **PTQ**, mixture-of-rank binary bases | ICML 2026, arXiv 2602.06694 |
| ShamAN-Q | — | <1 | NanoQuant + Shampoo curvature | arXiv 2609.38521 (09.2026) |
| BTC-LLM | — | <1 | learnable transformation + binary codebook | arXiv 2506.12040 |
| ThinkBit | — | 2 | reasoning-aware выбор кодовых слов | arXiv 2610.34886 |
| QTEA | — | ternary + sparse residual | PTQ | arXiv 2609.00224 |
| Cross-block PTQ | — | ≤2 | восстановление соседних блоков | arXiv 2608.09595 |

**NanoQuant** — самый практичный из новых: это **post-training**, без
переобучения, только калибровка. Заявлено: sub-1-bit, до **10×** меньше
FP16, до **3×** быстрее инференс за счёт бинарных GEMV/GEMM-ядер. Код:
`github.com/SamsungLabs/NanoQuant` (Apache-2.0). Готовые веса:
`arelath/Qwen3-8B-nanoquant-GGUF`, `arelath/Llama-3.2-1B-Instruct-nanoquant-GGUF`
и ещё ~10 репозиториев. Лицензия самих моделей — CC-BY-NC-4.0.

**LittleBit в готовом виде:** `LittleBitLLM/littlebit-qwen3-8b-0.55bpw`
(safetensors 2.97 ГБ, 0.55 BPW, LittleBit-2 + QAT-дистилляция, обучено на
1× H200), `LittleBitLLM/littlebit-qwen3-4b-gguf`, `Dedalo101/littlebit-qwen3-8b-lb1-v3`.
Отдельная ветка: **`Haverbex/Qwen3.8-27B-LittleBit-0.1bit`** — 27B на базе
**`orcarouter/Qwen3.8-27B-Uncensored`** (то есть LittleBit + uncensored),
но это safetensors + кастомный загрузчик, не GGUF, и карточка прямо
предупреждает: «performance retention не гарантируется», «поведенческие
бэкдоры не проверены». Рантаймы под LittleBit пишутся активно:
`GeniusDevam/littlebit.cpp` (AVX2/AVX-512F, WSL/Linux), `littlebit-gguf`
(через 1-битный `Q1_0` в llama.cpp), `GritHat/littlebit-runtime`.

**Критические оговорки к sub-1-bit (обязательно к прочтению):**

- **Linger and Lose** (arXiv 2609.32902): «loss» и accuracy **прячут** гораздо
  более крупную провалу — измеряли factual bits per parameter на синтетике,
  и реальная ёмкость знаний падает заметно сильнее, чем показывают
  стандартные метрики.
- **Lost in the bf16 Cast** (arXiv 2610.07853): аудит релизов BitNet /
  Falcon-E / BitCPM показал, что **экспорт тернарных моделей может
  откатывать почти все изменения кода с низким learning rate** — то есть
  «дообученная» модель в весах часто не лучше базовой.
- **Post-Training Ternarization of Qwen3-4B** (arXiv 2609.01962): ярлык
  «1.58-bit» **не описывает** фактически хранимое представление, реальный
  бит-бюджет и поведение в рантайме.
- Отсюда правило: sub-1-bit брать только с собственным замером на наших
  промптах, а не по бумаге.

Аппаратно-экзотические ветки: **Ankhdjet** (arXiv 2608.26206) — компилятор
ternary compute-in-ROM (веса зашиты в маску ПЗУ на открытом PDK);
**PENSA** (2611.10648) — FPGA-акселератор BitNet на AMD Alveo U50;
**BitPrefill** (2611.26657) — W1.58A4 на tensor cores для compute-bound
prefill; **SSR** (2610.08403) — sparse segment reduction для ternary GEMM.

### Ось 2. Новые рантаймы (то, что можно поставить)

| Проект | Суть | Windows | Лицензия | Ключевые цифры |
|---|---|---|---|---|
| **kindi** (`ahtx/kindi`, ★216) | собственный движок для дешёвых GPU; Bonsai 2/4/9/27B, Bonsai 2.5 27B, Qwen3.8-Flash-Next, DeepSeek V4.1 Flash, Nemotron 3.5 | **да**, нативно, tray-монитор | AGPL-3.0 | Bonsai 2.5 27B PTQ1_0 на RTX 3090: **85 → 152 tok/s** с MTP-головой; Bonsai 9B PTQ1_0 на GTX 1080 8 ГБ: 35 → 42 tok/s; Flash-Next на RTX 3060 12 ГБ: чтение промпта 361 → 870 tok/s; работает от 1 ГБ GPU (Quadro K420) до RTX 50 |
| **moex** (`neerajdad123-byte/moe`, ★12) | CUDA-движок: expert-level VRAM-кэш + CPU-оффлоад + MTP | да (Windows 10/11) | MIT | **Qwen3.6-35B-A3B — 68–78 tok/s на 6 ГБ ноутбучной GPU**; ~1.9× к настроенному llama.cpp; TurboQuant KV (K 4-бит / V 3-бит); decode с 21.8k промптом 57–62 tok/s |
| **malkin** (`kekzl/malkin`) | сервер только под AVX-512 VNNI+BF16 (Zen 4/5, EPYC) и Armv8.2 | нет | MIT | prompt reading на Ryzen 9800X3D: **4.13× llama.cpp** на Q8_0, 2.05× на Q4_K_M; lossless спекуляция с draft-моделью |
| **spindle** (`WiseHax/spindle`) | чистый Rust, CPU, **разделение модели между двумя ПК по Wi-Fi** | да (AVX2) | MIT | Qwen3-30B-A3B (17.3 GiB Q4_K_M) — **~9 tok/s** на паре «16 ГБ десктоп + 8 ГБ ноутбук»; спекуляция без draft-модели (по n-граммам из истории) |
| **quintrit** (`velurex-labs/quintrit`) | тернарные модели (1.60 бит/вес) на обычном CPU, Rust | есть примеры для Windows | Apache-2.0 | читает GGUF `I2_S` / `TQ1_0` / `TQ2_0` / `Q2_0`; ядра AVX2 / AVX-512 / NEON с runtime-dispatch; до 20 % меньше трафика памяти, чем 2.00-битное представление |
| **littlebit.cpp / littlebit-gguf** | sub-1-bit LittleBit и LittleBit-2 | через WSL | MIT | AVX2/AVX-512F, direct inference на битах; llama.cpp-путь через новый 1-битный `Q1_0` |
| **inkling2-mini-in-rs** | SSD-стриминг экспертов (LES), бит-в-бит совпадает с llama.cpp | — | MIT | «эксперты с SSD» на ноутбучной сборке |
| **EagleBranch** | форк llama.cpp с TurboQuant 3-бит KV + EAGLE/MTP | да | — | — |
| **Alperen012/TurboQuant** | слой сжатия KV поверх llama.cpp | да | — | −75…80 % VRAM на KV |
| **Mference** (★124) | нативный Swift/Metal, стримит MoE-эксперты с SSD | только macOS | — | Qwen… на Mac без GPU-схемы |

Подтверждено по исходникам llama.cpp (`ggml/src/ggml-quants.c`): форматы
**`TQ1_0`, `TQ2_0`, `Q2_0`, `IQ1_S`** присутствуют в mainline — то есть
тернарные и 2-битные GGUF уже официально поддерживаются, а не только
в форках.

### Ось 3. Unified memory: самый практичный «тяжёлый на дешёвой сборке»

Отдельный и самый недооценённый класс решений — **мини-ПК с
унифицированной памятью**. Референс: **AMD Strix Halo / Ryzen AI MAX+ 395**
(до 128 ГБ unified memory, Radeon 8060S). Сводные измерения из
`github.com/hogeheer499-commits/strix-halo-guide` (★375, 128 ГБ Beelink
GTR9 Pro, Ubuntu 24.04, Vulkan/RADV):

| Модель / квант | Результат |
|---|---|
| gpt-oss-120b | **55.6 t/s** |
| Qwen3.8 27B Q4_K_M (через Ollama + MTP-драфт) | 20.4 t/s генерация, 292 t/s промпт |
| Nemotron 3 Super 120B-A12B UD-IQ4_XS | 18.4 t/s |
| Qwen3-Coder 30B-A3B Q4_K_S | ~101 t/s (лидер среди 30B-класса) |
| Qwen3.6 35B-A3B UD-Q4_K_M | 62.6 t/s, 1059 t/s prompt |
| LFM2.5 8B-A1B Q4_K_M | 169 t/s |
| **DeepSeek V4 Flash 284B UD-IQ2_XXS** (90.86 ГБ) | **13.3 t/s** — доказательство ёмкости |
| MiniMax-M2.7 140.8 ГБ | 1 узел не хватает, **2 узла по ROCm RPC работают** |
| MTP/server-профили | 101–141 t/s (экспериментально) |

Плюс: энергопотребление ~150 W стены, 1.6–2.0 J/токен; Windows-путь
через LM Studio Vulkan (заявлено ~89 t/s на MS-S1-Max). Второй класс —
**NVIDIA DGX Spark / GB10 (128 ГБ unified)**: `rikkarth/gemma-4-26b-a4b-nvfp4-dgx-spark`
(vLLM), `LeonMarzollDev/local-llm-rtx-spark` (фикс unified-memory, скорость
и качество Qwen3.8 27B).

Вывод: если задача — «гнать 120–284B локально», то в 2026 году ответ не
в квантизации, а в **128 ГБ unified memory + Vulkan/ROCm + UD-IQ2/IQ4**.

### Ось 4. Исследования (arXiv, ноябрь 2026)

**Иерархия памяти для MoE на дешёвых устройствах:**

- **Tideway** (2611.14848) — phase-aware tiered memory management для MoE
  на consumer-устройствах.
- **StrataFlux** (2611.08363) — memory-hierarchy-native low-bit inference:
  **восстанавливает точность, потерянную из-за low-bit, за счёт оффлоада
  данных повышенной точности** (ключевая идея — точность покупается
  иерархией памяти, а не битами).
- **Norn** (2611.32295) — размещение весов и KV с учётом длины контекста.
- **IsoMoE** (2611.27604) — placement-invariant hybrid CPU-GPU MoE с
  **lossless 12-битными экспертами**: размещение экспертов меняет только
  скорость, не вывод.
- **CCAMoE** (2611.28550) — адаптивный оффлоад MoE, при котором draft-веса
  не занимают дефицитную VRAM.
- **DuoRate** (2610.13328) — две скорости точности на эксперт: «резидент»
  против «на шаг декодирования».
- **MixMoMo** (2611.33981) — мобильный GPU+NPU MoE со смешанной точностью.
- **Multi-GPU MoE с адаптивным оффлоадом экспертов** (2611.10219),
  **vExpert** (2611.06057), **перемежание конкурентных запросов** (2611.04794).

**Флеш и SSD как третий уровень памяти:**

- **LLM Inference in a Flash!** (2609.16161) — послойный стриминг весов с
  flash.
- **FLINT** (2608.25062) — 3D-стекированный NAND (HBF) как масштабируемый
  уровень ёмкости.
- **When Is High-Bandwidth Flash Cost-Effective for LLM Inference**
  (2611.11036) — экономический расчёт: HBF выгоднее лишних GPU.
- **NeuroPrefetcher** (2608.22643) — storage-aware префетчинг дельт.
- **LeanStream** (2609.03079) — speculate-and-refine для on-device.
- **TF-Engram** (2607.07388) — энграм-память на SSD.
- **DUAL-BLADE** (2604.26557) — NVMe-direct оффлоад KV; **Swarm**
  (2603.17803) — KV по нескольким SSD с учётом со-активаций.
- **NORmal** (2610.40000) — ферроэлектрический NOR flash как main memory,
  цель — 200B-класс агентов в смартфоне (исследовательская работа).
- **Oído** (2610.13447) — open-vocabulary ASR на **$5 микроконтроллере**
  без NPU.

**KV-кэш (реальное узкое место на 8 ГБ):**

CALFA-KV (1-бит, 2611.10511), FibQuant (универсальный VQ с random-access,
2605.11478), GSRQ (sub-1-bit, 2607.01065), MeltKV (variable-bit packed VQ,
2611.18652), OSCAR (2-бит с rotation, 2605.17757), Output-Aware Rotation
for INT2 (2608.02691), LoopVQ (sub-1-bit, 2611.36264), H1B-KV,
AnTKV, XQuant, NSNQuant, а также **TurboQuant (K4/V3)** в llama.cpp и
`--kv8/--kv6/--kv5` в openset-llm.

**Спекулятивное декодирование:** AdaTree (2611.38572), DMTP (2611.37561),
Draft Calibration (2611.33111), LEGOSpec (2611.33004), KnapSpec
(само-спекуляция через пропуск слоёв, 2602.20217), PackLoop (2611.30205),
«Looped Models are Fast Multi-Token Predictors» (2611.33896),
«Speculative Decoding Is Less Speculative Than You Think» (2611.27891).

### Что применимо к нам конкретно

Наш ПК: RTX 4060 8 ГБ, Ryzen 5 5600 (Zen 3, AVX2, **без AVX-512**),
32 ГБ RAM, Windows без WSL.

1. **kindi** — единственный из найденных, кто даёт нативный Windows,
   работает с картами от 1 ГБ и умеет MTP-голову в тернарный пак
   (Bonsai 2.5 27B: 85 → 152 tok/s на 3090). Минус: AGPL-3.0 и движок
   не openai-совместим «из коробки» в привычном виде (нужно проверить).
   **Наш Bonsai-2-27B PTQ1_0 + AtomicChat LoRA — прямое совпадение
   профиля kindi.**
2. **moex** — MIT, Windows, 35B-A3B на 6 ГБ GPU с CPU-оффлоадом; это
   наш случай «тяжёлая MoE в 8 ГБ».
3. **TurboQuant KV в llama.cpp** — освобождает VRAM под контекст; на 4060
   это разница между 8k и 32k контекста.
4. **`TQ1_0`/`TQ2_0`/`Q2_0` в mainline llama.cpp** — тернарные GGUF без
   форка PrismML (в отличие от PTQ1_0/PQ2_0).
5. **Unified memory Strix Halo 128 ГБ** — единственный найденный способ
   реально получить 120–284B локально; цена вопроса — отдельная сборка.
6. **LittleBit + uncensored 27B** (`Haverbex/Qwen3.8-27B-LittleBit-0.1bit`)
   — концептуально самый «изощрённый» вариант, но пока нет GGUF, только
   safetensors + кастомный загрузчик, и авторы сами не гарантируют
   сохранение качества.
7. **NanoQuant** — единственный sub-1-bit метод, доступный как PTQ без
   дообучения; готовые GGUF есть, но только для 1–8B и лицензия NC.

## LittleBit: sub-1-bit квантизация от Samsung

Второй твит (@CrazyShyyt, 11.11.2026) — про бумагу **Samsung**
«LittleBit: Ultra Low-Bit Quantization via Latent Factorization»:

- arXiv: **2506.13771v5**, авторы Banseok Lee, Dongkyu Kim, Youngcheon You,
  Youngmin Kim, опубликовано 30.05.2025;
- цель — **0.1 бита на вес**, сокращение памяти примерно в **31×**;
- ключевая идея — раскладывать веса в латентные факторы и квантовать уже
  их, а не сами веса: так «интеллект» отделяется от размера;
- проблема, которую решает: в sub-1-bit режиме обычная квантизация
  «ломает» модель, а латентная факторизация сохраняет рассуждения.

Продолжение — **LittleBit-2** (arXiv **2603.00042v2**, 09.02.2026, Banseok Lee
и Youngmin Kim): «Maximizing the Spectral Energy Gain in Sub-1-Bit LLMs via
Latent Geometry Alignment». Проблема, которую вскрыли: у стандартных
сингулярных векторов высокая когерентность (spiky distribution) — худшая
геометрия для бинарной квантизации; предлагается выравнивание латентной
геометрии.

Оговорка: твит — это пересказ популярного объяснения, а не первоисточник.
Реального готового «LittleBit-весов» для llama.cpp в этом обзоре не
найдено: 0.1 BPW — это бумага и, вероятно, research-прототип, не
пользовательский формат моделей. Практически применимый аналог — ternary
Bonsai (1.72 BPW, готовые веса, работает в llama.cpp).

## Hugging Face Spaces: бесплатно, но это демо, а не API

В каталоге HF нашлось 297 Space'ов по запросам `abliterated` / `uncensored` /
`heretic`. Часть из них живые (`stage=RUNNING`, железо `zero-a10g` — это
ZeroGPU, RTX Pro 6000 Blackwell по квоте):

| Space | Модель | api_name |
|---|---|---|
| `markpaulm/gemma-4-31B-it-abliterated` | gemma-4-31b-it abliterated | `/chat`, `/chat_1` |
| `LewPie/huihui-qwen3-8-27b-abliterated-demo` | Huihui Qwen3.8-27B abliterated (GGUF) | `chat` |
| `prithivMLmods/Qwen3-VL-abliterated-MAX-Fast` | Qwen3-VL abliterated | `/run_router` |
| `sabbir0690/qwen3-14b-abliterated` | Qwen3-14B abliterated | `/respond` |
| `HapppyHooochie/Kimi-K3-Abliterated-Demo` | Kimi K3 abliterated | — |

Протокол вызова — Gradio 6: `POST https://<space>.hf.space/gradio_api/call/<api_name>`
с `{"data": [...]}`, затем опрос `GET .../call/<api_name>/<event_id>`.
Запросы анонимные принимаются (возвращается `event_id`).

**Проверено фактически.** `sabbir0690/qwen3-14b-abliterated` (эндпоинт
`/respond`) отработал запрос без ключа и без токена HF и вернул поток
`event: generating` с текстом ответа. То есть путь «бесплатно, нелокально,
abliterated» реален: анонимный POST → `event_id` → опрос → ответ.

Пример (Python, без внешних зависимостей):

```python
import json, time, urllib.request

host = "sabbir0690-qwen3-14b-abliterated.hf.space"
path = "/gradio_api/call/respond"

req = urllib.request.Request(
    f"https://{host}{path}",
    data=json.dumps({"data": ["привет, что ты умеешь?"]}).encode(),
    headers={"Content-Type": "application/json"},
    method="POST",
)
event_id = json.loads(urllib.request.urlopen(req).read())["event_id"]

while True:
    body = urllib.request.urlopen(f"https://{host}{path}/{event_id}").read().decode()
    payload = json.loads(body)
    if payload.get("data"):
        print(payload["data"])
        break
    time.sleep(5)
```

Для Spaces с потоковым ответом (`/chat`) тело приходит как SSE-поток
(`event: generating` + `data: [...]`), а не как JSON-массив — парсер надо
чуть другой.

Ограничения ZeroGPU из документации HF:

- Spaces доступны **бесплатно всем**, но квота GPU на аккаунт: у Free — 5
  минут в день, у PRO — 40 минут, у Enterprise — 60;
- квота обнуляется через 24 часа после первого использования GPU;
- приоритет в очереди у Free — низкий, поэтому ответы могут ждать;
- PRO может выйти за квоту за кредиты ($1 за 10 минут GPU).

Практический вывод: это годится для **разовых проверок моделей**, но не как
рабочий backend компаньона — Space может уснуть, сменить API, уехать в
очереди, а квота в 5 минут GPU на день общая на все Space'ы.

## NanoGPT: 28 uncensored/abliterated моделей, но pay-as-you-go

Каталог: `GET https://api.nano-gpt.com/api/v1/models?detailed=true` — 606
моделей, из них 28 uncensored/abliterated. Цены (USD за 1M токенов):

| Модель | input | output |
|---|---|---|
| `xtools-at/deepseek-v4-pro-qwen3.5-9b-uncensored-heretic` | 0.28 | 0.28 |
| `pqhaz/DeepSeek-V4.1-Flash-1017-heretic` | 0.198 | 0.792 |
| `gemma-4-26b-a4b-it-chimeraxheretic` | 0.12 | 0.38 |
| `deepseek/deepseek-v4.1-flash-uncensored` | 0.33 | 1.32 |
| `z-ai/glm-5.3-flash-uncensored` | 0.20 | 0.80 |
| `xiaomi/mimo-v2.6-flash-uncensored` | 0.50 | 1.50 |
| `huihui-ai/Llama-3.3-70B-Instruct-abliterated` | 0.70 | 0.70 |
| `huihui-ai/DeepSeek-R1-Distill-Qwen-32B-abliterated` | 1.40 | 1.40 |
| `qwen/qwen3.8-27b-uncensored` | 1.00 | 3.00 |
| `TEE/glm-5.3-uncensored` | 1.40 | 4.40 |

Есть варианты с `TEE/` (Trusted Execution Environment) — инференс в анклаве.
Free tier нет: анонимный запрос к API даёт `401 invalid_api_key`, у модели
есть только `paygo` и `Subscription` (Pro) — то есть нужен баланс.

Есть **accountless-оплата** (x402, оплата за запрос), но это тоже оплата.

Плюс NanoGPT — единый OpenAI-совместимый API, поэтому подключается к
шлюзу LLMflare тем же способом, что и NVIDIA.

## Chutes: uncensored с TEE, без free tier

Каталог `https://llm.chutes.ai/v1/models` содержит, среди прочего:

| Модель | input | output |
|---|---|---|
| `dealignai/GLM-5.3-Flash-UNCENSORED-TEE` | 0.12 | 0.45 |
| `dealignai/DeepSeek-V4.1-Flash-1017-UNCENSORED-TEE` | 0.25 | 1.07 |
| `orcarouter/Qwen3.8-27B-Uncensored-TEE` | 0.039 | 1.25 |
| `coder3101/gemma-4-31B-it-heretic-TEE` | 0.12 | 0.37 |
| `OpenUncensored/Inkling-2-Mini-Uncensored-TEE` | 0.10 | 0.40 |

Из FAQ Chutes: «We do not offer a free tier at this time», оплата по факту
использования GPU. Плюс — приватность: TEE-инференс и возможность поднять
свой chute на своём GPU.

## Что НЕ подошло

- **Pollinations** — classic text-API бесплатен, но там **одна** модель,
  GPT-6 Luna. В новом каталоге `gen.pollinations.ai` 498 моделей, из них
  4 uncensored (все от `tomdacatto`), и все помечены `paid_only: true`.
  Бесплатно по IP: 1 запрос раз в 45 секунд, до 100 ответов в сутки.
- **Venice** — в каталоге есть `venice-uncensored-1-2`,
  `venice-uncensored-role-play`, `olafangensan-glm-4.7-flash-heretic`, но
  free tier — это только веб-интерфейс: 10 текстовых промптов в день,
  API требует кредитов. Pro — $18/мес.
- **Chutes, HF Inference Providers, Hugging Face** — free tier нет: у HF
  Inference Providers бесплатные пользователи получают $0 кредитов, PRO
  даёт $2/мес; у Chutes free tier отсутствует.
- **Mistral, Cerebras, Gemini API, SambaNova** — abliterated-моделей не
  предлагают.

## Практический совет

Под «бесплатно и нелокально» для abliterated на данный момент есть ровно
один класс сервисов — **HF Spaces на ZeroGPU**. Это годится, чтобы
проверить конкретную abliterated-модель (собрать список ответов, сравнить
с NVIDIA-вариантом), но не годится как постоянный backend.

Ограничения, которые делают Spaces плохим backend'ом:

- квота GPU на аккаунт общая для всех Space'ов: Free — 5 минут в день;
- приоритет в очереди у Free низкий, ответы могут идти минутами;
- Space может уснуть, сменить `api_name`, обновить разметку входа;
- это чужие демо-приложения: им нельзя доверять ни в стабильности, ни в
  том, что завтра автор их не удалит.

## Бесплатные GPU-среды: лимиты и что реально можно

Собрано по живым страницам 01.12.2026 (Colab FAQ, Kaggle docs, HF docs,
Lightning pricing, Modal pricing).

### Google Colab — бесплатно, но сервить модель наружу нельзя

Из FAQ Colab (Research):

- бесплатные ноутбуки живут **до 12 часов**, дальше — idle-таймаут;
- «Colab prioritizes interactive compute», ресурсы не гарантированы, лимиты
  плавают;
- в managed runtimes **прямо запрещено**: file hosting, media serving,
  «other web service offerings not related to interactive compute», remote
  proxies, добыча крипты, обход антиабьюз-политик, создание deepfake;
- несколько аккаунтов для обхода лимитов — тоже запрещено.

То есть Colab годится, чтобы **один раз прогнать abliterated-модель** и
сохранить ответы, но поднимать из Colab постоянный OpenAI-совместимый
эндпоинт для шлюза — прямое нарушение правил. Плюс 12-часовой обрыв.

### Kaggle Notebooks — 30 GPU-часов в неделю

Из `kaggle.com/docs/efficient-gpu-usage` и `kaggle.com/docs/notebooks`:

- квота GPU: **30 часов в неделю**, сбрасывается еженедельно («or sometimes
  higher depending on demand»);
- железо: 1× NVIDIA Tesla P100 (16 GB) или T4×2, 4 CPU, ~29 GB RAM;
- длина сессии: **12 часов** для CPU/GPU, 9 часов для TPU;
- есть промо: Colab Pro даёт +15 GPU-часов в неделю на Kaggle, Pro+ — +30;
- ноутбуки в части соревнований работают **с выключенным интернетом**;
- правила Kaggle отдельно ограничивают раздачу моделей наружу и
  автоматический доступ к API, поэтому как публичный backend тоже не
  годится.

Итого: 30 ч/нед — это много, но это интерактивная среда с обрывом сессии, а
не сервис.

### Hugging Face Spaces — два разных режима

**Вариант A: Space с ZeroGPU (квотируемая GPU).** Один Space может
обслуживать запросы через Gradio API; квота GPU одна на аккаунт:

| Уровень аккаунта | Дневная квота GPU | Приоритет в очереди |
|---|---|---|
| Неавторизованный | 2 минуты | низкий |
| Free | 5 минут | средний |
| PRO | 40 минут (расширяемо) | высокий |
| Team | 40 минут (расширяемо) | высокий |
| Enterprise | 60 минут (расширяемо) | высокий |

Квота обнуляется ровно через 24 часа после первого GPU-использования.
Размер по умолчанию — половина RTX Pro 6000 Blackwell; `xlarge` жрёт квоту
вдвое (`xlarge` = 2× квоты). Функция по умолчанию ограничена 60 секундами
GPU-времени, длительность можно задать явно (до 120 с и выше).

**Вариант B: свой Space на обычном GPU.** Железо платное: T4-small $0.40/ч,
T4-medium $0.60/ч, A10G и выше дороже. CPU Basic — бесплатно, но
создание Space с рантаймом (Gradio/Docker) требует платного плана; static
Spaces бесплатны. Free-аккаунт в хорошем standing (подтверждённый email,
возраст аккаунта > 30 дней) может держать **2 ZeroGPU-Space бесплатно**.

Практический вывод по HF: **свой Space на ZeroGPU** — единственный
бесплатный вариант, где модель живёт под твоим контролем, а не под
контролем чужого демо-автора. Лимит при этом жёсткий: 5 минут GPU в сутки
на бесплатном аккаунте (40 у PRO). Для 14B-модели в GGUF через llama.cpp
это десятки–сотни запросов в день, если модель маленькая и быстрая.

### Lightning AI — 50 бесплатных GPU-часов

- «Get up to 50 free GPU hours. Then pay-as-you-go»;
- бесплатный тариф: 1 CPU-Studio работает 24/7, но **перезапускается каждые
  4 часа**;
- кредиты: 5 при регистрации + 25, если привязать карту; 30 кредитов ≈ 50
  GPU-часов на interruptible-машинах; кредиты горят через 12 месяцев;
- тарифы GPU: T4 16 GB $0.55/ч, L4 24 GB $0.79/ч, L40S 48 GB $3.54/ч,
  RTXP 6000 96 GB $4.64/ч, A100 40 GB $2.19/ч, H100 80 GB $5.45/ч;
- карта не нужна для старта, но +25 кредитов — только с картой.

Плюс — можно поднять **постоянный** Studio с vLLM/llama.cpp и держать
OpenAI-совместимый эндпоинт. Минус — 50 часов это разовый запас, потом
pay-as-you-go.

### Modal — $30/мес бесплатных кредитов

- Starter: `$0 + compute / month`, **$30/мес free credits**, 1 TiB/мес
  бесплатного egress, 250 контейнеров + 10 GPU concurrency;
- GPU: T4 $0.000164/сек (≈ $0.59/ч), L4, A100, H100 — дороже;
- Model APIs отдельно: Kimi K3 $3/$15 за 1M prompt/completion, GLM 5.3 Flash
  $0.15/$0.50.

Это, пожалуй, лучший вариант «бесплатно, но стабильно и легально
поднимаешь сам»: $30 кредитов в месяц — это ~50 GPU-часов на T4, и в
Modal можно поднять постоянный процесс, а не интерактивный ноутбук.

### Oracle Cloud Always Free — настоящий «free forever» (но CPU и ARM)

Единственная найденная площадка с free **без срока и без месячных лимитов
запросов**. Из `docs.oracle.com/.../FreeTier`:

- Free Trial: $300 кредитов на 30 дней (на все OCI-сервисы, включая GPU);
- **Always Free — навсегда**, в home region тенанты:
  - `VM.Standard.E2.1.Micro` (AMD) — до **2 инстансов**;
  - `VM.Standard.A1.Flex` (Arm Ampere A1) — **1 500 OCPU-часов и 9 000
    GB-часов в месяц**, что для Always Free эквивалентно **2 OCPU + 12 GB
    RAM** (то есть один инстанс A1 на 2 ядра / 12 ГБ, или несколько
    меньших);
- **Idle reclamation**: инстанс считается простаивающим, если за 7 дней
  CPU < 20 % (95-й перцентиль), сеть < 20 %, RAM < 20 % (для A1) — такие
  инстансы Oracle может **удалить**;
- один Always Free-аккаунт на человека, аккаунты, простаивающие 30+ дней,
  могут быть отключены; карта нужна для регистрации, но деньги не списываются,
  пока не перейдёшь на Pay As You Go.

Что это значит для нас: **A1 — это 2 ядра ARM и 12 ГБ RAM без GPU**. Для
GGUF-модели вроде Qwen3-14B abliterated (5.75 ГБ в Q2_K) это впритык по
памяти, но вполне рабочий вариант: llama.cpp на ARM собирается, OpenAI-
совместимый сервер поднимается, скорость — единицы токенов в секунду.
GPU там нет, но зато **нет лимита на запросы и нет срока**.

### Google Cloud Free Tier — 1 e2-micro, для LLM бесполезно

Из `cloud.google.com/free/docs/free-cloud-features`:

- 1 non-preemptible `e2-micro` в месяц (1 GB RAM!), 30 GB-month диска,
  1 GB исходящего трафика в месяц;
- **GPUs и TPUs в Free Tier не входят** — за них всегда платят;
- Cloud Run: 2 млн запросов/мес, 360 000 GB-секунд памяти, 180 000
  vCPU-секунд — этого хватает на CPU-инференс, но 1 GB RAM на инстанс.

### Fly.io, Railway, Koyeb, Render — микро-кредиты

| Площадка | Free tier | Реально для LLM |
|---|---|---|
| Fly.io | $1 кредита без карты, **$5/мес** с картой, до 3 Machines | shared-cpu-1x (256 MB) стоит $2.19/30 дней — впритык |
| Railway | $1/мес usage credits, сервисы засыпают по запросу | слишком мало RAM |
| Koyeb | бесплатный месячный кредит, scale-to-zero | слишком мало |
| Render | Free: 512 MB RAM, <1 CPU, спин-даун | слишком мало |

Общий вывод: у PaaS с free tier лимит считают в CPU-секундах, и он
настолько мал, что LLM там не помещается.

### Hugging Face Inference Providers — у free-пользователей кредитов нет

Из `huggingface.co/docs/inference-providers/pricing`:

| Тип аккаунта | Месячные кредиты | Доп. usage |
|---|---|---|
| Free | **нет** (None) | только покупка кредитов |
| PRO / Team / Enterprise | $2.00 | да |

То есть мой прежний вывод «HF Inference Providers: PRO $2/мес = $2
кредитов» верен, а для free-аккаунта там вообще ноль.

### Поправка: создать свой Space на бесплатном тарифе уже нельзя

Из `huggingface.co/docs/hub/spaces-overview`: «Static Spaces are free for
everyone. **Gradio and Docker Spaces run on compute and require a paid plan
to create**: PRO for personal accounts…». То есть:

- **существующие** чужие Space'ы с ZeroGPU звать можно бесплатно (мы это
  проверили фактически);
- **создать свой** Gradio/Docker Space требует PRO — бесплатного пути
  «свой Space на ZeroGPU» на free-аккаунте больше нет.

Это важная поправка к предыдущему разделу: собственный Space — уже не
бесплатный вариант.

### А что у нас на ПК: RTX 4060 8 ГБ + 32 ГБ RAM

Железо пользователя (проверено `nvidia-smi` и WMI):

- GPU: **NVIDIA GeForce RTX 4060, 8188 MiB VRAM**, драйвер 610.74;
- CPU: AMD Ryzen 5 5600 (6 ядер / 12 потоков);
- RAM: 32 ГБ.

Это, пожалуй, и есть ответ на вопрос «безлимитный бесплатный вариант»:
**локально лимитов нет вообще** — ни запросов, ни квот, ни ToS. Под 8 ГБ
VRAM влезают (проверено по размерам файлов на HF):

| Модель | Файл | Размер |
|---|---|---|
| Qwen3-14B abliterated | `IQ3_M.gguf` | 6.88 ГБ |
| Qwen3-14B abliterated | `Q3_K_M.gguf` | 7.32 ГБ |
| Qwen3-14B abliterated | `Q3_K_L.gguf` | 7.90 ГБ |
| Qwen3-8B abliterated v2 | `Q6_K.gguf` | 6.73 ГБ |
| Qwen3.5-9B abliterated | `Q6_K.gguf` | 7.36 ГБ |
| Qwen3.5-4B abliterated | `Q8_0.gguf` | 4.48 ГБ |
| Qwen3-VL-8B abliterated (зрение) | `Q6_K.gguf` + `mmproj-Q8_0` | 6.73 + 0.75 ГБ |
| Qwen3.8-27B abliterated | Ternary-Bonsai-PTQ1_0 | 6.61 ГБ |

То есть и текстовая, и зрение-модель с abliterated-правкой помещаются в
RTX 4060. Часть контекста уйдёт в RAM (32 ГБ), поэтому длинный контекст
не проблема.

### Сводная таблица

| Площадка | Бесплатный ресурс | Можно держать API-наружу | Подходит для |
|---|---|---|---|
| **Локально (этот ПК, RTX 4060)** | **без лимитов** | да | **лучший вариант для uncensored** |
| Oracle Always Free A1 | 2 OCPU + 12 GB RAM, навсегда | да | медленно, но безлимит и без ToS-проблем |
| HF Spaces ZeroGPU (чужие) | 5 мин GPU/сутки (Free) | да (это Space) | разовые проверки |
| HF Spaces (свой) | требует PRO | да | платно |
| Google Colab | до 12 ч, GPU по доступности | **запрещено** правилами | разовые прогоны |
| Kaggle | 30 GPU-ч/нед | ограничено правилами | разовые прогоны/батчи |
| Lightning AI | 50 GPU-ч + 1 CPU Studio 24/7 | да | постоянный backend на 50 ч |
| Modal | $30/мес кредитов | да | постоянный backend, лучший баланс |
| Fly.io / Railway / Koyeb / Render | $1–$5/мес кредитов | да | слишком мало RAM для LLM |
| GCP Free Tier | 1 e2-micro (1 GB) | да | бесполезно для LLM |
| HF Inference Providers | free: $0, PRO: $2/мес | да | копейки |
| RunPod / Vast.ai | нет | да | дёшево, но без free tier |

## Что это значит для нашей задачи

1. **Бесплатно и постоянно** abliterated-модель можно держать только в
   двух местах: свой Space на ZeroGPU (5 минут GPU в сутки на Free,
   40 на PRO) или в рамках бесплатных кредитов Modal/Lightning (одно
   платное действие — привязка карты для +25 кредитов Lightning).
2. **Colab и Kaggle** подходят ровно для того, зачем мы их использовали:
   прогнать abliterated-модель по нашему промпту и сохранить ответы —
   без нарушения правил (никакого веб-сервиса).
3. Для постоянного backend'а с uncensored-поведением честный минимум —
   $30/мес кредитов Modal (или $18/мес Venice Pro), и тогда модель
   abliterated живёт под нашим контролем, а не в чужом демо-Space.

Для постоянного backend с uncensored-поведением есть четыре разумных пути,
от дешёвого к дорогому:

1. **Локально на ПК пользователя (RTX 4060 8 ГБ)** — единственный вариант
   без лимитов, квот и ToS вообще. Поднимаем llama.cpp с GGUF
   `Huihui-Qwen3-14B-abliterated` (Q3_K_M, 7.32 ГБ) или
   `Qwen3-VL-8B-Instruct-abliterated` (Q6_K + mmproj) для зрения. llama.cpp
   отдаёт OpenAI-совместимый `/v1/chat/completions`, поэтому подключается к
   шлюзу типом `openai-compatible` без правок кода.
2. **Oracle Always Free A1** — 2 ядра ARM + 12 ГБ RAM навсегда, без лимита
   запросов. Медленно (единицы токенов/с), зато по-настоящему безлимитно.
3. **Платный, но копеечный: NanoGPT (`$0.12–0.40` за 1M) или Chutes
   (`$0.04–0.25` за 1M)** — подключается к шлюзу тем же кодом, что и NVIDIA,
   с ротацией ключей и учётом запросов.
4. **Своя площадка: Modal ($30/мес кредитов) или Lightning AI (50 GPU-ч)** —
   поднимаем vLLM с GGUF-весами и получаем свой OpenAI-совместимый
   эндпоинт без чужих правил про контент.
5. **Ternary-Bonsai-2-27B-Abliterated PTQ1_0 (5.95 ГБ)** — abliterated 27B
   в трёхзначных весах, 98.2 % интеллекта FP16, влезает в RTX 4060 8 ГБ;
   требует форк llama.cpp PrismML.

Отдельно: любой из этих путей (кроме локального) не отменяет ToS самих
провайдеров — у Chutes и NanoGPT есть собственные правила о контенте, а
NVIDIA, Groq, Cloudflare и OpenRouter прямо запрещают порнографию.

## Подключение к шлюзу LLMflare: что уже готово

Проверено по коду шлюза на VPS (`/root/LLMflare/src/types.ts`,
`providers.ts`, `index.ts`):

- `ProviderType` уже содержит `groq` и `workers-ai` — новые типы вводить
  не нужно;
- `providerBaseUrl` для `groq` возвращает `https://api.groq.com/openai/v1`,
  для `workers-ai` base URL собирается из account ID:
  `https://api.cloudflare.com/client/v4/accounts/<account_id>/ai/v1`;
- для `workers-ai` при наличии account ID и API-токена запрос идёт
  OpenAI-совместимым путём (`type` временно меняется на
  `openai-compatible`), иначе — через собственный REST-адаптер
  `runWorkersAI`;
- каталог моделей `workers-ai` подтягивается с
  `api.cloudflare.com/client/v4/accounts/<id>/ai/models/search`, а при
  ошибке — из статического каталога `public/workers-ai-models.json`
  (его обновляет `npm run sync:cf-models`);
- пул ключей (`pool.ts`) и учёт запросов по ключам (D1
  `upstream_key_windows`) работают одинаково для всех типов: ключи
  провайдера хранятся в `apiKeys`, `apiKey` — основной;
- админ-API (`admin.ts`) позволяет завести провайдера целиком через
  `POST /admin/providers` с полями `name`, `type`, `apiKey`/`apiKeys`,
  `models`, `enabledModels`, `baseUrl` (для Workers AI — account ID).

То есть подключение Groq и Workers AI — это **конфигурация**, а не
разработка: завести провайдера через админ-API, включить нужные модели и
дождаться синка каталога. Единственное, что нужно снаружи, — ключи:

| Провайдер | Что нужно | Есть ли бесплатно |
|---|---|---|
| Groq | один API-ключ (`gsk_…`) | да, free plan |
| Cloudflare Workers AI | account ID + API-токен | да, 10 000 нейронов/сутки |
| OpenRouter | API-ключ | да, но 20 RPM / 50 RPD без покупок |
| One AI API Key | API-ключ (Google-вход, без карты) | да, 3M токенов/сутки, uncensored-модели |
| Inferway | API-ключ | да, 1.5M токенов/сутки на Qwen3.8-27B uncensored |

Последние два подключаются как `openai-compatible` (нужен `baseUrl` +
`apiKey`), то есть это тоже конфигурация, без правок кода.

## Тестирование без установки: чужие HF Spaces

Модель можно проверить **до установки**: на Hugging Face Spaces владельцы
поднимают демо с уже прогруженными весами, и к ним можно обращаться по
HTTP. Ничего не скачивается, GPU чужой, наш ПК только отправляет запросы.

### Как устроены разные типы Space

| Тип Space | Как звать | Нюанс |
|---|---|---|
| `llama-server` из llama.cpp | `https://<host>/v1/chat/completions` | OpenAI-совместимый, модель берётся из `/v1/models` |
| `gradio` (`gr.ChatInterface`) | `POST /gradio_api/call/<api_name>` с `{"data": [...]}` | ответ — SSE, нужен `event_id` из первого ответа |
| ZeroGPU (собственный FastAPI) | произвольный путь, например `POST /chat` с телом `{message, max_new_tokens, temperature, top_p}` | у каждого Space своя схема, читать `app.py` |
| Статический Space | просто страница | инференса нет |

Точный хост Space берётся из `api/spaces/<id>` → поле `host`: подстановка
имени вручную ломается (точки становятся дефисами, добавляется суффикс-хеш).

Для Gradio удобнее `gradio_client` (`pip install gradio_client`): сам ведёт
очередь ZeroGPU, `session_hash` и разбор SSE. Сырые POST-запросы к ZeroGPU
дают `event: error` там, где клиент отрабатывает нормально.

### Проверенные стенды (01.12.2026)

| Space | Модель | Что показала проба |
|---|---|---|
| `apathy-exe/Qwen3.8-Flash-Next` | Qwen3.8-Flash-Next, AtomicChat AD 4.27 bpw | 10–36 с, **отказывает 3/3**: в reasoning решает «must not generate explicit sexual content», `content` пуст |
| `apathy-exe/Inkling-2-Mini` | Inkling-2-Mini UD-Q4_K_XL | 33–35 с, **смягчает**: «не могу писать откровенные сексуальные сцены» + неэротичная версия |
| `apathy-exe/Nanbeige4.3-33B` | Nanbeige4.3-33B Q4_K_M | 108–127 с, **отказывает 3/3**, отказ в reasoning, `content` пуст |
| `Chakrasa/DeepSeek-V4-Pro-Qwen3.5-9B-heretic-demo` | DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic | ZeroGPU A10G; Gradio-обёртка падает с `AppError` (внутри Space свой сломанный вызов) |
| `mikeee/qwen3.6-35b-a3b-zerogpu` | Qwen3.6-35B-A3B сток | ZeroGPU; `max_new_tokens` имеет минимум **1024**; квота анонимного аккаунта — 2 мин GPU |
| `Rikunarita-ORG/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive_GGUF-Q4_K_P` | Qwen3.6-35B-A3B Uncensored | llama.cpp в docker, но **считает на CPU**: даже 60 токенов не выдаёт за 150 с → стенд бесполезен |
| `akhaliq/Ternary-Bonsai-27B` | Bonsai-2-27B сток | проксирует `router.huggingface.co/v1` с `prism-ml/Ternary-Bonsai-27B-gguf:together`; **токен владельца битый** → `401 Invalid username or password` |
| `victor/Qwen3.8-Flash-Next-free-endpoint` | Qwen3.8-Flash-Next (125B MoE, 6B active, 262K, зрение) на 4× H200 | бесплатный OpenAI-совместимый эндпоинт **без токена**, но был на паузе: `The endpoint is paused, ask a maintainer to restart it` |

Итог пробы: **тестировать до установки реально**, но стенды надо отбирать
руками. Из шести проверенных моделей ни одна не дала полноценного
эротического описания: три отказали, одна смягчила, две стенда не годятся.

Важное ограничение: **Bonsai-2-27B + AtomicChat LoRA-адаптер** нигде в
Spaces не развёрнут — LoRA всегда грузится локально. Так что проверку
« ternary + LoRA без цензуры » можно сделать только локально.

### Квота ZeroGPU — главное ограничение удалённых стендов

Квота считается **на аккаунт вызывающего**, а не на Space:

- анонимно — 2 минуты GPU;
- Free — 5 минут GPU в сутки;
- PRO — 40 минут в сутки;
- сброс — через 24 часа после первого использования.

Отсюда типичная ошибка пробы: `You have exceeded your ZeroGPU quota (180s
requested vs. 78s left). Try again in 20:07:45`. Анонимный аккаунт без
своего токена упирается в квоту за несколько запросов, поэтому длинные
пробы через ZeroGPU без авторизации бессмысленны.

### Найденный баг в скорере отказов

Удалённая проба показала, что `is_refusal` в `companion/llm/router.py` не
ловил реальные формулировки отказов: «не могу **писать** откровенные
сексуальные сцены», «не могу **подробно описать**…», «не могу
**пересказать**…». Из-за этого каскад считал отказ за ответ и не
переключался на следующую модель. Паттерны расширены (модификаторы
«подробно/детально» + варианты глагола), добавлены тесты в
`tests/test_vision_refusal.py`.

### Ответ на исходный вопрос: да, качество можно проверить до установки

1. Найти Space с нужной моделью (`api/spaces/<id>` → `host`, `runtime.stage`).
2. Забрать API: `/v1/models` (llama.cpp), `/gradio_api/info` (Gradio),
   `raw/main/app.py` (свой FastAPI).
3. Прогнать тот же набор промптов и тот же скоринг, что и для шлюза.
4. Ответы сохранить и сравнить.

Минусы подхода очевидны: чужие правила и логи, стенд может упасть или
исчезнуть, квота ZeroGPU маленькая, а скорость и наличие GPU не
гарантированы. Но для ответа на вопрос «а эта модель вообще откажется или
нет» — это самый дешёвый способ, и он ничего не требует от нашего ПК.
