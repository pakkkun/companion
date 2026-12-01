# Бесплатные удалённые провайдеры: лимиты и retention

Собрано 01.12.2026 с живых страниц (OpenCode Zen, Cloudflare Workers AI, Groq,
OpenRouter, Cerebras, Mistral, Gemini API, Hugging Face). Цель — найти
нелокальные бесплатные варианты с приемлемой приватностью и понять, где
retention нулевой, а где нет.

## Короткий вывод

Полностью безлимитных бесплатных удалённых API не существует: у всех есть
дневной или по-минутный лимит. Разница в том, какой это лимит и что
провайдер делает с содержимым.

| Провайдер | Бесплатный лимит | Retention | Обучение на данных |
|---|---|---|---|
| Cloudflare Workers AI | 10 000 нейронов/сутки (сброс 00:00 UTC) | **zero data retention** (явное обязательство) | **нет** |
| Groq (free plan) | 30 RPM / 1 000 RPD на gpt-oss и qwen3.8-27b | по умолчанию **не хранит**; логи до 30 дней только для надёжности/абьюза, opt-out в Data Controls | нет |
| OpenRouter (`:free`) | 20 RPM; 50 RPD без покупок, 1 000 RPD после разовой покупки ≥ $10 | зависит от провайдера модели; ZDR включается в настройках приватности по группам моделей | зависит от провайдера |
| OpenCode Zen free | бесплатные модели в самом OpenCode, через API — только paid/Go | индивидуально по каждой free-модели (см. ниже) | индивидуально |
| NVIDIA NIM Free Endpoint | без явного RPD, фактически ограничен screening'ом | **ввод и вывод записываются** и идут на улучшение продуктов и моделей | да |
| Cerebras | $5 кредитов, истекают через 30 дней; gpt-oss-120b — 5 RPM | как у провайдера | — |
| Mistral | free mode **не даёт API** (402, code 2314) | — | — |
| Gemini API | free tier с RPD-квотами | unpaid quota: контент используется для улучшения продуктов; paid: логи 30 дней | да (free) |
| Hugging Face Inference | free без кредитов не работает; PRO $2/мес = $2 кредитов | — | — |

## Cloudflare Workers AI — самый чистый по приватности

Документация «Data usage» прямо обещает:

> Zero data retention: Workers AI processes Customer Content only for as long as
> needed to provide the service. For standard inference requests that do not
> invoke a stateful feature, Cloudflare does not retain inputs or outputs
> after they are no longer needed to process the request and deliver the
> response.
>
> No training: Cloudflare does not use Customer Content processed by Workers AI
> to train AI models.

Исключения — только то, что сам пользователь включил: R2/KV/Durable Objects/
Vectorize, логирование и кэш в AI Gateway, асинхронные и batch-функции.

Бесплатно: 10 000 нейронов в сутки на любом аккаунте, сброс в 00:00 UTC,
дальше $0.011 за 1 000 нейронов (Workers Paid).

Проблема: **почти все свежие модели требуют платёжный метод.** В списке
`@cf/...` платные — `kimi-k2.6`, `kimi-k2.7-code`, `glm-5.2`, `glm-5.3`,
`glm-5.3-flash`, `deepseek-v4-flash/pro`, `deepseek-v4.1-flash`,
`llama-3.1-8b`, `llama-3.2-{1b,3b,11b-vision}`, `llama-3.3-70b`,
`llama-3.1-70b`, `mistral-7b-instruct-v0.1`, `mistral-small-3.1-24b`,
`deepseek-r1-distill-qwen-32b`, `inkling-2-small`.

Бесплатные (среди интересных):

| Модель | Нейронов / M input | Нейронов / M output |
|---|---|---|
| `@cf/openai/gpt-oss-120b` | 31 818 | 68 182 |
| `@cf/openai/gpt-oss-20b` | 18 182 | 27 273 |
| `@cf/qwen/qwen3.8-27b` | 40 909 | 290 909 |
| `@cf/qwen/qwen3-30b-a3b-fp8` | 4 625 | 30 475 |
| `@cf/qwen/qwen2.5-coder-32b-instruct` | 60 000 | 90 909 |
| `@cf/meta/llama-4-scout-17b-16e-instruct` | 24 545 | 77 273 |
| `@cf/nvidia/nemotron-3-120b-a12b` | 45 455 | 136 364 |
| `@cf/google/gemma-4-26b-a4b-it` | 9 091 | 27 273 |
| `@cf/zai-org/glm-4.7-flash` | 5 500 | 36 400 |
| `@cf/ibm-granite/4.0-h-micro` | 1 542 | 10 158 |
| `@cf/swiss-ai/apertus-v1.5-8b` | — | — |
| `@cf/utter-project/eurollm-9b-it` | — | — |

Зрение бесплатно: `@cf/moondream/moondream3.1-9B-A2B` (27 273 input / 90 909
output), `@cf/llava-hf/llava-1.5-7b-hf`.

10 000 нейронов в сутки — это, например, ~314k input-токенов на gpt-oss-120b
или ~1.5M input-токенов на qwen3-30b. Немного, но на ежедневные сообщения
компаньона хватает.

## Groq — быстрый, с ZDR-поддержкой

«Your Data in GroqCloud»:

> By default, Groq does not retain customer data for inference requests.
> Customer data (inputs, outputs, and related state) is only retained in two
> cases: [фичи, требующие состояния] и [troubleshooting / расследование
> абьюза]. These logs are retained for up to 30 days ... You may opt out of
> this storage in Data Controls settings.

В таблице продуктов inference-эндпоинты помечены `ZDR Eligible: Yes`.

Бесплатные лимиты (Free Plan) по моделям:

| Модель | RPM | RPD | TPM | TPD |
|---|---|---|---|---|
| `openai/gpt-oss-120b` | 30 | 1 000 | 8K | 200K |
| `openai/gpt-oss-20b` | 30 | 1 000 | 8K | 200K |
| `qwen/qwen3.8-27b` | 30 | 1 000 | 8K | 200K |
| `openai/gpt-oss-safeguard-20b` | 3 | 1 000 | 2K | 200K |
| `whisper-large-v3` | 20 | 2 000 | — | — |
| `canopylabs/orpheus-*` | 10 | 100 | 1.2K | 3.6K |
| `meta-llama/llama-prompt-guard-2-*` | 30 | 14.4K | 15K | 500K |

Бесплатно доступны также `moonshotai/kimi-k2-instruct`, `llama-3.3-70b-versatile`,
`llama-4-scout/maverick`, `gemma2-9b-it` — по ним лимиты на странице не
приведены, но они в enum API.

## OpenRouter — `:free` и ZDR

Free-варианты (`ID` с суффиксом `:free`) сейчас: `nvidia/nemotron-3.5-super-vl`,
`nvidia/nemotron-3.5-lightning`, `nvidia/nemotron-3-ultra-550b-a55b`,
`nvidia/nemotron-3-nano-omni-30b-a3b-reasoning`, `google/gemma-4-26b-a4b-it`,
`google/gemma-4-31b-it`, `baidu/ernie-5.5-flash-preview`,
`liquid/lfm-3-1.7b`, `particle-ai/particle-1`, `recursive/flint-v1.0`.

Лимиты: 20 RPM всегда; 50 RPD, если за всё время куплено меньше $10 кредитов,
и 1 000 RPD, если куплено ≥ $10 (одноразовая покупка поднимает суточный лимит
навсегда). Есть роутер `openrouter/free`, который сам подбирает free-модель под
задачу (в том числе умеющую в зрение).

Приватность у OpenRouter разложена на три уровня: **ZDR** (нет рутинного
хранения), **Safety Retention** (хранение только для предотвращения абьюза, не
для обучения), **No Retention and Training** (хранят и могут обучать). ZDR
включается per model group в privacy settings / guardrails. Единственное
исключение из ZDR — CSAM: такой контент может удерживаться для human review и
передачи по закону.

## OpenCode Zen — free-модели с индивидуальной политикой

Free-модели Zen (доступны в самом OpenCode; из внешних клиентов — только
paid-модели или Go):

| Модель | Retention |
|---|---|
| DeepSeek V4.1 Flash | **zero-retention**, без обучения |
| Hy4 flash | **zero-retention**, без обучения |
| Beam | без обучения, хранит 30 дней «for safety reasons» |
| MiMo-V2.6-Flash, Nemotron 3.5 Lightning, Nemotron 3.5 Super VL, Big Pickle, Tidepool Alpha, Seaglass Alpha, Iceman, Flint 40B | «collect feedback and improve the model» — то есть обучение есть |
| Jev 1.13 Free | без уточнений |

То есть zero-retention в Zen есть, но только у двух моделей. Скрыть free-модели
можно через `OPENCODE_DISABLE_FREE_MODELS=1`.

Платный OpenCode Go ($10/мес, Go Plus $40/мес) даёт API-ключ и работает как
обычный провайдер; в разделе Privacy заявлено «Zero retention by default, with
some exceptions».

## NVIDIA NIM: почему шлюз возвращал 429 при 13 ключах

Разбор 01.12.2026 по живым логам шлюза (`/root/LLMflare`, ветка
`chatbox/nvidia-upstream-key-pool`).

### Что показали данные

| Наблюдение | Значение |
|---|---|
| 819 ответов 429 и 1641 ответ 529 за всё время работы | почти все — по `moonshotai/kimi-k3.1-pro` |
| `upstream_key_windows`: 1–2 запроса в минуту на ключ при лимите пула 38 | наш собственный RPM-лимит не при чём |
| Один и тот же короткий запрос на 8 разных ключей в один момент | 4×200, 1×429, 3×529 |
| Тот же ключ через минуту | снова 200 |

То есть состояние принадлежит **ключу (и шарду за ним)**, а не запросу и не
нашему счётчику. Ротация ключей — правильный ответ, но шлюз её не делал.

### Две ошибки в пуле

1. **529 не ротировался вообще.** В коде ротация стояла только на 429; любой
   другой статус возвращался клиенту как есть. Проверено: в тот же момент
   другой ключ отвечал 200.
2. **На 429 шлюз ждал окно RPM (до 60 с) на том же ключе.** Вместо того чтобы
   сразу взять другой ключ, запрос сначала «отлеживал» паузу. Бюджет ожидания
   150 с при 60-секундных паузах — это 2–3 попытки вместо ротации по всем
   13 ключам, после чего клиент получал 429.

Плюс мелочь: `markCooldown` писал запись в KV с фиксированным TTL 180 с, даже
если cooldown был длиннее, — длинная пауза терялась и «горячий» ключ
возвращался в строй раньше времени.

### Исправление (коммит `f46fc13` в LLMflare)

- 429 и 529 считаются «ключ занят»: ключ уходит в cooldown, а пул **сразу**
  берёт другой ключ, если он доступен;
- cooldown по умолчанию: 5 с для 429, 10 с для 529 (у NIM отказ живёт секунды,
  а не минуты — длинная пауза глушила весь пул целиком);
- если доступных ключей нет — ждём освобождения первого из них;
- TTL записи cooldown теперь покрывает всю паузу;
- повторный запрос после обрезки изображений тоже уходит в ротацию, а не
  возвращает 529 клиенту;
- если все ключи перегружены — честный 503 `upstream_overloaded`, а не 429.

### Проверка

| Нагрузка | До правки | После |
|---|---|---|
| 12 параллельных запросов | 10×200, 2×429, 137 с | **12×200**, 60 с |
| 16 параллельных запросов | — | **16×200**, 35 с |
| 20 параллельных запросов | — | **20×200**, 46 с |

Тесты шлюза: 106 passed (добавлены 4: ротация на 529, мгновенная ротация на
429 без `Retry-After`, 503 при полном перегрузе, TTL cooldown).

### Смежная находка

`mistralai/mistral-large-4-1t-a52b` в каталоге NIM есть (1T, 52B active), но
на NSFW отказывает 3/3, а ответ на безобидный запрос уходит целиком в
`reasoning_content` (`content=null` при `max_tokens=400`). В One AI эта модель
тоже есть в free-полосе — но это тот же самый NIM, то есть те же отказы.

## Рекомендация для компаньона

Порядок по «бесплатно + приватно + надёжно»:

1. **Cloudflare Workers AI** как основной бесплатный backend: явный ZDR и
   запрет обучения, 10k нейронов/сутки, есть зрение. Минус — на бесплатном
   тарифе доступны только старые/средние модели (gpt-oss-120b, qwen3.8-27b,
   nemotron-3-120b, moondream).
2. **Groq** как быстрый текстовый backend: gpt-oss-120b, 30 RPM / 1000 RPD,
   ZDR-eligible. Для картинок Groq не подходит.
3. **OpenRouter free** — запасной вариант с ZDR-флагами и бесплатным nemotron
   VL (тот же Nemotron, что и в NVIDIA, но без записи на обучение).
4. **NVIDIA NIM** оставить для зрения и там, где нужен Nemotron 3.5 Super VL
   именно от NVIDIA, помня про запись вводов/выводов.

Ограничение по NSFW: у Groq, Cloudflare и OpenRouter есть свои Acceptable Use
Policy с запретом порнографии, поэтому «бесплатный провайдер» не решает задачу
NSFW-пробы — там нужен локальный NIM (`nim_type_run_anywhere`) или self-hosted.
