# Нелокальные abliterated / uncensored модели: что доступно и за что

Собрано 01.12.2026. Задача: найти в интернете (не локально) бесплатные или
дешёвые варианты abliterated/uncensored-моделей, которые можно подключить к
компаньону.

Короткий вывод: **бесплатного нелокального варианта с нормальным API и
abliterated-моделями нет.** Есть три близких варианта:

1. **Hugging Face Spaces с ZeroGPU** — реально бесплатно, но это чужие
   демо-приложения, а не API: нестабильны, живут на общей квоте, у части
   Spaces есть `api_name`, но тариф и очередь — HF ZeroGPU.
2. **NanoGPT** — 28 uncensored/abliterated моделей с нормальным
   OpenAI-совместимым API, но это pay-as-you-go, а не free.
3. **Chutes** — uncensored-модели с TEE (доверенное исполнение), тоже
   pay-as-you-go, free tier нет.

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

Для постоянного backend с uncensored-поведением есть два разумных пути:

1. Платный, но копеечный: NanoGPT (`$0.12–0.40` за 1M) или Chutes
   (`$0.04–0.25` за 1M) — подключается к шлюзу тем же кодом, что и NVIDIA,
   с ротацией ключей и учётом запросов.
2. Локально: скачать GGUF-веса (`huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF`
   и подобные) и гонять через llama.cpp/ollama на VPS. Это дешевле любого
   API, но GPU на VPS сейчас не арендован.

Отдельно: любой из этих путей не отменяет ToS самих провайдеров — у Chutes и
NanoGPT есть собственные правила о контенте, а NVIDIA, Groq, Cloudflare и
OpenRouter прямо запрещают порнографию.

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
