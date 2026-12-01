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
