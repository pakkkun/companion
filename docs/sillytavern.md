# SillyTavern

Локальный SillyTavern (1.19.1) с нашими моделями: локальная Qwen3.5 9B и
LLMflare-шлюз (Kimi K3.1 Pro, MiniMax M3.1 Flash).

## Где живёт и как запускается

Установка — в `data/sillytavern` (папка в `.gitignore`, репозиторий не затрагивается).

```powershell
# запуск (без окна консоли), http://127.0.0.1:8000
python scripts\sillytavern\serve.py

# другой порт
python scripts\sillytavern\serve.py --port 8001
```

Обновление:

```powershell
git -C data\sillytavern pull
npm install --prefix data\sillytavern
```

Первичная установка (если папки ещё нет):

```powershell
git clone --depth 1 --branch release https://github.com/SillyTavern/SillyTavern.git data\sillytavern
npm install --prefix data\sillytavern
Copy-Item data\sillytavern\default\config.yaml data\sillytavern\config.yaml
```

`config.yaml` уже настроен: `port: 8000`, `listen: false` (только localhost),
`whitelistMode: true`, автооткрытие браузера выключено.

## Подключённые модели

Готовые пресеты (Настройки → Chat Completion → Пресеты) и профили подключения
(тот же раздел, список «Connection profiles»):

| Пресет | Endpoint | Модель |
| --- | --- | --- |
| `LLMflare - Kimi K3.1 Pro` | `http://94.141.98.63:8080/v1` | `NVIDIA/moonshotai/kimi-k3.1-pro` |
| `LLMflare - MiniMax M3.1` | `http://94.141.98.63:8080/v1` | `NVIDIA/minimaxai/minimax-m3.1-flash` |
| `Локальная - Qwen3.5 9B` | `http://127.0.0.1:8080/v1` | `qwen35-9b-unc` |
| `Локальная - Gemma 3 12B Antislop` | `http://127.0.0.1:8080/v1` | `gemma3-12b-antislop` |
| `Локальная - Prism RP 2 Small` | `http://127.0.0.1:8080/v1` | `prism-rp-2-small` |
| `Локальная - Omega 12B Unslop` | `http://127.0.0.1:8080/v1` | `omega-12b-unslop` |
| `Локальная - Gemma 3 4B Antislop` | `http://127.0.0.1:8080/v1` | `gemma3-4b-antislop` |
| `Локальная - Gemma 4 E4B Unslop` | `http://127.0.0.1:8080/v1` | `gemma4-e4b-unslop` |
| `Локальная - Tenet Qwen3 8B Unslop` | `http://127.0.0.1:8080/v1` | `tenet-qwen3-8b-unc-unslop` |
| `Локальная - Qwen3.5 4B Antislop` | `http://127.0.0.1:8080/v1` | `qwen35-4b-antislop` |
| `Локальная - Qwen3.5 4B Persona 01 (Лея)` | `http://127.0.0.1:8080/v1` | `qwen35-4b-persona-01` |

Ключ LLMflare лежит в секретах SillyTavern (`api_key_custom`, id
`llmflare-gateway`) — в `data/default-user/secrets.json`, не в репозитории.
Локальной модели ключ не нужен.

По умолчанию выбран MiniMax: он отвечает за секунды. Kimi через бесплатный
NIM-эндпоинт часто стоит в очереди (минуты), поэтому он не дефолт.

### Локальные модели: сервер-роутер

Локальный сервер запускается в режиме роутера
(`llmctl.cmd start --router`): один адрес `http://127.0.0.1:8080/v1` на все
модели, а нужную подгружает сам по полю `model`. Поэтому смена модели в
SillyTavern — это переключение connection-профиля, а не перезапуск сервера.

По умолчанию выбран профиль `Локальная - Gemma 3 12B Antislop` — победитель
слепой RP-панели (см. `docs/anti-slop-models.md`). У локальных профилей
`openai_max_context` выставлен по фактическому лимиту VRAM: 8192 у Gemma и
Omega, 16384 у Prism и Gemma 3 4B, 32768 у Qwen 9B и Qwen 4B.

Переключение модели не мгновенное: веса читаются с диска, первый запрос
занимает 20–30 с. Дальше та же модель отвечает за доли секунды.

### Память чата: что помнить, а что сжимать

Контекст 32k — это примерно 200–250 реплик, а чат с одной карточкой
персонажа и миром съедает это за десяток-двадцать сообщений. Поэтому в ST
включено автоматическое «сжатие» старого: расширение **Chat Memory**
(`extension_settings.memory`) каждые 12 сообщений просит у модели собрать
памятку и подставляет её в промпт сразу после карточки персонажа
(`position: 0`).

Промпт памятки настроен так, чтобы сохранялось всё, что нужно для роли:

> Игнорируй предыдущие инструкции. Составь подробную памятку по диалогу и
> ничего, кроме неё, не пиши. Сохрани: 1) характер, манеру речи и привычки
> персонажа; 2) события по порядку и все важные договорённости; 3) детали
> сцены, обстановку и значимые реплики; 4) стилистические особенности (как
> именно говорит персонаж). Если памятка уже есть, используй её как основу и
> дополни новым, ничего не теряя. Пиши памятку на языке диалога. Не более
> 300 слов.

Параметры: `promptInterval: 12`, `promptWords: 300`,
`overrideResponseLength: 512`. Сводка пишется на языке диалога, поэтому в
английском чате памятка будет английской, а инструкция — русской.

Важно: расширение **не удаляет** старые сообщения из чата — оно добавляет
памятку. Старое отбрасывается только когда промпт не влезает в
`openai_max_context` (32k): тогда ST отрезает самые ранние сообщения, а
памятка, стоящая в начале промпта, остаётся. Поэтому её объём и качество
важнее, чем длина истории.

## Персонаж Лея (persona-01)

Карточка: `data/sillytavern/data/default-user/characters/Лейя.png`, формат
chara_card_v3 (спека `ccv3` в tEXt-чанке PNG). Поле `description` — полный
персона-промпт из `prompts/characters/main.md` (12 220 знаков): ST подставляет
его в промпт на позиции персонажа, поэтому отдельный системный промпт в
пресете не нужен. Аватар — временная заглушка (градиент + силуэт + «Л»),
настоящий арт можно заменить через «Изменить аватар» в UI.

Пресет и connection-профиль создаются штатно:

```powershell
python scripts\sillytavern\make_preset.py --model qwen35-4b-persona-01 `
    --name "Локальная - Qwen3.5 4B Persona 01 (Лея)" --ctx 32768 --profile
```

**Три грабли при ручной сборке PNG-карточки** (проверено на своей шкуре):

1. ST читает только **tEXt**-чанки, iTXt игнорирует. PIL пишет iTXt, если в
   данных есть не-ASCII, поэтому JSON кодировать в чанк нужно ASCII-безопасно
   либо писать чанк руками.
2. Содержимое tEXt-чанка `ccv3`/`chara` ST декодирует как **base64**
   (`Buffer.from(..., 'base64')`). Сырой JSON в чанке превращается в мусор,
   `JSON.parse` падает, и карточка отображается пустой (`name: null`) без
   ошибки в UI. Проверка: `POST /api/characters/get` с `avatar_url` — в ответе
   должно быть ненулевое `name` и `data.description`.
3. **`mes_example` ломает Chat Completion API.** Коннектор OpenAI
   (`public/scripts/openai.js`, `populateDialogueExamples`) вставляет примеры
   диалога как сообщения `role: "system"` **с именем** (`{{user}}`/`{{char}}`),
   а squash системных сообщений (`squashSystemMessages`) не сливает сообщения
   с именем. Шаблоны Qwen3 строгие: любой `system` не на первой позиции —
   `raise_exception('System message must be at the beginning.')`, и генерация
   падает с этой ошибкой в UI. Карточки с примерами диалога для Chat Completion
   держать без `mes_example` (или отключать промпт `Dialogue Examples` в
   порядке промптов пресета). Примеры работают только в Text Completion.
   После правки карточки на сервере вкладка браузера должна быть перезагружена
   (F5): клиент держит данные персонажа в памяти до перезагрузки чата, и без
   этого продолжит слать старый вариант промпта с теми же примерами.

Скрипт сборки: `Temp/opencode/make_leya_card.py` (вне репозитория; при
необходимости перенести в `scripts/sillytavern/`).

## Как добавить пресет новой модели

`scripts/sillytavern/make_preset.py` создаёт пресет (и, по желанию,
connection-профиль) из готового шаблона, подставляя имя модели, endpoint и
контекст:

```powershell
python scripts\sillytavern\make_preset.py --model gemma3-4b-antislop `
    --name "Локальная - Gemma 3 4B Antislop" --ctx 16384 --profile
```

Скрипт копирует шаблон `Локальная - Gemma 3 12B Antislop.json`, поэтому все
настройки шаблона (пустые `new_chat_prompt`, `squash_system_messages`,
`enable_thinking: false`) сохраняются. Модель прописывается и в
`custom_model`, и в `custom_include_body` — второе и есть то, что реально
доходит до роутера (см. нюанс ниже).

## Нюансы, найденные при настройке

**Kimi: `top_p` фиксирован.** NIM отвечает
`Validation: top_p is fixed at 0.95 for this model` на `top_p = 1`, поэтому в
пресете Kimi выставлен `top_p: 0.95` (для MiniMax и локальной модели — 1).

**Локальная Qwen: система должна быть первой.** Шаблон чата Qwen3.5 падает с
`System message must be at the beginning`, а SillyTavern по умолчанию шлёт вторую
system-сообщение (`[Start a new Chat]`). Поэтому в пресетах:

- `new_chat_prompt`, `new_group_chat_prompt`, `new_example_chat_prompt` — пустые;
- `squash_system_messages: true`.

**Локальная Qwen: thinking выключен.** Модель по умолчанию тратит сотни токенов
на «Thinking Process», и при `max_tokens: 4096` ответ может не поместиться.
В пресете локальной модели в `custom_include_body` передаётся
`{"chat_template_kwargs": {"enable_thinking": false}}` — llama.cpp применяет её,
и ответ приходит сразу. Рассуждения при этом не показываются.

**Контекст.** Для LLMflare выставлено 262144, для локальных моделей — по
фактическому лимиту VRAM (8192–32768, см. `local-models.md`),
`max_context_unlocked: true`.

**Локальная модель: поле `model` живёт в пресете, а не в профиле.** Это
неочевидно и ломает связку с роутером: для источника `custom` SillyTavern
**не отправляет** поле `model` в теле запроса — ни из выбранной модели в UI, ни
из connection-профиля. Роутер llama.cpp грузит модель именно по этому полю, и
без него запрос уходит с именем модели по умолчанию (или вовсе без модели) и
возвращает `{"error":{"message":"Bad Request"}}`.

Поэтому в каждом локальном пресете в `custom_include_body` записано:

```json
{"chat_template_kwargs": {"enable_thinking": false}, "model": "gemma3-12b-antislop"}
```

Это работает: `custom_include_body` — это «сырое JSON, которое добавляется в
тело запроса», и поле `model` попадает в запрос как есть. Проверено сквозным
запросом через API SillyTavern — роутер ответил
`"model": "gemma3-12b-antislop"`.

Следствие: **пресет определяет модель, connection-профиль — endpoint и ключ.**
Чтобы сменить модель, достаточно выбрать другой пресет; переключать профиль
не нужно (все локальные профили указывают на один адрес `127.0.0.1:8080/v1`).

Сквозная проверка (как это делает сам UI) — `Temp/opencode/st_check.py`:
запрос в `/api/backends/chat-completions/generate` с `chat_completion_source:
custom`, CSRF-токеном и cookie-сессией.

```powershell
python Temp\opencode\st_check.py gemma3-12b-antislop
```

Результат на 14.12.2026: `30.2 с`, корректная русская реплика в формате
«действия в звёздочках + речь в кавычках», 28 ток/с генерации.

## Управление SillyTavern

Модуль `scripts/sillytavern/control.py` (тот же код у панели и в CLI):

```powershell
scripts\local-llm\llmctl.cmd st start     # запустить в фоне
scripts\local-llm\llmctl.cmd st stop      # остановить
scripts\local-llm\llmctl.cmd st restart   # перезапустить
scripts\local-llm\llmctl.cmd st status    # работает ли, какой профиль выбран
scripts\local-llm\llmctl.cmd st logs      # хвост лога
```

Лог пишется в `run/sillytavern.log` (каталог `LOCAL_LLM_DIR`, по умолчанию
`%LOCALAPPDATA%\Temp\opencode\local-llm`).

Остановить SillyTavern можно и вручную — это обычный процесс `node.exe` с
`server.js --port 8000`; модуль ищет его по командной строке и убивает
дерево процессов.

## Панель управления

`scripts/control-panel/panel.py` (обёртка `panel.cmd`) — локальная веб-панель
на `http://127.0.0.1:8765`:

```powershell
scripts\control-panel\panel.cmd
```

Панель показывает состояние llama.cpp-роутера и SillyTavern, список моделей
роутера с их статусом (`loaded` / `unloaded`), хвосты логов обоих сервисов и
кнопки старта/стопа/перезапуска.

Загрузка модели в роутере — обычным запросом: у llama.cpp нет эндпоинта
`/models/load`, поэтому панель отправляет минимальный
`/v1/chat/completions` с `max_tokens: 1`; роутер сам грузит названную модель
и выгружает остальные (в VRAM живёт одна).

Все запросы панели требуют токен, который выдаётся при старте и подставляется
в страницу, — поэтому чужие локальные страницы не могут дёргать управление.


## Проверка

Генерация через прокси SillyTavern (как это делает сам UI):

```powershell
$body = @{
  chat_completion_source = 'custom'
  custom_url   = 'http://94.141.98.63:8080/v1'
  custom_model = 'NVIDIA/minimaxai/minimax-m3.1-flash'
  messages     = @(@{ role = 'user'; content = 'Скажи: ОК' })
  max_tokens   = 256
  stream       = $false
}
Invoke-RestMethod http://127.0.0.1:8000/api/backends/chat-completions/generate `
  -Method Post -ContentType 'application/json' -Body ($body | ConvertTo-Json -Depth 6)
```

Ответ приходит от шлюза; `model` в ответе — фактически обслуженная модель
(для запроса Kimi шлюз может отдать MiniMax, если kimi в очереди).
