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
Omega, 16384 у Prism, 32768 у Qwen 9B.

Переключение модели не мгновенное: веса читаются с диска, первый запрос
занимает 20–30 с. Дальше та же модель отвечает за доли секунды.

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
