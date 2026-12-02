# Долгие ретраи в самом OpenCode

Задача: чтобы агент в OpenCode не падал, когда провайдер временно недоступен
(«Service temporarily overloaded», 529, 429), а ждал часами и продолжал работу без пользователя.

## Что оказалось встроено в OpenCode

Ретраи живут в `packages/core/src/model-retry.ts` (в бинарнике — минифицированный чанк
`route-…` / `model-retry`):

```ts
const schedule = Schedule.max([
  Schedule.min([Schedule.exponential("2 seconds"), Schedule.spaced("10 seconds")]),
  Schedule.recurs(10),          // <- жёсткий потолок: 10 попыток
])
```

Итог: **11 попыток (10 ретраев) суммарно за ~84 секунды**, после чего сессия падает.
Для «no network path» (ENOTFOUND/EAI_AGAIN/…) существует отдельное окно в 1 час, но для
HTTP-ошибок провайдера его нет.

Классификация `isRetryable`: `RateLimit`, `ProviderInternal`, `Transport`, `UnknownProvider` —
ретраятся; `Authentication`, `Quota`, `ContentPolicy`, `InvalidRequest`, `Timeout` — нет.
`ProviderInternal` считается retryable в том числе для статусов 503 и 529.

## Основной механизм: плагин `session.http.response`

Ключевая находка: в OpenCode есть runtime-хук `session.http.response` (`packages/core/src/session/model-request.ts`),
который оборачивает **каждый** HTTP-запрос к провайдеру. Событие:
`{ sessionID, agent, model, kind, request, response }`, где `response` — изменяемое поле.

Плагин переотправляет запрос сам, пока статус ответа retryable (408/409/425/429/500/502/503/504/529),
и отдаёт OpenCode успешный ответ. Ретрай происходит **ниже** встроенной политики, поэтому
встроенный потолок в 10 попыток не применяется: OpenCode видит одну попытку, которая ждёт.

Файл: `scripts/opencode/long-retry.js` → устанавливается в
`%USERPROFILE%\.config\opencode\plugin\long-retry.js`
(каталог `plugin` внутри конфиг-директории OpenCode сканируется автоматически; сервер
подхватывает файл сам, рестарт не нужен).

Что делает плагин:

- переотправляет запрос с телом, сохранённым до первой отправки;
- ждёт по лестнице: 15 с → 30 с → 1 мин → 2 мин → 5 мин → 10 мин → 30 мин → далее 1 час;
  счётчик attempt общий для пары «сессия + модель», поэтому паузы растут и после
  переподключения, а не начинаются заново;
- по умолчанию ретраит **без ограничения** количества попыток — до отмены запроса
  пользователем; ограничение задаётся `OPENCODE_LONG_RETRY_MAX_ATTEMPTS` (0/не задано — без
  лимита);
- permanent-ошибки (400/401/403/404) не ретраятся: они проходят без изменений;
- второй слой — хук `session.retry`, растягивающий паузу для сбоев вне HTTP-пути;
- пишет журнал в `%USERPROFILE%\.config\opencode\plugin\long-retry.log` (ротация при 1 МБ).

Переменные окружения:

| Переменная | Смысл |
| --- | --- |
| `OPENCODE_LONG_RETRY_DELAY_MS` | фиксированная пауза вместо лестницы (для проверок) |
| `OPENCODE_LONG_RETRY_MAX_ATTEMPTS` | лимит попыток на пару «сессия + модель»; 0 — без лимита |
| `OPENCODE_LONG_RETRY_LOG` | путь к журналу |

## Почему не патч бинарника

Первоначально лимит попыток пытались поднять length-preserving патчем бинарника
(`scripts/opencode/patch_cli_retry.py`): `jg(10)` → `jg(99)` в минифицированном
`Schedule.recurs(10)`.

**Патч не работает.** Bun-standalone исполняет скомпилированный байткод, а найденный
JS-текст лежит рядом как source-map. Контрольные эксперименты:

- `2 seconds` → `8 seconds` в том же выражении: первая пауза осталась ~1,9 с;
- `jg(10)` → `jg(9)`: число попыток осталось прежним;
- при этом патч строки `--help` («OpenCode command line interface») **изменил** вывод — то есть
  строковые константы в пуле патчатся, а исполняемый код — нет.

Поэтому `patch_cli_retry.py` больше не нужен; обе копии CLI возвращены к оригиналу
(бэкап `.bak-retry` рядом с файлом, откат — `--restore`). Staged-копия под
`%APPDATA%\ai.opencode.desktop\cli\2.4.3-x64\` заблокирована, пока открыт OpenCode Desktop,
поэтому откат выполняется фоновой утилитой с `--wait-restore` после закрытия Desktop.

## Проверка

Тест-стенд: `Temp\opencode\retrybench` (фейковый провайдер отвечает 529
`Service temporarily overloaded`, отдельный конфиг и лог плагина).

```powershell
$bench="$env:LOCALAPPDATA\Temp\opencode\retrybench"
$env:OPENCODE_CONFIG="$bench\opencode.json"
$env:OPENCODE_LONG_RETRY_DELAY_MS="2000"     # ускоренная проверка
$env:OPENCODE_LONG_RETRY_LOG="$bench\plugin.log"
$env:XDG_CONFIG_HOME="$bench\xdg-config"; $env:XDG_DATA_HOME="$bench\xdg-data"
& "$env:APPDATA\ai.opencode.desktop\cli\2.4.3-x64\opencode-cli.exe" run --standalone --model fake/gpt-fake "hello"
Get-Content "$bench\plugin.log"
```

Наблюдаемая картина: `http retry model=… status=529 attempt=N delay=…ms url=…` на каждой
переотправке; после успеха — обычный ответ модели, а встроенный счётчик ретраев OpenCode
не показывает ни одной записи (`retrying (attempt N)` отсутствует).

Отдельная проверка восстановления (`Temp\opencode\bench_recover.py`): фейковый провайдер
отдаёт 529 первые 5 запросов, затем 200. Ожидание — агент получает ответ `pong`, встроенных
ретраев 0.

Живая проверка в OpenCode Desktop (шлюз LLMflare, модель `nvidia/moonshotai/kimi-k3.1-pro`):

```
http retry model=llmflare/nvidia/moonshotai/kimi-k3.1-pro status=529 attempt=1 delay=15000ms url=http://94.141.98.63:8080/v1/chat/completions
http retry model=llmflare/nvidia/moonshotai/kimi-k3.1-pro status=529 attempt=2 delay=30000ms url=http://94.141.98.63:8080/v1/chat/completions
```

До установки плагина те же 529 приводили к `Failed to drain Session` — сессия падала.

## Что не покрыто

- **One-shot вызовы** (заголовок сессии, компакция): у них отдельный лимит в 3 попытки
  (`retryOneShot`), хук `session.retry` там не вызывается. HTTP-слой покрывает и их, если
  провайдер отвечает статусом, а не обрывает соединение.
- **Ошибки вне классификации `isRetryable`** (401/403/402/политика контента) — осознанно не
  ретраятся: повтор их не исправит.
- Фраза **«returned headless»** не найдена ни в бинарнике OpenCode, ни в исходниках шлюза
  LLMflare, ни в его D1-журналах; в OpenCode есть только `chatgpt-headless` (метод OAuth) и
  Chrome/playwright-контексты. Если такая ошибка приходит от провайдера с 5xx/429 — она
  попадёт в `ProviderInternal`/`RateLimit` и будет отретраена по общей политике.

## Ссылки

- `scripts/opencode/long-retry.js` — плагин.
- `scripts/opencode/patch_cli_retry.py` — утилита патча/отката (патч признан бесполезным).
- `Temp/opencode/retrybench/` — тест-стенд.
- `docs/free-providers.md` — про 429/ротацию ключей NVIDIA на стороне шлюза.
