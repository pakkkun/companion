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
- ждёт по лестнице: 10 с → 20 с → 30 с → 1 мин → 1,5 мин → 2 мин → 3 мин → далее 5 мин
  (потолок — 5 минут, а не час: провайдер, который починился, подхватывается за минуты);
- `Retry-After` провайдера трактуется как **минимум**, а не как замена лестницы: если шлюз
  просит ждать дольше — ждём дольше, но короткая подсказка не превращает лестницу в вечные
  5 секунд;
- если последняя попытка была больше 10 минут назад, лестница начинается заново — долгая
  авария не оставляет все последующие ретраи на потолке;
- счётчик attempt общий для пары «сессия + модель», поэтому паузы растут и после
  переподключения, а не начинаются заново;
- по умолчанию ретраит **без ограничения** количества попыток — до отмены запроса
  пользователем; ограничение задаётся `OPENCODE_LONG_RETRY_MAX_ATTEMPTS` (0/не задано — без
  лимита);
- permanent-ошибки (400/401/403/404) не ретраятся: они проходят без изменений;
- второй слой — хук `session.retry` для сбоев вне HTTP-пути; там паузы короткие
  (5 с → 10 с → 20 с → 30 с), потому что OpenCode разрешает лишь несколько таких попыток, и
  длинная пауза добавляла бы только тишину;
- пишет журнал в `%USERPROFILE%\.config\opencode\plugin\long-retry.log` (ротация при 1 МБ);
- **цикл ретраев живёт внутри окна клиента**: хук `session.http.response` — это middleware
  HTTP-запроса, а таймаут ожидания заголовков в OpenCode накрывает весь middleware. Цикл
  плагина обязан уложиться в это окно, иначе клиент сообщает «Timed out waiting for response
  headers» и убивает сессию. Поэтому плагин:
  - запоминает момент отправки запроса (хук `session.http.request`);
  - берёт окно из настройки провайдера `headerTimeout` (по умолчанию 300 с, сейчас 30 мин) и
    заканчивает цикл за 15 с до его конца;
  - отдаёт последний retryable-ответ обратно, чтобы встроенная политика OpenCode открыла новое
    окно, вместо того чтобы умереть по таймауту;
  - ограничивает собственные `fetch` тем же дедлайном.

Переменные окружения:

| Переменная | Смысл |
| --- | --- |
| `OPENCODE_LONG_RETRY_DELAY_MS` | фиксированная пауза вместо лестницы (для проверок) |
| `OPENCODE_LONG_RETRY_RAMP_MS` | своя лестница через запятую, например `10000,30000,60000` |
| `OPENCODE_LONG_RETRY_MAX_DELAY_MS` | потолок лестницы (по умолчанию 5 мин) |
| `OPENCODE_LONG_RETRY_RESET_MS` | пауза, после которой лестница начинается заново (10 мин) |
| `OPENCODE_LONG_RETRY_MAX_ATTEMPTS` | лимит попыток на пару «сессия + модель»; 0 — без лимита |
| `OPENCODE_LONG_RETRY_SESSION_DELAY_MS` | фиксированная пауза второго слоя |
| `OPENCODE_LONG_RETRY_SESSION_RAMP_MS` | лестница второго слоя через запятую |
| `OPENCODE_LONG_RETRY_MAX_SESSION_DELAY_MS` | потолок второго слоя (по умолчанию 30 с) |
| `OPENCODE_LONG_RETRY_WINDOW_MS` | окно клиента; по умолчанию берётся `headerTimeout` из конфига |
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

## Почему ошибка всё равно доходила до сессии

Два независимых дефекта, каждый из которых ломал ретраи по-своему. Найдено 02.12.2026
после жалобы «всё ещё приходит service temporarily overloaded».

### 1. Хуки в OpenCode живут per-location

Реестр хуков — **location node** (`packages/core/src/plugin/hooks.ts`,
`makeLocationNode`): у каждого рабочего каталога свой `PluginHooks.Service` со своим
списком зарегистрированных хуков. Плагин грузится для каждого location отдельно.

Плагин дедуплицировал регистрации через один слот в `globalThis`. Поэтому setup для
второго каталога вызывал `dispose()` у регистрации **первого** каталога, и у него
`hooks.has("session", "http.response")` становился `false`. OpenCode тогда вообще не
оборачивал запрос (`packages/core/src/session/model-request.ts`: `hasHttpHooks` → `http`),
и ответ провайдера сразу уходил в сессию как ошибка.

Симптом: в журнале плагина ретраи есть, а `Failed to drain Session` с
`AI.Error: Service temporarily overloaded` — тоже есть; они относятся к разным каталогам.
Ровно это и наблюдалось: ретраи шли для `Documents\companion`, а падения — для
`Desktop\universal-modder-main1`.

Исправление: регистрации хранятся в `Map` по ключу «каталог + workspaceID», и setup
заменяет только свою регистрацию. В журнале теперь видно, для какого каталога она жива:

```
setup: session.http.response + session.retry hooks registered location=C:\Users\zer0puck\Documents\companion:?
setup: session.http.response + session.retry hooks registered location=C:\Users\zer0puck\Desktop\universal-modder-main1:?
```

### 2. NVIDIA отдаёт перегрузку как HTTP 503, а шлюз знал только про 529

Прямой запрос к NVIDIA (минуя шлюз) при перегрузке даёт **HTTP 503** с телом:

```json
{"message":"Service temporarily overloaded","type":"Overloaded","code":503}
```

Шлюз LLMflare считал перегрузкой **только 529**, поэтому:

- ключ не ротировался — запрос падал тем же ключом;
- тело NVIDIA уходило клиенту как есть, и OpenCode показывал английский текст
  «Service temporarily overloaded».

Второй путь: NVIDIA иногда кладёт ту же ошибку **внутрь SSE-потока при статусе 200**
(`data: {"error":{"message":"Service temporarily overloaded",...}}`). Статус 200 не
retryable, поэтому ни шлюз, ни плагин ретраить не могли. В D1 такие запросы видны как
статус 200 с нулевым выводом.

Исправление в шлюзе (`/root/LLMflare`, ветка `chatbox/nvidia-upstream-key-pool`):

- `markOverloadResponse()` помечает ответ NVIDIA как отказ по capacity (заголовок
  `x-llm-overloaded: 1`) — по телу `Service temporarily overloaded` / `"type":"Overloaded"`;
- пул считает такой ответ перегрузкой наравне с 529: ротирует ключ, ставит cooldown и
  в конце отдаёт клиенту `503 upstream_overloaded` с `Retry-After` вместо сырого тела NVIDIA;
- `detectStreamedError()` распознаёт перегрузку внутри SSE и превращает её в 503, чтобы
  пул ротировал ключ, а клиент получил retryable-ответ.

Регрессия: `test/overload-retry.test.ts` в шлюзе (3 теста: ротация ключа на 503,
ответ клиенту при исчерпании пула, перегрузка внутри SSE). На старом коде падают все три.

## Почему агент «зависал», хотя сабагенты работали

Жалоба 03.12.2026: «другой агент сильно застрял, хотя его сабагенты работают». В журнале
OpenCode — `Failed to drain Session` с `AI.Error: Timed out waiting for response headers`.

Это **не** HTTP-ошибка: ответа не было вообще, поэтому хук `session.http.response` не
срабатывал, и HTTP-слой плагина не мог помочь. Цепочка:

1. OpenCode ждёт заголовки ответа не дольше `DEFAULT_TIMEOUT_MS = 300_000` мс
   (`packages/core/src/provider.ts`; отдельно можно задать `headerTimeout` в опциях
   провайдера). Настройка `timeout: false` в конфиге снимает потолок на весь запрос, но не на
   фазу «до заголовков».
2. Шлюз LLMflare держит соединение, пока upstream не ответит: до 150 с ожидания свободного
   ключа в пуле (`POOL_MAX_WAIT_MS`), до 60 с Screening-цепочки (`SCREENING_MAX_WAIT_MS`), плюс
   лестница описания выброшенных изображений (до 12 вызовов модели) и сам запрос к NVIDIA без
   потолка на первый байт. Всё это вместе уходит далеко за 300 с.
3. По истечении 300 с OpenCode получает `Timed out waiting for response headers`. Это
   `Transport`-ошибка с кодом `Timeout`, а для таких ошибок встроенная политика даёт **всего
   три ретрая** (`MAX_TIMEOUT_RETRIES = 3` в `packages/core/src/model-retry.ts`): четыре
   попытки по 5 минут — и сессия падает.
4. Сабагенты работали, потому что их запросы были без изображений: без Screening-цепочки и
   без описания картинок шлюз отвечал за секунды.

Итог: тишина в экране на десятки минут, а потом смерть сессии — ровно то, что наблюдалось.

### Исправление 1: бюджет «до первого байта» на стороне шлюза

Клиент, который не дождался заголовков, **не умеет ретраить** такой запрос: встроенная
политика отдаёт его всего три раза. Значит, отвечать должен шлюз — и отвечать статусом, а не
молчанием.

В шлюзе (`/root/LLMflare`, ветка `chatbox/nvidia-upstream-key-pool`, коммит `12e16db`) весь
вызов обёрнут бюджетом первого байта:

- `CLIENT_FIRST_BYTE_BUDGET_MS = 240_000` (ниже 300-секундного лимита клиента) либо
  `firstByteBudgetMs` в настройках провайдера (1 с … 600 с);
- по истечении бюджета upstream отменяется, клиент получает `503 upstream_timeout` с
  `Retry-After: 5` — статус, который и OpenCode, и плагин умеют ретраить;
- бюджет не зависит от того, что upstream уважает отмену: зависший запрос просто
  остаётся позади, а клиент уже получил ответ.

Регрессия: `test/first-byte-budget.test.ts` в шлюзе (2 теста: зависший upstream → 503 с
`Retry-After` и отменённый апстрим; нормальный ответ проходит без изменений).

### Исправление 2: короткие паузы

После того как шлюз отвечает статусом, дальше работает HTTP-слой плагина: он ретраит без
ограничения количества попыток, поэтому сессия переживает любую аварию провайдера. Лестница
пауз укорочена (потолок 5 минут вместо часа), а лестница второго слоя — 30 секунд вместо
часа: встроенная политика всё равно даёт лишь несколько попыток, и длинная пауза там только
добавляла тишины.

### Исправление 3: почему таймаут стал появляться чаще (03.12.2026)

После исправлений 1 и 2 жалоба вернулась: «модель стала значительно чаще проседать в этой
ошибке» (`Timed out waiting for response headers`, «Попытка 3 — повторная попытка»).

Причина — в том, **где** живёт хук OpenCode. В `packages/core/src/session/model-request.ts` хук
`http.response` — это middleware:

```ts
const res = yield* handler(sent)      // сам запрос
const response = new Response(...)
return yield* reply(sent, response)   // хук http.response — уже после ответа
```

А в исполнителе (`packages/ai/src/route/executor.ts`) таймаут ожидания заголовков накрывает
middleware целиком:

```ts
const raw = yield* send.pipe(Effect.timeoutOrElse({ duration: headersLimit, ... }))
```

Значит, **цикл ретраев плагина целиком выполняется внутри 300-секундного окна клиента**. Как
только сумма «ответ шлюза + пауза + следующая попытка» превышает окно, OpenCode обрывает
запрос и сообщает «Timed out waiting for response headers» — а это уже не retryable-статус, а
транспортный таймаут, у которого во встроенной политике всего 3 попытки.

Обе предыдущие правки усилили этот эффект:

- бюджет первого байта в шлюзе (240 с) съедал 240 с из 300 с окна — на ретрай оставалось 60 с;
- новая лестница пауз (10 с → 5 мин) вместо подсказки `Retry-After` (5–10 с) уменьшила число
  попыток, помещающихся в окно.

Итог: окно закрывалось внутри цикла плагина, и сессия падала с таймаутом — чаще, чем раньше.

Исправление: цикл плагина стал **окно-осознанным** (см. выше). Он помнит момент отправки
запроса, знает окно клиента (`headerTimeout` провайдера) и заканчивается за 15 с до его конца,
отдавая последний retryable-ответ обратно — тогда встроенная политика открывает новое окно, и
ошибки-таймаута не возникает вовсе.

Дополнительно окно клиента увеличено до 30 минут (`headerTimeout: 1800000` в опциях провайдера
`llmflare`): с окном в 300 с шлюз успевал съесть его целиком, и места для ретраев не оставалось.
Плагин читает `headerTimeout` из конфига сам, поэтому менять его в коде не нужно.

### Что осталось за рамками

- Сбой соединения **до** любого ответа (обрыв, ECONNRESET, таймаут) остаётся в зоне
  встроенной политики OpenCode: 3 попытки для таймаутов, 10 для прочих транспортных ошибок.
  Плагин может лишь сократить паузы между ними, но не увеличить их число — хук
  `session.retry` вызывается только тогда, когда встроенная политика уже решила ретраить.
  Поэтому шлюз обязан всегда отвечать статусом: это и делает бюджет первого байта.
- Пока окно клиента не кончилось, цикл плагина не отдаёт ответ наружу и встроенная политика
  OpenCode не тратит свои попытки. Когда окно кончилось, ответ уходит в политику: у неё 10
  попыток на запрос, то есть на один запрос агента — примерно 11 окон по 30 минут. Если
  провайдер лежит дольше, окно стоит поднять (`headerTimeout` в опциях провайдера) — плагин
  подстроится сам.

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
http retry model=llmflare/nvidia/moonshotai/kimi-k3.1-pro status=503 attempt=1 delay=10000ms url=http://94.141.98.63:8080/v1/chat/completions
http retry model=llmflare/nvidia/moonshotai/kimi-k3.1-pro status=503 attempt=2 delay=20000ms url=http://94.141.98.63:8080/v1/chat/completions
```

До установки плагина те же 529 приводили к `Failed to drain Session` — сессия падала.

Живая проверка после исправления per-location дедупа: ретраи идут для обоих каталогов,
падений `Failed to drain Session` в `opencode.log` нет:

```
18:07:33 setup: … hooks registered location=C:\Users\zer0puck\Documents\companion:?
18:07:33 setup: … hooks registered location=C:\Users\zer0puck\Desktop\universal-modder-main1:?
18:24:32 http retry model=llmflare/nvidia/moonshotai/kimi-k3.1-pro status=503 attempt=3 delay=30000ms url=http://94.141.98.63:8080/v1/chat/completions
```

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
- Шлюз LLMflare (`/root/LLMflare`, ветка `chatbox/nvidia-upstream-key-pool`): `src/providers.ts`
  (`markOverloadResponse`, `detectStreamedError`, пул), регрессия `test/overload-retry.test.ts`;
  `src/index.ts` (бюджет первого байта), регрессия `test/first-byte-budget.test.ts`.
