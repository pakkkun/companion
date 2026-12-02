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

Итог: **11 попыток (10 ретраев) суммарно за ~84 секунды**, после чего сессия падает с
`AI_RetryError: Failed after 11 attempts`. Для «no network path» (ENOTFOUND/EAI_AGAIN/…)
существует отдельное окно в 1 час, но для HTTP-ошибок провайдера его нет.

Классификация `isRetryable`: `RateLimit`, `ProviderInternal`, `Transport`, `UnknownProvider` —
ретраятся; `Authentication`, `Quota`, `ContentPolicy`, `InvalidRequest`, `Timeout` — нет.
`ProviderInternal` считается retryable в том числе для статусов 503 и 529.

## Слой 1 (основной): плагин `session.retry`

В OpenCode есть runtime-хук `session.retry`: событие `{ sessionID, agent, model, error, attempt,
decision }`, где `decision` — `{ retry: false }` или `{ retry: true, delay }`. Хук вызывается
тогда и только тогда, когда встроенная политика **уже решила** повторить попытку, поэтому он
не может «оживить» неретраибельную ошибку — но может сделать паузу любой длины.

Файл: `scripts/opencode/long-retry.js` → устанавливается в
`%USERPROFILE%\.config\opencode\plugin\long-retry.js`
(каталог `plugin`/`plugins` внутри конфиг-директории OpenCode сканируется автоматически).

Что делает плагин:

- растягивает паузу между попытками по лестнице: 15 с → 30 с → 1 мин → 2 мин → 5 мин → 10 мин →
  30 мин → далее 1 час;
- не трогает ошибки, которые OpenCode решил не ретраить (auth/quota/policy и т. п.);
- пишет журнал в `%USERPROFILE%\.config\opencode\plugin\long-retry.log` (ротация при 1 МБ);
- переживает авто-перезагрузку: сервер подхватывает файл сам, рестарт не нужен.

Ограничение: количество попыток остаётся встроенным (10). Суммарное окно ожидания —
примерно 3,5 часа.

## Слой 2 (по желанию): патч лимита попыток в бинарнике

`scripts/opencode/patch_cli_retry.py` — length-preserving патч: `jg(10)` → `jg(99)` в
`Schedule.recurs(10)`. Длина байтов не меняется, поэтому бинарник остаётся валидным.

```powershell
python scripts\opencode\patch_cli_retry.py            # dry-run
python scripts\opencode\patch_cli_retry.py --apply    # патч обеих копий
python scripts\opencode\patch_cli_retry.py --restore  # откат из .bak-retry
```

Копии, которые патчатся:

1. `%APPDATA%\ai.opencode.desktop\cli\2.4.3-x64\opencode-cli.exe` — тот самый CLI, который
   реально работает (`opencode-cli.exe serve --service`). **Файл заблокирован, пока открыт
   OpenCode Desktop**: закрыть Desktop → запустить `--apply` → открыть Desktop снова.
2. `%LOCALAPPDATA%\Programs\@opencode-aidesktop\resources\opencode-cli.exe` — bundled-копия.
   Desktop stage-ит CLI из неё **только если staged-файла ещё нет** (`DesktopCli.install`
   переиспользует существующий), поэтому пункт 1 обязателен.

С патчем лимит попыток равен 99, и с рампом из плагина суммарное окно ожидания — около 4 суток.

## Проверка

Тест-стенд: `Temp\opencode\retrybench` (фейковый провайдер всегда отвечает 529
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

Наблюдаемая картина: `retry attempt=N error=provider.internal delay=…` на каждой попытке,
паузы ровно заданной длины (встроенная лестница 2/4/8/10 с заменена).

## Что не покрыто

- **One-shot вызовы** (заголовок сессии, компакция): у них отдельный лимит в 3 попытки
  (`retryOneShot`), хук `session.retry` там не вызывается.
- **Ошибки вне классификации `isRetryable`** (401/403/402/политика контента) — осознанно не
  ретраятся: повтор их не исправит.
- Фраза **«returned headless»** не найдена ни в бинарнике OpenCode, ни в исходниках шлюза
  LLMflare, ни в его D1-журналах; в OpenCode есть только `chatgpt-headless` (метод OAuth) и
  Chrome/playwright-контексты. Если такая ошибка приходит от провайдера с 5xx/429 — она
  попадёт в `ProviderInternal`/`RateLimit` и будет отретраена по общей политике.

## Ссылки

- `scripts/opencode/long-retry.js` — плагин.
- `scripts/opencode/patch_cli_retry.py` — патч лимита попыток.
- `Temp/opencode/retrybench/` — тест-стенд.
- `docs/free-providers.md` — про 429/ротацию ключей NVIDIA на стороне шлюза.
