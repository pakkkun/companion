# Запуск сервиса Зеры в фоне (без окна консоли).
# pythonw.exe — стандартный интерпретатор Windows без консольного окна.
# Логи пишутся в data/logs/companion.log и Temp\opencode\serve.out|serve.err.

$ErrorActionPreference = "Stop"
$root = "$PSScriptRoot"
$venv = "$root\.venv\Scripts\pythonw.exe"
$log_out = "$env:TEMP\opencode\serve.out"
$log_err = "$env:TEMP\opencode\serve.err"

if (-not (Test-Path $venv)) {
    Write-Error "Не найден $venv — сначала создайте venv: py -3.13 -m venv .venv"
    exit 1
}

# Папка для логов должна существовать.
$log_dir = "$env:TEMP\opencode"
if (-not (Test-Path $log_dir)) { New-Item -ItemType Directory -Path $log_dir | Out-Null }

Write-Host "Запуск Зеры в фоне (pythonw, без окна консоли)..."
Write-Host "  корень: $root"
Write-Host "  лог   : $log_out / $log_err"

# Запуск в отдельном окне, скрытом (WindowStyle Hidden), без ожидания.
Start-Process -FilePath $venv -ArgumentList "-m", "companion", "serve" `
    -WorkingDirectory $root `
    -WindowStyle Hidden `
    -RedirectStandardOutput $log_out `
    -RedirectStandardError $log_err

Write-Host "Сервис запущен. Панель: http://127.0.0.1:8770/  Health: http://127.0.0.1:8770/api/health"
Write-Host "Остановить: Stop-Process -Name pythonw (или через диспетчер задач)"
