@echo off
:: Запуск сервиса Зеры в фоне (без окна консоли).
:: pythonw.exe — интерпретатор Windows без консольного окна.
:: Логи: %TEMP%\opencode\serve.out | serve.err

setlocal enabledelayedexpansion

set "root=%~dp0"
set "venv=%root%\.venv\Scripts\pythonw.exe"
set "log_out=%TEMP%\opencode\serve.out"
set "log_err=%TEMP%\opencode\serve.err"

if not exist "%venv%" (
    echo Не найден %venv% — сначала создайте venv: py -3.13 -m venv .venv
    pause
    exit /b 1
)

if not exist "%TEMP%\opencode\" mkdir "%TEMP%\opencode\"

echo Запуск Зеры в фоне (pythonw, без окна консоли)...
echo   корень: %root%
echo   лог   : %log_out% / %log_err%

start "" /b "%venv%" -m companion serve ^> "%log_out%" 2^> "%log_err%"

echo Сервис запущен. Панель: http://127.0.0.1:8770/
echo   Health: http://127.0.0.1:8770/api/health
echo Остановить: taskkill /f /im pythonw.exe
