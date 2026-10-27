@echo off
:: Launch Zero service in hidden mode (no console window).
:: pythonw.exe is the Windows interpreter without a console window.
:: Logs: %TEMP%\opencode\serve.out | serve.err

setlocal enabledelayedexpansion

set "root=%~dp0"
set "venv=%root%\.venv\Scripts\pythonw.exe"
set "log_out=%TEMP%\opencode\serve.out"
set "log_err=%TEMP%\opencode\serve.err"

if not exist "%venv%" (
    echo Not found %venv% — first create venv: py -3.13 -m venv .venv
    pause
    exit /b 1
)

if not exist "%TEMP%\opencode\" mkdir "%TEMP%\opencode\"

echo Starting Zero in background (pythonw, no console window)...
echo   root: %root%
echo   log : %log_out% / %log_err%

start "" /b "%venv%" -m companion serve ^> "%log_out%" 2^> "%log_err%"

echo Service started. Panel: http://127.0.0.1:8770/
echo   Health: http://127.0.0.1:8770/api/health
echo Stop: taskkill /f /im pythonw.exe
