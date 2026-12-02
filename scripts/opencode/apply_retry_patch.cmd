@echo off
setlocal
set "PY=C:\Users\zer0puck\AppData\Local\Programs\Python\Python313\python.exe"
set "SCRIPT=%~dp0patch_cli_retry.py"
rem The binary patch does not change runtime behaviour (Bun runs bytecode, not the JS text).
rem These helpers are kept for inspection and rollback only.
if "%~1"=="" (
  "%PY%" "%SCRIPT%"
) else (
  "%PY%" "%SCRIPT%" %*
)
echo.
pause
