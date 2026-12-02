@echo off
setlocal
set "PY=C:\Users\zer0puck\AppData\Local\Programs\Python\Python313\python.exe"
set "SCRIPT=%~dp0patch_cli_retry.py"
if "%~1"=="" (
  "%PY%" "%SCRIPT%" --apply
) else (
  "%PY%" "%SCRIPT%" %*
)
echo.
pause
