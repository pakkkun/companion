@echo off
setlocal
set "PY=C:\Users\zer0puck\AppData\Local\Programs\Python\Python313\python.exe"
set "SCRIPT=%~dp0serve_local.py"

rem Starts llama-server with read-only weights.
rem Example: serve_model.cmd --model qwen35-9b --ngl 99 --ctx 32768
if "%~1"=="" (
  echo Usage: %~nx0 --model ^<label^> [--ngl N] [--ctx N] [--port N]
  exit /b 1
)

"%PY%" "%SCRIPT%" %*
