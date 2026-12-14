@echo off
setlocal
set "PY=C:\Users\zer0puck\AppData\Local\Programs\Python\Python313\python.exe"
set "SCRIPT=%~dp0fetch_gguf.py"

rem Downloads a GGUF model from the Ollama registry and verifies its SHA-256.
rem Example: fetch_model.cmd --model qwen3.5:9b-q4_K_M --label qwen35-9b
if "%~1"=="" (
  echo Usage: %~nx0 --model ^<tag^> --label ^<name^>
  exit /b 1
)

"%PY%" "%SCRIPT%" %*
