@echo off
rem Convenience wrapper for llmctl.py: start, stop, restart, status, logs, autostart.
rem Usage: llmctl.cmd status

setlocal
set "SCRIPT=%~dp0llmctl.py"

where python >nul 2>nul
if errorlevel 1 (
    set "PYTHON=%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
) else (
    set "PYTHON=python"
)

"%PYTHON%" -u "%SCRIPT%" %*
