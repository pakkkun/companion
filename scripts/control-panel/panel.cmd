@echo off
rem Starts the local control panel for llama.cpp and SillyTavern.
rem Usage: panel.cmd [--port 8765]

setlocal
set "SCRIPT=%~dp0panel.py"

where python >nul 2>nul
if errorlevel 1 (
    set "PYTHON=%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
) else (
    set "PYTHON=python"
)

"%PYTHON%" -u "%SCRIPT%" %*
