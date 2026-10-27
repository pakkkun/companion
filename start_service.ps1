# Launch Zero service in hidden mode (no console window).
# pythonw.exe is the standard Windows interpreter without a console window.
# Logs are written to data/logs/companion.log and Temp\opencode\serve.out|serve.err.

$ErrorActionPreference = "Stop"
$root = "$PSScriptRoot"
$venv = "$root\.venv\Scripts\pythonw.exe"
$log_out = "$env:TEMP\opencode\serve.out"
$log_err = "$env:TEMP\opencode\serve.err"

if (-not (Test-Path $venv)) {
    Write-Error "Not found $venv — first create venv: py -3.13 -m venv .venv"
    exit 1
}

$log_dir = "$env:TEMP\opencode"
if (-not (Test-Path $log_dir)) { New-Item -ItemType Directory -Path $log_dir | Out-Null }

Write-Host "Starting Zero in background (pythonw, no console window)..."
Write-Host "  root: $root"
Write-Host "  log : $log_out / $log_err"

$args = "-m companion serve"
Start-Process -FilePath $venv -ArgumentList $args -WorkingDirectory $root -WindowStyle Hidden -RedirectStandardOutput $log_out -RedirectStandardError $log_err

Write-Host "Service started. Panel: http://127.0.0.1:8770/  Health: http://127.0.0.1:8770/api/health"
Write-Host "Stop: Stop-Process -Name pythonw (or Task Manager)"
