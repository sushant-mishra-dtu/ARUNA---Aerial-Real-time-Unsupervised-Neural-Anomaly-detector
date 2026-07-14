# Run the deterministic scripted demo (Phase 5).
# Launches the dashboard, then drives the hands-free attack scenario.
# Usage: .\scripts\run_demo.ps1 [--loop]
$py = if ($env:ARUNA_PYTHON) { $env:ARUNA_PYTHON } else { "$env:USERPROFILE\venvs\aruna\Scripts\python.exe" }
$root = Split-Path $PSScriptRoot -Parent
# Open the dashboard in a separate window so you can watch while the demo drives itself.
Start-Process $py -ArgumentList "-m","streamlit","run","$root\app\dashboard.py"
Start-Sleep -Seconds 3
& $py -m aruna.demo @args
