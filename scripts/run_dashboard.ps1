# Start the Streamlit ops console (Phase 4).
# Usage: .\scripts\run_dashboard.ps1
$py = if ($env:ARUNA_PYTHON) { $env:ARUNA_PYTHON } else { "$env:USERPROFILE\venvs\aruna\Scripts\python.exe" }
$root = Split-Path $PSScriptRoot -Parent
& $py -m streamlit run "$root\app\dashboard.py"
