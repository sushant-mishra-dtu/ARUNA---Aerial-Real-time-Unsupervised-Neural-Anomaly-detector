# Start the Streamlit ops console (Phase 4).
# Usage: .\scripts\run_dashboard.ps1
$py = if ($env:AEGIS_PYTHON) { $env:AEGIS_PYTHON } else { "$env:USERPROFILE\venvs\aegis-uav\Scripts\python.exe" }
$root = Split-Path $PSScriptRoot -Parent
& $py -m streamlit run "$root\app\dashboard.py"
