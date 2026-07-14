# Start the streaming detector (Phase 3).
# Usage: .\scripts\run_detector.ps1
$py = if ($env:ARUNA_PYTHON) { $env:ARUNA_PYTHON } else { "$env:USERPROFILE\venvs\aruna\Scripts\python.exe" }
& $py -m aruna.detect
