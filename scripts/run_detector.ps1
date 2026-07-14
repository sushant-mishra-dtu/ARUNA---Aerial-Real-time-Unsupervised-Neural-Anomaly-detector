# Start the streaming detector (Phase 3).
# Usage: .\scripts\run_detector.ps1
$py = if ($env:AEGIS_PYTHON) { $env:AEGIS_PYTHON } else { "$env:USERPROFILE\venvs\aegis-uav\Scripts\python.exe" }
& $py -m aegis_uav.detect
