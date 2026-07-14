# Start the telemetry publisher (Phase 3).
# Usage: .\scripts\run_sim.ps1 [attack]   e.g. .\scripts\run_sim.ps1 gps_spoof
$py = if ($env:ARUNA_PYTHON) { $env:ARUNA_PYTHON } else { "$env:USERPROFILE\venvs\aruna\Scripts\python.exe" }
$attack = if ($args.Count -ge 1) { $args[0] } else { "clear" }
& $py -m aruna.sim.publisher --attack $attack
