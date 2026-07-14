# Start the telemetry publisher (Phase 3).
# Usage: .\scripts\run_sim.ps1 [attack]   e.g. .\scripts\run_sim.ps1 gps_spoof
$py = if ($env:AEGIS_PYTHON) { $env:AEGIS_PYTHON } else { "$env:USERPROFILE\venvs\aegis-uav\Scripts\python.exe" }
$attack = if ($args.Count -ge 1) { $args[0] } else { "clear" }
& $py -m aegis_uav.sim.publisher --attack $attack
