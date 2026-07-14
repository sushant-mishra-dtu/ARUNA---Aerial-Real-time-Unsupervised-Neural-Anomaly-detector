#!/usr/bin/env bash
# Start the telemetry publisher (Phase 3).
# Usage: ./scripts/run_sim.sh [attack]   e.g. ./scripts/run_sim.sh gps_spoof
set -euo pipefail
PY="${AEGIS_PYTHON:-$HOME/venvs/aegis-uav/Scripts/python.exe}"
ATTACK="${1:-clear}"
"$PY" -m aegis_uav.sim.publisher --attack "$ATTACK"
