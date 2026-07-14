#!/usr/bin/env bash
# Start the telemetry publisher (Phase 3).
# Usage: ./scripts/run_sim.sh [attack]   e.g. ./scripts/run_sim.sh gps_spoof
set -euo pipefail
PY="${ARUNA_PYTHON:-$HOME/venvs/aruna/Scripts/python.exe}"
ATTACK="${1:-clear}"
"$PY" -m aruna.sim.publisher --attack "$ATTACK"
