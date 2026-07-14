#!/usr/bin/env bash
# Start the streaming detector (Phase 3).
# Usage: ./scripts/run_detector.sh
set -euo pipefail
PY="${AEGIS_PYTHON:-$HOME/venvs/aegis-uav/Scripts/python.exe}"
"$PY" -m aegis_uav.detect
