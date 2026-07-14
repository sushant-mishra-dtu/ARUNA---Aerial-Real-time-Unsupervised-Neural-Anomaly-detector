#!/usr/bin/env bash
# Start the streaming detector (Phase 3).
# Usage: ./scripts/run_detector.sh
set -euo pipefail
PY="${ARUNA_PYTHON:-$HOME/venvs/aruna/Scripts/python.exe}"
"$PY" -m aruna.detect
