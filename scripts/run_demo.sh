#!/usr/bin/env bash
# Run the deterministic scripted demo (Phase 5).
# Usage: ./scripts/run_demo.sh [--loop]
set -euo pipefail
PY="${ARUNA_PYTHON:-$HOME/venvs/aruna/Scripts/python.exe}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
"$PY" -m streamlit run "$ROOT/app/dashboard.py" &
sleep 3
"$PY" -m aruna.demo "$@"
