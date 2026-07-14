#!/usr/bin/env bash
# Start the Streamlit ops console (Phase 4).
# Usage: ./scripts/run_dashboard.sh
set -euo pipefail
PY="${AEGIS_PYTHON:-$HOME/venvs/aegis-uav/Scripts/python.exe}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
"$PY" -m streamlit run "$ROOT/app/dashboard.py"
