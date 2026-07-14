# 🛰 ARUNA

### Aerial Real-time Unsupervised Neural Anomaly-detector

*Aruṇa — the dawn; light that reveals the hidden.*

An on-board anomaly detector that watches a UAV's MAVLink telemetry link in real time and
flags GPS spoofing, packet injection, and replay attacks — trained only on normal flight,
so it catches attacks it has never seen, and it tells you *which channel* was attacked.

> **Scope:** the airframe and telemetry link are simulated in software. The detection model,
> the attacks, and the real-time pipeline are real — they would run unchanged against a live
> MAVLink feed from actual hardware.

## Setup

> **Note (Windows):** the venv lives at `%USERPROFILE%\venvs\aruna`, *not* inside the
> repo. This project sits in a deeply nested folder and torch's install exceeds the Windows
> 260-character path limit (`LongPathsEnabled` is off on this machine). A short venv path
> avoids the problem without touching system settings. Alternative permanent fix (admin):
> enable long paths — `Set-ItemProperty HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem
> -Name LongPathsEnabled -Value 1`, then a repo-local `.venv` works too.

```
py -3.12 -m venv "%USERPROFILE%\venvs\aruna"
"%USERPROFILE%\venvs\aruna\Scripts\activate"
pip install -r requirements.txt
pip install -e .
```

## Verify

```
pytest
ruff check .
```

## Run

Build data and train the model (once):

```
python -m aruna.sim.telemetry_generator --plot   # generate datasets + diagnostics
python -m aruna.train                             # train LSTM-AE on normal flight
python -m aruna.evaluate                          # metrics vs labeled attacks
python -m aruna.quantize                          # edge-footprint (int8 + ONNX benchmark)
```

Live demo — three terminals (PowerShell scripts shown; `.sh` equivalents exist):

```
scripts\run_detector.ps1     # 1. streaming detector (UDP consumer)
scripts\run_sim.ps1          # 2. telemetry publisher over UDP :14550
scripts\run_dashboard.ps1    # 3. Streamlit ops console  ->  http://localhost:8501
```

Toggle attacks live from the dashboard buttons, or from a terminal:

```
python -m aruna.sim.control gps_spoof   # or: flood | replay | clear
```

**Deterministic demo mode** (hands-free fallback — launches the dashboard and drives the
whole scenario on a fixed seed; projector/Wi-Fi-independent):

```
scripts\run_demo.ps1          # or: python -m aruna.demo
```

See [docs/demo_script.md](docs/demo_script.md) for the presenter flow, [docs/threat_model.md](docs/threat_model.md)
for the threat model, and [slides/pitch.md](slides/pitch.md) for the deck.
See [phases.md](../phases.md) and [BUILD_PLAN.md](../BUILD_PLAN.md) for the build plan.
