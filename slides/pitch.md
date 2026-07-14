---
marp: true
theme: default
class: invert
paginate: true
title: ARUNA
---

<!--
Render with Marp: `npx @marp-team/marp-cli slides/pitch.md -o pitch.html`
(or the "Marp for VS Code" extension → Export). All numbers are measured; see
artifacts/metrics.json and artifacts/edge_footprint.json.
-->

# 🛰 ARUNA

### Aerial Real-time Unsupervised Neural Anomaly-detector

*Aruṇa — the dawn; light that reveals the hidden.*

An on-board anomaly detector that watches a UAV's MAVLink link in real time and flags
GPS spoofing, packet injection, and replay — **trained only on normal flight**, so it
catches attacks it has never seen, and it names the channel under attack.

> The airframe and telemetry link are **simulated**. The detection model, the attacks,
> and the real-time pipeline are **real** — they'd run unchanged on live hardware.

---

## The threat is real

UAV **navigation and telemetry links** are an active attack surface:

- **GPS / GNSS spoofing** — counterfeit signals push a false position
- **GNSS jamming** — denial of the nav signal in contested/EW environments
- **Telemetry-link attacks** — injection, flooding, replay on an often-unauthenticated link

In electronic warfare you **cannot enumerate every technique in advance.**
That single fact drives the whole design.

---

## The idea: train on normal, catch the unknown

- An **LSTM autoencoder** reconstructs each 30-sample window of telemetry
- Trained on **normal flight only — zero attack examples**
- Large reconstruction error = something it has never seen → **anomaly**

**Why it matters:** we don't need a labeled example of every jamming or spoofing
technique. We flag deviations we've never catalogued — including novel attacks.

---

## Architecture — decoupled, like the real thing

```
[telemetry source] --UDP:14550--> [detector: window → LSTM-AE → score + attribution]
   (SITL or synthetic)                        │ writes state at 10 Hz
                                              ▼
                                   [Streamlit ops console]
```

The detector consumes **only telemetry** — it doesn't know the source is simulated.
That's exactly why the pipeline is portable to real hardware.

---

## Live demo

1. **NOMINAL** — clean waypoint flight, all channels green
2. **GPS spoof** → reported path peels off true path; **INTRUSION → GPS channel**, ~0.1 s
3. **Clear** → recovers, no false-alarm lock-up
4. **Packet flood** → **INTRUSION → LINK channel** — a different fingerprint

*(Hands-free deterministic fallback: `scripts/run_demo.ps1`)*

---

## Results — measured, not invented

Detector trained on normal flight only; evaluated on labeled attacks.

| Metric | **LSTM-AE** | IsolationForest baseline |
|---|---|---|
| Recall | **0.998** | 0.488 |
| F1 | **0.933** | 0.638 |
| ROC-AUC | **0.891** | 0.714 |

The baseline misses **over half** of all attack windows — especially the slow GPS
walk-off. The autoencoder catches nearly everything.

---

## We beat the obvious approaches

"*Couldn't you just bounds-check the GPS channel?*" — we tested exactly that.
Three detectors, identical calibration, two attacks:

| Detector | Stealth walk-off | Blatant flood |
|---|---|---|
| Naive per-channel bounds check | **0%** (blind) | 100% |
| IsolationForest | 20% | 62% |
| **LSTM-AE (ours)** | **45%** | 100% |

A position walk-off keeps every *raw* reading plausible — the naive check sees
nothing. Only the derived **consistency** features expose it, and our model is the
only one that reliably alarms (~1.8 s). *(See `artifacts/bakeoff_plot.png`.)*

---

## Differentiator: it names the channel

Reconstruction error is **per-feature**, so an alarm isn't binary — it points to the
compromised subsystem:

| Attack | Detected | Latency | Channel |
|---|---|---|---|
| GPS spoof (slow walk-off) | ✅ | **0.1 s** | **GPS** |
| Packet flood | ✅ | 0.0 s | **LINK** |
| Replay | ✅ | 0.0 s | fires on frozen stream |

"*Which* signal was attacked" — falls straight out of the math, so it's honest.

---

## Detect → respond (IDS → IPS)

On a confirmed intrusion, a channel-specific **response advisory** engages:

- **GPS** → "untrusted — hold on inertial dead-reckoning, Return-To-Launch"
- **LINK** → "rejecting out-of-spec packets"

Closes the loop from *notice* to *the drone survives*.

> Simulated advisory logic — it does **not** command a real airframe.

---

## Edge footprint — the honest FPGA story

Measured on a laptop CPU (int8 quantization + ONNX):

| | |
|---|---|
| Parameters | 49,235 |
| Model size | 197 KB → **58 KB int8** (−71%) |
| Inference | **0.127 ms / window** |
| Telemetry budget | 100 ms/sample → **~787× headroom** |

Fits an MCU/FPGA BRAM budget **today**. The timing budget already closes.
**It runs in software now — not on silicon. Hardware is future work.**

---

## Honest scope & roadmap

**Real:** the model, the three attacks, the metrics, the real-time pipeline, the quantized footprint.
**Simulated:** the airframe and the telemetry link (standard practice — SITL runs real firmware).
**Future work:** ArduPilot SITL for authentic MAVLink; supervised "known-attack" head; HLS/RTL
implementation of the quantized network.

**Limitations we state up front:** single airframe profile, synthetic data, tunable threshold,
detects *inconsistency* not cryptographic signal authenticity.

---

# Close

> "UAVs are attacked through their navigation and telemetry links. We built an on-board
> anomaly detector that watches the MAVLink stream in real time, trained only on normal flight —
> so it catches attacks it's never seen, names the compromised channel, and recommends a response.
> The drone is simulated; the detector, the attacks, and the pipeline are real and portable to
> hardware. A live GPS spoof gets caught in under two-tenths of a second."

🛰 **ARUNA**
