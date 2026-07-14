# AEGIS-UAV — Demo Script

Target: **3–4 minutes**. One attack shown in full (GPS spoof), a second shown fast
(packet flood). Everything below is real except the simulated airframe.

> **Honesty anchor (say this out loud, early):**
> "The airframe and telemetry link are simulated in software. The detection model, the
> attacks, and the real-time pipeline are real — they would run unchanged against a live
> MAVLink feed from actual hardware."

---

## Before you start (setup, ~2 min before presenting)

1. Train artifacts exist? If not: `python -m aegis_uav.train && python -m aegis_uav.quantize`
2. **Two ways to run the demo:**
   - **Live (interactive):** three terminals — `scripts\run_detector.ps1`, `scripts\run_sim.ps1`,
     `scripts\run_dashboard.ps1` — then click the attack buttons yourself.
   - **Deterministic (hands-free fallback):** `scripts\run_demo.ps1` — opens the dashboard and
     drives the whole scenario on a fixed seed. Use this if projector/Wi-Fi/nerves are a risk.
3. Open the dashboard at `http://localhost:8501`. Confirm the banner reads **NOMINAL** (green).
4. Pre-warm: let it run ~5 s so the first inference is done (first one is always slowest).
5. Have the backup recording one keystroke away (see "Recording a backup" below).
6. Bump font size / zoom the browser for the room.

---

## The flow

### 1. Set the scene (15 s)
Dashboard open, status **NOMINAL** (green). 
> "This is a UAV flying a waypoint mission. Our system sits on its telemetry link and inspects
> every packet in real time — at 10 Hz, the real MAVLink rate."

Point to: altitude and groundspeed updating, the true flight path drawing on the map, the
anomaly score flat and well below the threshold line, all channel bars near zero.

### 2. Explain the reading — the zero-day angle (20 s)  *(Framing win #9)*
> "The model was trained on **normal flight only** — zero attack examples. It reconstructs each
> 30-sample window of telemetry; large reconstruction error means something it has never seen.
> Right now — quiet."

Landing the "trained on normal only" line **before** the attack is what makes the next moment hit.

### 3. Launch the GPS spoof — live (40 s)
Click **🛰 GPS Spoof** (or let demo mode fire it). On the map, the **reported path (red) peels away
from the true path (green)**. Within ~1–2 seconds:
- anomaly score crosses the threshold,
- banner flips to **INTRUSION DETECTED** (red),
- the **attribution bar lights up GPS**,
- the **automated-response panel** appears.

> "It never saw a spoofing attack in training — yet it doesn't just alarm, it points to the
> **GPS channel** specifically, in about a tenth of a second. And it recommends a response:
> drop GPS, hold on inertial dead-reckoning, return to launch. That's the difference between
> a system that *notices* and one that helps the drone *survive*."

Note the detection-latency metric on the panel (measured, ~0.1 s).

### 4. Reset (10 s)
Click **✓ Clear**. Score falls, banner back to **NOMINAL** green.
> "Clear the attack and it recovers — no false-alarm lock-up."

### 5. Second attack, fast — different fingerprint (30 s)
Click **📡 Packet Flood**. The message-rate channel spikes; detection fires; attribution points
to the **LINK** channel — **not** GPS.
> "Different attack, different fingerprint. A flood lights up the link channel, not GPS. It
> generalizes, and it tells you *which* subsystem is under attack."

Clear it.

### 6. Edge footprint (25 s)  *(the honest FPGA story)*
Scroll to the **Edge Footprint** panel.
> "This is the footprint we'd take to hardware: 49,000 parameters, the int8 model is **58 KB**,
> and it runs in **0.13 ms per window** against a 100 ms telemetry budget — nearly **800× real-time
> headroom**. The model fits a microcontroller or FPGA BRAM budget today. The path to silicon is
> concrete — but I'm being precise: **it runs in software right now, not on an FPGA.**"

### 7. Close (20 s)  *(Framing win #8: threat is real)*
> "GPS spoofing and EW attacks on UAV navigation links are documented, active threats. We built an
> on-board anomaly detector that catches them in real time, trained only on normal flight, that
> names the compromised channel and recommends a response. The drone is simulated; the detector,
> the attacks, and the pipeline are real and portable to hardware. That's it."

---

## Presenter checklist
- [ ] Artifacts trained; dashboard shows NOMINAL before you start.
- [ ] Model pre-warmed (one inference done).
- [ ] Backup recording open in another tab, one keystroke away.
- [ ] Fonts/zoom sized for the room.
- [ ] Know your two numbers cold: **0.1 s** detection latency, **~800×** real-time headroom.
- [ ] Say the honesty anchor early. It disarms the "but it's simulated" question and reads as maturity.
- [ ] If anything stutters live, switch to `scripts\run_demo.ps1` (deterministic) or the recording.

## Recording a backup (do this once, before the event)
Deterministic run makes a clean single take:
```
scripts\run_demo.ps1
```
Capture the screen with **Xbox Game Bar** (Win+G → Record) or ScreenToGif. One pass through the
scripted scenario is ~60 s and shows all three attacks detected and cleared. Keep the file on the
desktop so it's one click away if the live demo misbehaves.

## What NOT to say
- Not "military-grade", "unhackable", "battlefield-ready", or "deployed".
- Don't imply it runs on a drone or an FPGA right now.
- Don't quote a metric you didn't measure. The real numbers are in `artifacts/metrics.json` and
  `artifacts/edge_footprint.json`.
