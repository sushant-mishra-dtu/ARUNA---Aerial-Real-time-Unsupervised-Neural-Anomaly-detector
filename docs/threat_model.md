# ARUNA — Threat Model

Scope: the **navigation and telemetry link** of a small UAV running MAVLink. This document
states what we defend, who the attacker is, and what we deliberately do *not* claim.

## Why this is a real problem (not hypothetical)

Attacks on UAV navigation and telemetry are a documented, active class of threat:

- **GNSS/GPS spoofing** — broadcasting counterfeit satellite signals to make a receiver report a
  false position. Well-documented against civilian GPS receivers and UAVs; the basis of several
  public UAV capture/diversion demonstrations and incidents.
- **GNSS jamming** — denying the navigation signal outright; widespread in contested electronic-warfare
  (EW) environments.
- **Telemetry / command-link attacks** — injection, flooding, or replay on the radio link between the
  aircraft and its ground control station, exploiting links that are often unauthenticated.

> **Before presenting:** add 2–3 specific, verifiable public references here (a named GPS-spoofing
> incident, an academic UAV-spoofing study, and an EW/GNSS-jamming report). Do not present specific
> incident claims you have not verified — cite sources or keep the language at the category level above.

This connects directly to EW-resilient-navigation work: in EW you cannot enumerate every jamming or
spoofing technique in advance, which is exactly why an unsupervised, train-on-normal detector is the
right tool.

## Assets we protect
- **Position/navigation integrity** — the aircraft's belief about where it is.
- **Telemetry-link integrity** — the stream the ground station trusts to make decisions.
- **Operator situational awareness** — is the picture on the console real?

## Attack surface
The telemetry/nav channel itself. We assume the attacker can influence the packet stream the
detector sees — by spoofing the GNSS front-end (corrupting reported position) or by acting on the
radio link (injecting, flooding, or replaying MAVLink traffic). We do **not** assume the attacker
has compromised the flight-control firmware or the host running the detector.

## Attacker capabilities (what we defend against)
| Attack | Attacker action | Signature the detector sees | Attributed channel |
|---|---|---|---|
| **GPS spoofing (walk-off)** | Gradually offset reported lat/lon from the true path | Reported position drifts inconsistently with reported velocity (`speed_mismatch` rises) | **GPS** |
| **Packet injection / flooding** | Inject high-rate / malformed / duplicated MAVLink | `msg_rate` spikes, irregular heartbeat, non-monotonic sequence | **LINK / protocol** |
| **Replay** | Re-emit a buffer of old but valid telemetry | Frozen/looped position and timestamps; stale sequence | fires on the frozen stream |

## Detection approach (and why it fits the threat)
- **Unsupervised, trained on normal flight only.** No labeled attack corpus is required, so the
  detector flags deviations it has never catalogued — including novel techniques. This is the
  operational advantage in EW, where the attack set is open-ended.
- **Per-channel attribution.** Reconstruction error is per-feature, so an alarm names the compromised
  subsystem (GPS vs. link vs. protocol) instead of just raising a binary flag.
- **Real-time on-link.** Runs on the telemetry stream at 10 Hz with ~0.1 s detection latency; the
  detector is decoupled from the source, so it does not know or care that the source is simulated.

## Explicit non-goals / limitations (state these openly)
- **Not a GNSS-authentication scheme.** We detect *inconsistency*, not cryptographic signal authenticity.
- **Single airframe profile.** Trained on one simulated flight envelope; a very different platform would
  need re-training or a broader normal set.
- **Threshold tuning.** The detection threshold is set from a held-out normal distribution (99th
  percentile) and is a tunable operating point, not a universal constant.
- **A detectability floor exists.** A GPS walk-off slower than the GPS noise floor (in our data,
  a drift well under ~1 m/s of position-vs-velocity mismatch) is invisible to *every* method we
  tested, including ours — the drift hides inside normal sensor noise. Above that floor, a stealth
  walk-off (no quality degradation) is caught by our detector (~45% of windows, ~1.8 s to first
  alarm) but missed entirely by a naive per-channel bounds check (0%). See `python -m aruna.bakeoff`.
- **Simulated airframe and link.** The dynamics are synthetic. What is real: the attacks, the model,
  the metrics, and the streaming pipeline.
- **No hardware deployment.** The int8/ONNX footprint is measured on a laptop CPU; FPGA/MCU deployment
  is future work, not a current capability.

## What "response" means here
On a confirmed intrusion the system raises a **simulated advisory** tied to the attacked channel
(e.g. GPS → "untrusted, hold on inertial dead-reckoning, return-to-launch"). This is advisory logic
in software — it does **not** command a real airframe.
