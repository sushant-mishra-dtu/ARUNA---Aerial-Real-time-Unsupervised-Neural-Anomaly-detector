"""Detector bake-off — do we actually beat the obvious approaches?

Runs three detectors, calibrated identically (99th-percentile threshold on the
same held-out normal flight), against two scenarios:

  slow_walkoff  — a gradual GPS position walk-off with NO quality degradation:
                  every individual channel stays in its normal range, only the
                  position-vs-velocity *consistency* breaks. The hard case.
  packet_flood  — a blatant message-rate flood. The loud case.

Detectors:
  rule_envelope    — naive per-feature bounds check on RAW channels only
  isolation_forest — IsolationForest on the full feature set (Phase 2 baseline)
  lstm_ae          — our trained LSTM autoencoder on the full feature set

The point: the naive check catches the loud attack but is blind to the quiet
walk-off, because a walk-off keeps every raw reading plausible.  Our derived
consistency features expose it and the autoencoder detects it.  All numbers are
measured here — the framing in the report reflects whatever actually comes out.

Run: ``python -m aruna.bakeoff``  → artifacts/bakeoff.json + bakeoff_plot.png
"""

from __future__ import annotations

import json

import numpy as np
import torch
from loguru import logger

from aruna.data.features import (
    REPO_ROOT,
    add_derived_features,
    load_config,
    make_windows,
)
from aruna.data.scaler import load_scaler, transform_windows
from aruna.models.baseline import IsolationForestBaseline
from aruna.models.lstm_ae import load_model
from aruna.models.rule_based import RuleBasedEnvelope
from aruna.sim.attacks import inject_gps_spoofing, inject_packet_flood
from aruna.sim.telemetry_generator import generate_telemetry


def _windows(df, feature_cols, cfg):
    df = add_derived_features(df, rate_hz=cfg["telemetry"]["rate_hz"])
    return make_windows(
        df, feature_cols,
        window_size=cfg["features"]["window_size"],
        stride=cfg["features"]["stride"],
    )


def _detection_stats(scores, threshold, labels, end_indices, rate_hz) -> dict:
    """Detection rate, latency (s), and false-positive rate at *threshold*."""
    flagged = scores > threshold
    attack = labels == 1
    n_attack = int(attack.sum())
    hit = flagged & attack
    latency = None
    if hit.any():
        onset = int(end_indices[attack].min())
        first = int(end_indices[hit].min())
        latency = round((first - onset) / rate_hz, 2)
    fp = flagged & ~attack
    return {
        "detection_rate": round(float(hit.sum() / max(n_attack, 1)), 3),
        "latency_s": latency,
        "fp_rate": round(float(fp.sum() / max((~attack).sum(), 1)), 3),
    }


def main() -> None:
    cfg = load_config()
    rate_hz = cfg["telemetry"]["rate_hz"]
    seed = cfg["seed"]
    pct = cfg["threshold"]["percentile"]

    with open(REPO_ROOT / cfg["paths"]["threshold_file"]) as f:
        info = json.load(f)
    feature_cols = info["feature_cols"]
    raw_cols = list(cfg["features"]["columns"])
    raw_idx = [feature_cols.index(c) for c in raw_cols]

    model = load_model(REPO_ROOT / cfg["paths"]["model"])
    scaler = load_scaler(REPO_ROOT / cfg["paths"]["scaler"])

    # --- Normal flights: one to fit the unsupervised detectors, one to calibrate --
    fit_df = generate_telemetry(rate_hz=rate_hz, seed=seed + 100)
    cal_df = generate_telemetry(rate_hz=rate_hz, seed=seed + 101)
    fit_w, _, _ = _windows(fit_df, feature_cols, cfg)
    cal_w, _, _ = _windows(cal_df, feature_cols, cfg)
    fit_s = transform_windows(scaler, fit_w)
    cal_s = transform_windows(scaler, cal_w)

    # Fit detectors on normal only.
    iso = IsolationForestBaseline(seed=seed).fit(fit_s)
    rule = RuleBasedEnvelope().fit(fit_w[:, :, raw_idx])  # raw channels, unscaled

    def ae_scores(win_scaled):
        s, _ = model.reconstruction_errors(torch.from_numpy(win_scaled))
        return s.numpy()

    # Calibrate each detector's threshold on the SAME held-out normal flight.
    thr = {
        "lstm_ae": float(np.percentile(ae_scores(cal_s), pct)),
        "isolation_forest": float(np.percentile(iso.scores(cal_s), pct)),
        "rule_envelope": float(np.percentile(rule.scores(cal_w[:, :, raw_idx]), pct)),
    }

    # --- Scenarios ----------------------------------------------------------
    def slow_walkoff(df):
        # Stealth position walk-off, quality NOT degraded: every raw channel stays
        # plausible (velocity, hdop, sats unchanged) — only the position-vs-velocity
        # consistency breaks. ~1.1 m/sample drift (≈11 m/s mismatch): above the
        # sensor-noise floor, so the dynamics model can see it, but invisible to any
        # per-raw-channel bounds check. (A drift far slower than this evades everyone
        # — a real detectability floor set by GPS noise; noted as a limitation.)
        n = len(df)
        seg = int(n * (0.85 - 0.35))
        max_offset = 1.1 * seg / 111_320.0  # ~1.1 m/sample along the ramp
        return inject_gps_spoofing(
            df, start_frac=0.35, end_frac=0.85, spoof_rate="slow",
            degrade_gps_quality=False, max_offset_deg=max_offset, seed=seed,
        )

    def flood(df):
        return inject_packet_flood(df, start_frac=0.35, end_frac=0.85, seed=seed)

    scenarios = {"slow_walkoff": slow_walkoff, "packet_flood": flood}
    results: dict[str, dict] = {}
    for name, injector in scenarios.items():
        base = generate_telemetry(rate_hz=rate_hz, seed=seed + 200)
        atk = injector(base)
        win, labels, ends = _windows(atk, feature_cols, cfg)
        win_s = transform_windows(scaler, win)
        det_scores = {
            "lstm_ae": ae_scores(win_s),
            "isolation_forest": iso.scores(win_s),
            "rule_envelope": rule.scores(win[:, :, raw_idx]),
        }
        results[name] = {
            det: _detection_stats(sc, thr[det], labels, ends, rate_hz)
            for det, sc in det_scores.items()
        }
        for det in ("rule_envelope", "isolation_forest", "lstm_ae"):
            r = results[name][det]
            logger.info(
                f"{name:14s} {det:16s} detect={r['detection_rate']:.0%} "
                f"latency={r['latency_s']}s fp={r['fp_rate']:.0%}"
            )

    report = {
        "note": (
            "Measured on synthetic data. slow_walkoff = gradual GPS position drift with NO "
            "quality degradation (every raw channel stays plausible); packet_flood = blatant "
            "msg-rate flood. All three detectors calibrated at the same 99th-pct threshold on "
            "one held-out normal flight."
        ),
        "thresholds": {k: round(v, 5) for k, v in thr.items()},
        "results": results,
    }
    out = REPO_ROOT / "artifacts" / "bakeoff.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    logger.info(f"bake-off report → {out}")

    _plot(results, REPO_ROOT / "artifacts" / "bakeoff_plot.png")

    # Console table
    print("\n=== Detector bake-off (detection rate) ===")
    print(f"{'scenario':16s}{'rule_envelope':>16s}{'isolation_forest':>18s}{'lstm_ae':>10s}")
    for name, r in results.items():
        print(f"{name:16s}{r['rule_envelope']['detection_rate']:>15.0%} "
              f"{r['isolation_forest']['detection_rate']:>17.0%} "
              f"{r['lstm_ae']['detection_rate']:>9.0%}")


def _plot(results: dict, path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dets = ["rule_envelope", "isolation_forest", "lstm_ae"]
    colors = ["#8a94a6", "#f5a623", "#3aa0ff"]
    scenarios = list(results)
    x = np.arange(len(scenarios))
    w = 0.25
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, det in enumerate(dets):
        vals = [results[s][det]["detection_rate"] for s in scenarios]
        ax.bar(x + (i - 1) * w, vals, w, label=det, color=colors[i])
    ax.set_xticks(x)
    ax.set_xticklabels(scenarios)
    ax.set_ylabel("detection rate")
    ax.set_ylim(0, 1.05)
    ax.set_title("Detector bake-off — naive envelope vs IsolationForest vs LSTM-AE")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info(f"bake-off plot → {path}")


if __name__ == "__main__":
    main()
