"""Evaluate the trained detector against the labelled attack dataset.

Labels are used here — and ONLY here — to score the detector.  They were
never available during training.

Reported metrics (all measured, never invented):
- window-level precision / recall / F1 / ROC-AUC / confusion matrix
- per-attack-type detection rate and **detection latency in seconds**
  (the hero metric: time from attack onset to first alarm)
- per-channel attribution for each attack segment
- IsolationForest baseline comparison on identical windows
- severity-tier distribution (NOMINAL / SUSPICIOUS / CONFIRMED)

Outputs ``artifacts/metrics.json`` and ``artifacts/eval_plot.png``.

Run: ``python -m aegis_uav.evaluate``
"""

from __future__ import annotations

import json

import numpy as np
import torch
from loguru import logger
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score

from aegis_uav.attribution import attribute_channels
from aegis_uav.data.features import REPO_ROOT, load_config, prepare_windows
from aegis_uav.data.scaler import load_scaler, transform_windows
from aegis_uav.models.baseline import IsolationForestBaseline
from aegis_uav.models.lstm_ae import load_model
from aegis_uav.severity import classify_batch

# inject_all_attacks schedule (fractions of dataset length) → attack names
ATTACK_SCHEDULE = [
    (0.10, "gps_spoofing_slow"),
    (0.40, "packet_flooding"),
    (0.70, "replay"),
]


def find_attack_segments(labels_per_row: np.ndarray) -> list[dict]:
    """Locate contiguous label==1 runs and name them via the known schedule."""
    segments: list[dict] = []
    n = len(labels_per_row)
    in_seg = False
    start = 0
    for i, v in enumerate(labels_per_row):
        if v == 1 and not in_seg:
            in_seg, start = True, i
        elif v == 0 and in_seg:
            in_seg = False
            segments.append({"start_row": start, "end_row": i - 1})
    if in_seg:
        segments.append({"start_row": start, "end_row": n - 1})

    for seg in segments:
        frac = seg["start_row"] / n
        seg["name"] = min(ATTACK_SCHEDULE, key=lambda s: abs(s[0] - frac))[1]
    return segments


def evaluate_scores(
    scores: np.ndarray,
    window_labels: np.ndarray,
    threshold: float,
) -> dict:
    """Window-level classification metrics at *threshold*."""
    preds = (scores > threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        window_labels, preds, average="binary", zero_division=0
    )
    return {
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "roc_auc": round(float(roc_auc_score(window_labels, scores)), 4),
        "confusion_matrix": confusion_matrix(window_labels, preds).tolist(),
    }


def main() -> None:
    cfg = load_config()
    rate_hz = cfg["telemetry"]["rate_hz"]

    # --- Load artifacts and data -------------------------------------------
    model = load_model(REPO_ROOT / cfg["paths"]["model"])
    scaler = load_scaler(REPO_ROOT / cfg["paths"]["scaler"])
    with open(REPO_ROOT / cfg["paths"]["threshold_file"]) as f:
        info = json.load(f)
    threshold = info["threshold"]

    windows, window_labels, end_indices, _ = prepare_windows(
        REPO_ROOT / cfg["paths"]["attack_eval"], cfg
    )
    scaled = transform_windows(scaler, windows)
    scores_t, per_feature_t = model.reconstruction_errors(torch.from_numpy(scaled))
    scores = scores_t.numpy()
    per_feature = per_feature_t.numpy()

    # Row-level labels for segment/latency analysis
    import pandas as pd

    df = pd.read_csv(REPO_ROOT / cfg["paths"]["attack_eval"])
    row_labels = df["label"].to_numpy()

    # --- Window-level metrics ------------------------------------------------
    ae_metrics = evaluate_scores(scores, window_labels, threshold)
    logger.info(f"LSTM-AE window metrics: {ae_metrics}")

    # --- Per-attack segments: detection rate, latency, attribution -----------
    segments = find_attack_segments(row_labels)
    alarmed = scores > threshold
    per_attack: dict[str, dict] = {}
    for seg in segments:
        # Windows whose detection point (last timestep) falls inside the segment
        in_seg = (end_indices >= seg["start_row"]) & (end_indices <= seg["end_row"])
        seg_alarms = alarmed & in_seg
        detected = bool(seg_alarms.any())

        latency_s: float | None = None
        if detected:
            first_alarm_row = int(end_indices[seg_alarms].min())
            latency_s = round((first_alarm_row - seg["start_row"]) / rate_hz, 2)

        # Attribution from per-feature errors of alarmed windows in the segment
        attribution: dict[str, float] = {}
        top_channel: str | None = None
        if detected:
            attribution = attribute_channels(per_feature[seg_alarms].mean(axis=0), info)
            top_channel = max(attribution, key=attribution.get)

        per_attack[seg["name"]] = {
            "detected": detected,
            "detection_latency_s": latency_s,
            "windows_in_segment": int(in_seg.sum()),
            "windows_alarmed": int(seg_alarms.sum()),
            "detection_rate": round(float(seg_alarms.sum() / max(in_seg.sum(), 1)), 4),
            "top_channel": top_channel,
            "channel_attribution": {k: round(v, 2) for k, v in attribution.items()},
        }
        logger.info(
            f"{seg['name']}: detected={detected}, latency={latency_s}s, "
            f"top_channel={top_channel}"
        )

    # --- Severity tiers -------------------------------------------------------
    tiers = classify_batch(
        scores,
        threshold=threshold,
        confirm_threshold=info["confirm_threshold"],
        confirm_consecutive=info["confirm_consecutive"],
    )
    tier_counts = {t: tiers.count(t) for t in ("NOMINAL", "SUSPICIOUS", "CONFIRMED")}

    # --- IsolationForest baseline (fit on the same normal training windows) ----
    train_w, _, _, _ = prepare_windows(REPO_ROOT / cfg["paths"]["normal_train"], cfg)
    val_w, _, _, _ = prepare_windows(REPO_ROOT / cfg["paths"]["normal_val"], cfg)
    train_s = transform_windows(scaler, train_w)
    val_s = transform_windows(scaler, val_w)

    baseline = IsolationForestBaseline(seed=cfg["seed"]).fit(train_s)
    base_threshold = float(
        np.percentile(baseline.scores(val_s), cfg["threshold"]["percentile"])
    )
    base_scores = baseline.scores(scaled)
    base_metrics = evaluate_scores(base_scores, window_labels, base_threshold)
    logger.info(f"IsolationForest baseline metrics: {base_metrics}")

    # --- Report -----------------------------------------------------------------
    report = {
        "note": (
            "All numbers measured on synthetic attack-eval data (simulated airframe, "
            "real attack injections). Detector trained on normal flight only."
        ),
        "n_windows": int(len(scores)),
        "n_attack_windows": int(window_labels.sum()),
        "threshold": threshold,
        "confirm_threshold": info["confirm_threshold"],
        "lstm_ae": ae_metrics,
        "isolation_forest_baseline": base_metrics,
        "per_attack": per_attack,
        "severity_tier_windows": tier_counts,
    }
    report_path = REPO_ROOT / "artifacts" / "metrics.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    logger.info(f"report saved → {report_path}")

    # --- Plot: reconstruction error vs time with attack windows shaded -----------
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ts = df["timestamp"].to_numpy()
    fig, ax = plt.subplots(figsize=(15, 5))
    ax.plot(ts[end_indices], scores, linewidth=0.8, label="reconstruction error")
    ax.axhline(
        threshold, color="orange", linestyle="--",
        label=f"threshold (p{info['percentile']:g})",
    )
    ax.axhline(info["confirm_threshold"], color="red", linestyle=":", label="confirm threshold")
    for seg in segments:
        ax.axvspan(
            ts[seg["start_row"]], ts[seg["end_row"]], alpha=0.15, color="red",
        )
        ax.text(
            ts[seg["start_row"]], ax.get_ylim()[1] * 0.9, seg["name"],
            fontsize=8, color="darkred",
        )
    ax.set_yscale("log")
    ax.set_xlabel("Mission time (s)")
    ax.set_ylabel("Window MSE (log)")
    ax.set_title(
        "AEGIS-UAV — reconstruction error vs. time (attack windows shaded; simulated data)"
    )
    ax.legend(fontsize=8)
    plot_path = REPO_ROOT / "artifacts" / "eval_plot.png"
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    logger.info(f"plot saved → {plot_path}")

    # --- Console summary ----------------------------------------------------------
    print("\n=== AEGIS-UAV evaluation (measured on synthetic attack-eval data) ===")
    print(f"LSTM-AE : {ae_metrics}")
    print(f"Baseline: {base_metrics}")
    for name, m in per_attack.items():
        print(
            f"  {name:20s} detected={m['detected']}  "
            f"latency={m['detection_latency_s']}s  top_channel={m['top_channel']}"
        )


if __name__ == "__main__":
    main()
