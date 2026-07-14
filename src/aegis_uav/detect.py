"""Real-time streaming detector: UDP telemetry in, anomaly state out.

Consumes JSON telemetry datagrams on the MAVLink GCS port, maintains a rolling
window, runs the LSTM autoencoder on every new sample, and writes the latest
detection state (score, severity tier, per-channel attribution, path trail) to a
JSON file the dashboard polls.  It also measures detection latency — the time
from an attack's onset to the first alarm.

Crucially, the detector consumes only the telemetry fields.  The ground-truth
attack flag in each packet is used **only** to measure latency, never to decide
whether to alarm — that is why this same code would run unchanged on a real
MAVLink feed with no ground truth at all.

Run: ``python -m aegis_uav.detect``
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import tempfile
import time
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from loguru import logger

from aegis_uav.attribution import attribute_channels, top_channel
from aegis_uav.data.features import REPO_ROOT, add_derived_features, load_config
from aegis_uav.data.scaler import load_scaler, transform_windows
from aegis_uav.models.lstm_ae import load_model
from aegis_uav.severity import NOMINAL, SeverityTracker

# Packet keys that are metadata (eval-only), not telemetry the model sees.
_META_KEYS = {"attack_active", "attack_type", "true_lat", "true_lon", "send_time"}

# Telemetry fields surfaced to the dashboard for live charts.
_CHART_FIELDS = (
    "alt", "groundspeed", "battery_voltage", "battery_current",
    "msg_rate", "heartbeat_interval", "hdop", "satellites_visible", "rssi",
)


def window_from_samples(
    samples: list[dict],
    feature_cols: list[str],
    window_size: int,
    rate_hz: int,
) -> np.ndarray:
    """Build one (window_size, F) feature window from raw telemetry samples.

    Derived features are computed over *all* supplied samples (so the diff-based
    features have a valid predecessor) and the last ``window_size`` rows are
    returned.  Pass ``window_size + 1`` samples for a fully valid window.
    """
    df = pd.DataFrame(samples)
    df = add_derived_features(df, rate_hz=rate_hz)
    feats = df[feature_cols].to_numpy(dtype=np.float32)
    return feats[-window_size:]


class StreamingDetector:
    """Stateful per-sample detector wrapping the trained artifacts."""

    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.rate_hz = cfg["telemetry"]["rate_hz"]
        self.window_size = cfg["features"]["window_size"]

        self.model = load_model(REPO_ROOT / cfg["paths"]["model"])
        self.scaler = load_scaler(REPO_ROOT / cfg["paths"]["scaler"])
        with open(REPO_ROOT / cfg["paths"]["threshold_file"]) as f:
            self.info = json.load(f)
        self.feature_cols = self.info["feature_cols"]
        self.threshold = self.info["threshold"]
        self.confirm_threshold = self.info["confirm_threshold"]

        self.tracker = SeverityTracker(
            threshold=self.threshold,
            confirm_threshold=self.confirm_threshold,
            confirm_consecutive=self.info["confirm_consecutive"],
        )

        # Rolling raw-sample buffer: window_size + 1 gives every windowed row a
        # valid predecessor for the diff-based derived features.
        self.buffer: deque[dict] = deque(maxlen=self.window_size + 1)
        self.trail: deque[list] = deque(maxlen=cfg["stream"]["trail_len"])

        self.sample_count = 0
        self._prev_attack_active = False
        self._onset_sample: int | None = None
        self._latency_s: float | None = None

    def update(self, packet: dict) -> dict | None:
        """Process one telemetry packet; return detection state, or None during warmup."""
        self.sample_count += 1
        raw = {k: v for k, v in packet.items() if k not in _META_KEYS}
        self.buffer.append(raw)

        attack_active = bool(packet.get("attack_active", False))
        self._track_onset(attack_active)

        if len(self.buffer) <= self.window_size:
            return None  # still warming up

        t0 = time.perf_counter()
        window = window_from_samples(
            list(self.buffer), self.feature_cols, self.window_size, self.rate_hz
        )
        scaled = transform_windows(self.scaler, window[None, :, :])
        scores, per_feature = self.model.reconstruction_errors(torch.from_numpy(scaled))
        inference_ms = (time.perf_counter() - t0) * 1000.0

        score = float(scores[0])
        tier = self.tracker.update(score)
        attribution = attribute_channels(per_feature[0].numpy(), self.info)
        chan = top_channel(attribution)

        # Latency: first alarm (tier leaves NOMINAL) after attack onset.
        if attack_active and self._onset_sample is not None and tier != NOMINAL:
            if self._latency_s is None:
                self._latency_s = round(
                    (self.sample_count - self._onset_sample) / self.rate_hz, 2
                )

        mono_t = round(self.sample_count / self.rate_hz, 2)
        self.trail.append([
            mono_t,
            round(float(packet.get("true_lat", raw["lat"])), 7),
            round(float(packet.get("true_lon", raw["lon"])), 7),
            round(float(raw["lat"]), 7),
            round(float(raw["lon"]), 7),
            round(score, 5),
            tier,
        ])

        return {
            "t": mono_t,
            "seq": int(raw.get("seq", self.sample_count)),
            "score": round(score, 5),
            "threshold": round(self.threshold, 5),
            "confirm_threshold": round(self.confirm_threshold, 5),
            "tier": tier,
            "top_channel": chan,
            "attribution": {k: round(v, 3) for k, v in attribution.items()},
            "telemetry": {f: float(raw[f]) for f in _CHART_FIELDS if f in raw},
            "reported_lat": round(float(raw["lat"]), 7),
            "reported_lon": round(float(raw["lon"]), 7),
            "true_lat": round(float(packet.get("true_lat", raw["lat"])), 7),
            "true_lon": round(float(packet.get("true_lon", raw["lon"])), 7),
            "attack_active": attack_active,          # ground truth (eval/latency only)
            "attack_type": packet.get("attack_type", "none"),
            "detection_latency_s": self._latency_s,
            "inference_ms": round(inference_ms, 3),
            "trail": list(self.trail),
        }

    def _track_onset(self, attack_active: bool) -> None:
        """Reset latency bookkeeping on each rising/falling attack edge."""
        if attack_active and not self._prev_attack_active:
            self._onset_sample = self.sample_count
            self._latency_s = None
        elif not attack_active and self._prev_attack_active:
            self._onset_sample = None
            self._latency_s = None
        self._prev_attack_active = attack_active


def _write_state_atomic(path: Path, state: dict) -> bool:
    """Atomically write *state* to *path*; return True if it landed.

    On Windows, ``os.replace`` onto a file a reader (the dashboard, polling at
    10 Hz) has momentarily open raises PermissionError (a sharing violation).
    It's transient — the reader closes its handle in milliseconds — so we retry
    briefly, then drop the frame rather than crash the real-time loop.  Dropping
    one 10 Hz state frame is invisible; a crashed detector is not.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as fh:
            json.dump(state, fh)
        for attempt in range(5):
            try:
                os.replace(tmp, path)
                return True
            except PermissionError:
                if attempt == 4:
                    return False  # reader held it too long — drop this frame
                time.sleep(0.02)
        return False
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def main() -> None:
    parser = argparse.ArgumentParser(description="AEGIS-UAV streaming detector")
    parser.add_argument("--host", default=None, help="UDP bind host (default from config)")
    parser.add_argument("--port", type=int, default=None, help="UDP bind port")
    args = parser.parse_args()

    cfg = load_config()
    host = args.host or cfg["telemetry"]["udp_host"]
    port = args.port or cfg["telemetry"]["udp_port"]
    state_path = REPO_ROOT / cfg["paths"]["detector_state"]
    print_every = cfg["stream"]["print_every"]

    detector = StreamingDetector(cfg)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((host, port))
    logger.info(
        f"detector listening on {host}:{port} — window={detector.window_size}, "
        f"threshold={detector.threshold:.4f}"
    )
    logger.info("warming up… (need window_size+1 samples before first score)")

    prev_tier = NOMINAL
    try:
        while True:
            data, _ = sock.recvfrom(65535)
            try:
                packet = json.loads(data)
            except json.JSONDecodeError:
                continue
            state = detector.update(packet)
            if state is None:
                continue
            _write_state_atomic(state_path, state)

            tier = state["tier"]
            if tier != prev_tier:
                if tier == NOMINAL:
                    logger.info(f"[t={state['t']}s] NOMINAL — all channels nominal")
                else:
                    lat = state["detection_latency_s"]
                    logger.warning(
                        f"[t={state['t']}s] {tier} — {state['top_channel'].upper()} channel "
                        f"| score={state['score']:.3f} thr={state['threshold']:.3f}"
                        + (f" latency={lat}s" if lat is not None else "")
                    )
                prev_tier = tier
            elif detector.sample_count % print_every == 0:
                logger.info(
                    f"[t={state['t']}s] {tier} score={state['score']:.3f} "
                    f"inf={state['inference_ms']:.2f}ms"
                )
    except KeyboardInterrupt:
        logger.info("detector stopped")
    finally:
        sock.close()


if __name__ == "__main__":
    main()
