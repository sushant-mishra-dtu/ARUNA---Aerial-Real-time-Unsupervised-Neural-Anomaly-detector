"""Feature extraction and sliding-window construction for the anomaly detector.

Raw absolute position (lat/lon) is deliberately excluded from the feature set —
it does not generalize across missions.  Instead, derived *dynamics-consistency*
features expose position-channel attacks:

- ``gps_speed``       — speed computed from consecutive lat/lon fixes (m/s).
- ``speed_mismatch``  — |gps_speed − reported groundspeed|.  A GPS walk-off moves
  the reported position without a matching velocity, so this diverges even when
  every individual fix looks plausible.
- ``ts_delta_ratio``  — timestamp delta / expected dt (1 normal, 0 frozen/replay).
- ``seq_delta``       — sequence-number increment (1 normal, ≤ 0 on duplicates).

Windows never span a ``flight_id`` boundary (concatenated flights are separate
missions — a window across the seam would contain a fake discontinuity).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"

# Approximate metres-per-degree at ~13°N (matches telemetry_generator).
_M_PER_DEG_LAT = 111_320.0
_M_PER_DEG_LON = 111_320.0 * math.cos(math.radians(12.97))


def load_config(path: Path = CONFIG_PATH) -> dict:
    """Load YAML config from *path*."""
    with open(path) as f:
        return yaml.safe_load(f)


def add_derived_features(df: pd.DataFrame, *, rate_hz: int = 10) -> pd.DataFrame:
    """Return a copy of *df* with the derived consistency features appended.

    Derivatives are computed within each ``flight_id`` group (or the whole
    frame if the column is absent) so no feature leaks across flights.
    """
    out = df.copy()
    dt = 1.0 / rate_hz

    def _per_flight(g: pd.DataFrame) -> pd.DataFrame:
        dlat_m = g["lat"].diff().fillna(0.0) * _M_PER_DEG_LAT
        dlon_m = g["lon"].diff().fillna(0.0) * _M_PER_DEG_LON
        gps_speed = np.sqrt(dlat_m**2 + dlon_m**2) / dt
        # First row has no previous fix — assume consistency with reported speed.
        gps_speed.iloc[0] = g["groundspeed"].iloc[0]

        ts_delta = g["timestamp"].diff().fillna(dt)
        seq_delta = g["seq"].diff().fillna(1.0)

        g = g.copy()
        g["gps_speed"] = gps_speed
        g["speed_mismatch"] = (gps_speed - g["groundspeed"]).abs()
        g["ts_delta_ratio"] = ts_delta / dt
        g["seq_delta"] = seq_delta
        return g

    if "flight_id" in out.columns:
        out = (
            out.groupby("flight_id", group_keys=False)[out.columns]
            .apply(_per_flight)
            .reset_index(drop=True)
        )
    else:
        out = _per_flight(out)
    return out


def make_windows(
    df: pd.DataFrame,
    feature_cols: list[str],
    *,
    window_size: int = 30,
    stride: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slice *df* into sliding windows of shape ``(N, window_size, F)``.

    Windows are built within each ``flight_id`` group so they never span a
    flight boundary.  Each window is labelled by its **last** timestep (the
    detection point in a streaming setting) and tagged with that timestep's
    row index into *df*.

    Returns
    -------
    (windows, labels, end_indices)
        ``windows``     — float32 array (N, W, F)
        ``labels``      — int array (N,), label of the window's last timestep
        ``end_indices`` — int array (N,), df row index of the last timestep
    """
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")

    groups = (
        [g for _, g in df.groupby("flight_id", sort=False)]
        if "flight_id" in df.columns
        else [df]
    )

    windows: list[np.ndarray] = []
    labels: list[int] = []
    end_indices: list[int] = []

    for g in groups:
        values = g[feature_cols].to_numpy(dtype=np.float32)
        g_labels = (
            g["label"].to_numpy(dtype=np.int64)
            if "label" in g.columns
            else np.zeros(len(g), dtype=np.int64)
        )
        g_index = g.index.to_numpy()
        for start in range(0, len(g) - window_size + 1, stride):
            end = start + window_size
            windows.append(values[start:end])
            labels.append(int(g_labels[end - 1]))
            end_indices.append(int(g_index[end - 1]))

    if not windows:
        raise ValueError(
            f"No windows produced: need >= {window_size} rows per flight, got {len(df)} total"
        )
    return np.stack(windows), np.asarray(labels), np.asarray(end_indices)


def prepare_windows(
    csv_path: Path,
    cfg: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Load a telemetry CSV, add derived features, and window it per config.

    Returns ``(windows, labels, end_indices, feature_cols)`` where
    ``feature_cols`` is the raw + derived feature order used for the arrays.
    """
    df = pd.read_csv(csv_path)
    df = add_derived_features(df, rate_hz=cfg["telemetry"]["rate_hz"])
    feature_cols = list(cfg["features"]["columns"]) + list(cfg["features"]["derived"])
    windows, labels, end_indices = make_windows(
        df,
        feature_cols,
        window_size=cfg["features"]["window_size"],
        stride=cfg["features"]["stride"],
    )
    return windows, labels, end_indices, feature_cols
