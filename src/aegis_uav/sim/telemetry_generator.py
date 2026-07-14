"""Synthetic telemetry generator for a simulated UAV multi-waypoint mission.

All telemetry is **synthetically generated** — no real airframe or hardware is involved.
The flight dynamics model is simplified to produce *flight-like* data (smooth waypoint
following, correlated position/velocity, monotonic battery drain, Gaussian sensor noise)
that is realistic enough to train and evaluate an anomaly detector.

Attack labels in generated datasets are for **evaluation only** and must never be used
as a training signal.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from loguru import logger

# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"


def load_config(path: Path = CONFIG_PATH) -> dict:
    """Load YAML config from *path*."""
    with open(path) as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Waypoint mission definition
# ---------------------------------------------------------------------------

# A simple box-pattern mission near Bengaluru, India (simulated coordinates).
# Each waypoint: (lat, lon, target_alt_m)
DEFAULT_WAYPOINTS: list[tuple[float, float, float]] = [
    (12.9716, 77.5946, 100.0),   # takeoff / home
    (12.9750, 77.5946, 120.0),   # north
    (12.9750, 77.5990, 130.0),   # north-east
    (12.9716, 77.5990, 120.0),   # east (return south)
    (12.9716, 77.5946, 100.0),   # back to home
]

# Approximate metres-per-degree at ~13°N latitude
_M_PER_DEG_LAT = 111_320.0
_M_PER_DEG_LON = 111_320.0 * math.cos(math.radians(12.97))


def _deg_to_m(dlat: float, dlon: float) -> tuple[float, float]:
    """Convert small lat/lon deltas to approximate metre offsets."""
    return dlat * _M_PER_DEG_LAT, dlon * _M_PER_DEG_LON


def _m_to_deg(dm_lat: float, dm_lon: float) -> tuple[float, float]:
    """Convert metre offsets back to lat/lon deltas."""
    return dm_lat / _M_PER_DEG_LAT, dm_lon / _M_PER_DEG_LON


# ---------------------------------------------------------------------------
# Simulated flight dynamics
# ---------------------------------------------------------------------------

def generate_telemetry(
    *,
    rate_hz: int = 10,
    seed: int = 42,
    waypoints: list[tuple[float, float, float]] | None = None,
    duration_per_leg_s: float = 30.0,
    loiter_s: float = 5.0,
) -> pd.DataFrame:
    """Generate a synthetic telemetry DataFrame for a multi-waypoint mission.

    The UAV smoothly flies between *waypoints* at *rate_hz* Hz.  Position,
    velocity, attitude, battery, and link-quality channels are all correlated
    and physically plausible.  Randomness is seeded from *seed* for
    reproducibility.

    Returns a DataFrame with the full per-timestep schema (see module docstring
    for field list).  ``label`` is 0 for every row (all data is normal).

    **Note:** this is a *synthetic* flight — no real hardware or ArduPilot SITL
    is involved.
    """
    rng = np.random.default_rng(seed)
    waypoints = waypoints or DEFAULT_WAYPOINTS

    records: list[dict] = []
    dt = 1.0 / rate_hz

    # State initialisation at first waypoint
    lat, lon, alt = waypoints[0]
    vx, vy, vz = 0.0, 0.0, 0.0
    roll, pitch, yaw = 0.0, 0.0, 0.0
    battery_v = 16.8  # 4S LiPo fully charged (simulated)
    seq = 0

    # Constants for dynamics
    nominal_speed_mps = 12.0  # reference speed for battery-load scaling

    yaw_rate = math.radians(30)   # rad/s max
    battery_drain_rate = 0.0004   # V per timestep under load (simulated)
    idle_drain_rate = 0.0001      # V per timestep while loitering (simulated)

    for leg_idx in range(len(waypoints) - 1):
        wp_from = waypoints[leg_idx]
        wp_to = waypoints[leg_idx + 1]

        # Total leg distance in metres
        dlat_m, dlon_m = _deg_to_m(wp_to[0] - wp_from[0], wp_to[1] - wp_from[1])
        dalt = wp_to[2] - wp_from[2]


        # Target heading
        target_yaw = math.atan2(dlon_m, dlat_m)

        # Previous TRUE (noise-free) position: velocities are computed as the
        # actual derivative of the flown path so position and velocity stay
        # physically consistent (a GPS spoof breaks exactly this consistency).
        prev_true = (wp_from[0], wp_from[1], wp_from[2])

        n_steps = int(duration_per_leg_s * rate_hz)
        for i in range(n_steps):
            t_frac = i / max(n_steps - 1, 1)

            # Smooth S-curve interpolation for position (ease-in / ease-out)
            s = 3 * t_frac**2 - 2 * t_frac**3

            target_lat = wp_from[0] + (wp_to[0] - wp_from[0]) * s
            target_lon = wp_from[1] + (wp_to[1] - wp_from[1]) * s
            target_alt = wp_from[2] + dalt * s

            # Smooth yaw towards target heading
            yaw_err = (target_yaw - yaw + math.pi) % (2 * math.pi) - math.pi
            yaw += np.clip(yaw_err, -yaw_rate * dt, yaw_rate * dt)

            # Position with small sensor noise
            lat = target_lat + rng.normal(0, 2e-6)
            lon = target_lon + rng.normal(0, 2e-6)
            alt = target_alt + rng.normal(0, 0.3)

            # Velocity = derivative of the TRUE (noise-free) path, so reported
            # groundspeed stays consistent with movement between GPS fixes.
            # A GPS spoof shifts position without a matching velocity, which is
            # exactly the inconsistency the detector's speed_mismatch feature sees.
            dtrue_lat_m, dtrue_lon_m = _deg_to_m(
                target_lat - prev_true[0], target_lon - prev_true[1]
            )
            vx = dtrue_lat_m / dt + rng.normal(0, 0.1)
            vy = dtrue_lon_m / dt + rng.normal(0, 0.1)
            vz = (target_alt - prev_true[2]) / dt + rng.normal(0, 0.05)
            groundspeed = math.sqrt(vx**2 + vy**2)
            prev_true = (target_lat, target_lon, target_alt)

            # Attitude: small roll through turns, pitch proportional to climb
            roll = math.degrees(0.1 * math.sin(2 * math.pi * t_frac)) + rng.normal(0, 0.3)
            pitch = math.degrees(math.atan2(vz, max(groundspeed, 0.1))) + rng.normal(0, 0.2)

            # Battery: slow monotonic drain (simulated)
            battery_v -= battery_drain_rate + rng.normal(0, 1e-5)
            battery_current = 8.0 + 4.0 * (groundspeed / nominal_speed_mps) + rng.normal(0, 0.2)

            # GPS quality (simulated)
            satellites_visible = int(np.clip(rng.normal(12, 1), 6, 16))
            hdop = float(np.clip(rng.normal(0.9, 0.1), 0.5, 2.0))
            fix_type = 3  # 3D fix (simulated)

            # Occasional benign GPS jitter (simulated)
            if rng.random() < 0.02:
                lat += rng.normal(0, 8e-6)
                lon += rng.normal(0, 8e-6)
                hdop += rng.uniform(0.1, 0.3)

            # Link quality (simulated)
            msg_rate = rate_hz + rng.normal(0, 0.3)
            heartbeat_interval = 1.0 + rng.normal(0, 0.02)
            rssi = int(np.clip(rng.normal(220, 10), 100, 254))
            seq += 1

            timestamp = len(records) * dt

            records.append({
                "timestamp": round(timestamp, 4),
                "lat": lat,
                "lon": lon,
                "alt": round(alt, 2),
                "satellites_visible": satellites_visible,
                "hdop": round(hdop, 3),
                "fix_type": fix_type,
                "vx": round(vx, 4),
                "vy": round(vy, 4),
                "vz": round(vz, 4),
                "groundspeed": round(groundspeed, 4),
                "roll": round(roll, 4),
                "pitch": round(pitch, 4),
                "yaw": round(math.degrees(yaw) % 360, 4),
                "battery_voltage": round(battery_v, 4),
                "battery_current": round(battery_current, 4),
                "msg_rate": round(msg_rate, 4),
                "heartbeat_interval": round(heartbeat_interval, 4),
                "rssi": rssi,
                "seq": seq,
                "label": 0,
            })

        # Loiter at waypoint (simulated hover)
        n_loiter = int(loiter_s * rate_hz)
        for _ in range(n_loiter):
            lat_l = wp_to[0] + rng.normal(0, 1e-6)
            lon_l = wp_to[1] + rng.normal(0, 1e-6)
            alt_l = wp_to[2] + rng.normal(0, 0.2)
            battery_v -= idle_drain_rate + rng.normal(0, 1e-5)
            battery_current_l = 4.0 + rng.normal(0, 0.15)
            satellites_visible_l = int(np.clip(rng.normal(12, 1), 6, 16))
            hdop_l = float(np.clip(rng.normal(0.85, 0.08), 0.5, 2.0))
            rssi_l = int(np.clip(rng.normal(220, 10), 100, 254))
            seq += 1
            timestamp = len(records) * dt

            records.append({
                "timestamp": round(timestamp, 4),
                "lat": lat_l,
                "lon": lon_l,
                "alt": round(alt_l, 2),
                "satellites_visible": satellites_visible_l,
                "hdop": round(hdop_l, 3),
                "fix_type": 3,
                "vx": round(rng.normal(0, 0.05), 4),
                "vy": round(rng.normal(0, 0.05), 4),
                "vz": round(rng.normal(0, 0.02), 4),
                "groundspeed": round(abs(rng.normal(0, 0.05)), 4),
                "roll": round(rng.normal(0, 0.2), 4),
                "pitch": round(rng.normal(0, 0.2), 4),
                "yaw": round(math.degrees(yaw) % 360, 4),
                "battery_voltage": round(battery_v, 4),
                "battery_current": round(battery_current_l, 4),
                "msg_rate": round(rate_hz + rng.normal(0, 0.3), 4),
                "heartbeat_interval": round(1.0 + rng.normal(0, 0.02), 4),
                "rssi": rssi_l,
                "seq": seq,
                "label": 0,
            })

    df = pd.DataFrame(records)
    logger.info(
        f"Generated {len(df)} synthetic telemetry rows "
        f"({len(waypoints)-1} legs, {rate_hz} Hz, seed={seed})"
    )
    return df


# ---------------------------------------------------------------------------
# Dataset splits & CLI entry-point
# ---------------------------------------------------------------------------


def generate_datasets(cfg: dict | None = None) -> dict[str, Path]:
    """Generate train / val / attack-eval CSVs and return their paths.

    The function reads parameters from *cfg* (or ``configs/default.yaml``).
    Attack injection is delegated to :mod:`aegis_uav.sim.attacks`.

    Training data is *n_train_flights* independent normal flights (different
    seeds) concatenated with a ``flight_id`` column; validation and the attack
    base are entire held-out flights so the threshold is tuned on data the
    model never saw.  Sliding windows must never span a flight boundary —
    downstream windowing groups by ``flight_id``.
    """
    if cfg is None:
        cfg = load_config()

    rate_hz: int = cfg["telemetry"]["rate_hz"]
    seed: int = cfg["seed"]
    n_train: int = cfg["telemetry"].get("n_train_flights", 1)

    # --- Train: n independent normal flights, val/attack: held-out flights --
    train_flights = []
    for k in range(n_train):
        df_k = generate_telemetry(rate_hz=rate_hz, seed=seed + k)
        df_k.insert(0, "flight_id", k)
        train_flights.append(df_k)
    df_train = pd.concat(train_flights, ignore_index=True)

    df_val = generate_telemetry(rate_hz=rate_hz, seed=seed + n_train)
    df_val.insert(0, "flight_id", 0)

    df_attack_base = generate_telemetry(rate_hz=rate_hz, seed=seed + n_train + 1)
    df_attack_base.insert(0, "flight_id", 0)

    # --- Attack eval --------------------------------------------------------
    from aegis_uav.sim.attacks import inject_all_attacks  # noqa: E402 – deferred import

    df_attack = inject_all_attacks(df_attack_base, seed=seed)

    # --- Write CSVs ---------------------------------------------------------
    data_dir = REPO_ROOT / cfg["paths"]["data_dir"]
    data_dir.mkdir(parents=True, exist_ok=True)

    paths: dict[str, Path] = {}
    for name, df in [
        ("normal_train", df_train),
        ("normal_val", df_val),
        ("attack_eval", df_attack),
    ]:
        p = data_dir / f"{name}.csv"
        df.to_csv(p, index=False)
        paths[name] = p
        logger.info(f"Wrote {name}: {len(df)} rows → {p}")

    return paths


# ---------------------------------------------------------------------------
# Plotting utility
# ---------------------------------------------------------------------------


def plot_datasets(cfg: dict | None = None) -> Path:
    """Create a multi-panel diagnostic plot and save to ``data/synthetic/diagnostics.png``.

    Panels: lat/lon path, altitude, groundspeed, battery voltage, msg_rate.
    Colour-coded by label (0 = normal, 1 = attack).
    """
    import matplotlib

    matplotlib.use("Agg")  # non-interactive backend
    import matplotlib.pyplot as plt

    if cfg is None:
        cfg = load_config()

    data_dir = REPO_ROOT / cfg["paths"]["data_dir"]
    plots_path = data_dir / "diagnostics.png"

    train = pd.read_csv(data_dir / "normal_train.csv")
    attack = pd.read_csv(data_dir / "attack_eval.csv")

    fig, axes = plt.subplots(3, 2, figsize=(16, 14))
    fig.suptitle(
        "AEGIS-UAV Phase 1 — Synthetic Telemetry Diagnostics\n"
        "(all data is simulated — no real hardware)",
        fontsize=13,
        fontweight="bold",
    )

    # 1. Lat/Lon path — normal
    ax = axes[0, 0]
    ax.plot(train["lon"], train["lat"], ".-", markersize=1, alpha=0.6)
    ax.set_title("Normal flight path (simulated)")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")

    # 2. Lat/Lon path — attack
    ax = axes[0, 1]
    normal_mask = attack["label"] == 0
    ax.plot(
        attack.loc[normal_mask, "lon"],
        attack.loc[normal_mask, "lat"],
        "b.", markersize=1, alpha=0.5, label="normal",
    )
    ax.plot(
        attack.loc[~normal_mask, "lon"],
        attack.loc[~normal_mask, "lat"],
        "r.", markersize=2, alpha=0.7, label="attack",
    )
    ax.set_title("Attack eval path (simulated)")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.legend(fontsize=8)

    # Helper for time-series panels
    def _ts_panel(ax: plt.Axes, col: str, title: str) -> None:
        ax.plot(attack["timestamp"], attack[col], "b-", alpha=0.4, linewidth=0.6, label="data")
        atk_idx = attack["label"] == 1
        ax.scatter(
            attack.loc[atk_idx, "timestamp"],
            attack.loc[atk_idx, col],
            c="red", s=3, alpha=0.7, label="attack",
        )
        ax.set_title(title)
        ax.set_xlabel("Time (s)")
        ax.legend(fontsize=7)

    _ts_panel(axes[1, 0], "alt", "Altitude (m) — attack eval")
    _ts_panel(axes[1, 1], "groundspeed", "Groundspeed (m/s) — attack eval")
    _ts_panel(axes[2, 0], "battery_voltage", "Battery voltage (V) — attack eval")
    _ts_panel(axes[2, 1], "msg_rate", "Message rate (Hz) — attack eval")

    plt.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(plots_path, dpi=150)
    plt.close(fig)
    logger.info(f"Diagnostic plot saved → {plots_path}")
    return plots_path


# ---------------------------------------------------------------------------
# __main__ entry-point
# ---------------------------------------------------------------------------

def main() -> None:
    """CLI entry-point: ``python -m aegis_uav.sim.telemetry_generator [--plot]``."""
    import sys

    cfg = load_config()
    paths = generate_datasets(cfg)
    logger.info(f"All datasets written: {list(paths.keys())}")

    if "--plot" in sys.argv:
        plot_datasets(cfg)


if __name__ == "__main__":
    main()
