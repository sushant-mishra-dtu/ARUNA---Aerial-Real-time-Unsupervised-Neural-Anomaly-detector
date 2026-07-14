"""Attack injectors for synthetic UAV telemetry.

Each injector takes a *clean* telemetry DataFrame and returns a corrupted copy
**plus** per-row attack labels (0 = normal, 1 = attack).

Labels are for **evaluation only** — they must never be used as a training signal.

All telemetry and attacks operate on **simulated** data; no real MAVLink hardware
link is involved.  The attack *schemas* (GPS spoofing walk-off, packet injection /
flooding, replay of stale frames) mirror real-world UAV cyber-attack patterns
described in the literature.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import pandas as pd
from loguru import logger

# ---------------------------------------------------------------------------
# 1. GPS spoofing — gradual walk-off of reported lat/lon
# ---------------------------------------------------------------------------


def inject_gps_spoofing(
    df: pd.DataFrame,
    *,
    start_frac: float = 0.0,
    end_frac: float = 1.0,
    spoof_rate: Literal["slow", "fast"] = "slow",
    max_offset_deg: float = 0.002,
    degrade_gps_quality: bool = True,
    seed: int = 42,
) -> pd.DataFrame:
    """Inject a GPS spoofing walk-off into *df*.

    Parameters
    ----------
    df : pd.DataFrame
        Clean telemetry with at least ``lat``, ``lon``, ``hdop``,
        ``satellites_visible`` columns.
    start_frac, end_frac : float
        Fraction of the DataFrame where the attack window starts/ends
        (0.0 = first row, 1.0 = last row).
    spoof_rate : ``"slow"`` | ``"fast"``
        ``"slow"`` produces a gradual drift that is hard to detect;
        ``"fast"`` produces a sudden jump.
    max_offset_deg : float
        Maximum lat/lon offset at the end of the ramp (degrees).
    degrade_gps_quality : bool
        If *True*, also corrupt ``hdop`` and ``satellites_visible`` during
        the spoof window to simulate inconsistent GPS state.
    seed : int
        RNG seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        A **copy** of *df* with spoofed GPS fields and ``label`` set to 1
        in the attack window.
    """
    rng = np.random.default_rng(seed)
    out = df.copy()
    n = len(out)
    i_start = int(n * start_frac)
    i_end = int(n * end_frac)
    attack_len = i_end - i_start

    if attack_len <= 0:
        return out

    # Build ramp: slow = linear ramp; fast = step after short ramp
    if spoof_rate == "slow":
        ramp = np.linspace(0, 1, attack_len)
    else:
        # Fast: reach full offset in the first 10 % of the window
        ramp_len = max(int(attack_len * 0.1), 1)
        ramp = np.concatenate([
            np.linspace(0, 1, ramp_len),
            np.ones(attack_len - ramp_len),
        ])

    # Walk-off direction (random bearing, seeded)
    bearing = rng.uniform(0, 2 * math.pi)
    lat_offset = max_offset_deg * np.cos(bearing) * ramp
    lon_offset = max_offset_deg * np.sin(bearing) * ramp

    out.loc[i_start:i_end - 1, "lat"] = (
        out.loc[i_start:i_end - 1, "lat"].values + lat_offset
    )
    out.loc[i_start:i_end - 1, "lon"] = (
        out.loc[i_start:i_end - 1, "lon"].values + lon_offset
    )

    if degrade_gps_quality:
        out.loc[i_start:i_end - 1, "hdop"] = (
            out.loc[i_start:i_end - 1, "hdop"].values
            + rng.uniform(0.5, 2.0, size=attack_len)
        )
        out.loc[i_start:i_end - 1, "satellites_visible"] = (
            np.clip(
                out.loc[i_start:i_end - 1, "satellites_visible"].values
                - rng.integers(2, 5, size=attack_len),
                3,
                16,
            )
        )

    out.loc[i_start:i_end - 1, "label"] = 1
    logger.debug(
        f"GPS spoofing injected ({spoof_rate}): rows {i_start}–{i_end - 1} "
        f"({attack_len} rows, max offset ≈{max_offset_deg:.4f}°)"
    )
    return out


# ---------------------------------------------------------------------------
# 2. Packet injection / flooding
# ---------------------------------------------------------------------------


def inject_packet_flood(
    df: pd.DataFrame,
    *,
    start_frac: float = 0.0,
    end_frac: float = 1.0,
    rate_multiplier: float = 5.0,
    duplicate_seq: bool = True,
    seed: int = 42,
) -> pd.DataFrame:
    """Inject a packet-injection / flooding attack into *df*.

    Within the attack window:
    - ``msg_rate`` is spiked by *rate_multiplier*.
    - ``seq`` numbers are duplicated / out-of-order.
    - ``heartbeat_interval`` shows irregular bursts.

    Parameters
    ----------
    df : pd.DataFrame
        Clean telemetry with ``msg_rate``, ``seq``, ``heartbeat_interval``.
    start_frac, end_frac : float
        Attack window as fraction of DataFrame length.
    rate_multiplier : float
        Factor by which ``msg_rate`` is spiked.
    duplicate_seq : bool
        If *True*, inject duplicate / non-monotonic ``seq`` numbers.
    seed : int
        RNG seed.

    Returns
    -------
    pd.DataFrame
        Corrupted copy with ``label`` = 1 in the attack window.
    """
    rng = np.random.default_rng(seed)
    out = df.copy()
    n = len(out)
    i_start = int(n * start_frac)
    i_end = int(n * end_frac)
    attack_len = i_end - i_start

    if attack_len <= 0:
        return out

    # Spike msg_rate
    burst_noise = rng.uniform(0.8, 1.2, size=attack_len)
    out.loc[i_start:i_end - 1, "msg_rate"] = (
        out.loc[i_start:i_end - 1, "msg_rate"].values * rate_multiplier * burst_noise
    )

    # Irregular heartbeat
    out.loc[i_start:i_end - 1, "heartbeat_interval"] = (
        rng.uniform(0.1, 3.0, size=attack_len)
    )

    # Duplicate / out-of-order seq numbers
    if duplicate_seq:
        base_seq = out.loc[i_start:i_end - 1, "seq"].values.copy()
        # Repeat earlier seq numbers (simulates duplicated packets)
        n_dup = max(attack_len // 5, 1)
        dup_indices = rng.choice(attack_len, size=n_dup, replace=False)
        for idx in dup_indices:
            # Point back to an earlier sequence number
            lookback = rng.integers(1, min(idx + 1, 20) + 1)
            base_seq[idx] = base_seq[max(idx - lookback, 0)]
        out.loc[i_start:i_end - 1, "seq"] = base_seq

    out.loc[i_start:i_end - 1, "label"] = 1
    logger.debug(
        f"Packet flood injected: rows {i_start}–{i_end - 1} "
        f"({attack_len} rows, rate×{rate_multiplier})"
    )
    return out


# ---------------------------------------------------------------------------
# 3. Replay attack
# ---------------------------------------------------------------------------


def inject_replay(
    df: pd.DataFrame,
    *,
    start_frac: float = 0.0,
    end_frac: float = 1.0,
    replay_buffer_s: float = 3.0,
    rate_hz: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    """Inject a replay attack — re-emit a buffer of older telemetry.

    Within the attack window the position, velocity, and attitude channels
    freeze (looping a short buffer captured just before the attack), while the
    UAV would actually be moving.  Timestamps also appear stale / frozen.

    Parameters
    ----------
    df : pd.DataFrame
        Clean telemetry.
    start_frac, end_frac : float
        Attack window as fraction of DataFrame length.
    replay_buffer_s : float
        Duration (seconds) of the replayed segment.
    rate_hz : int
        Telemetry rate used to size the replay buffer.
    seed : int
        RNG seed (for any added noise on the replayed block).

    Returns
    -------
    pd.DataFrame
        Corrupted copy with ``label`` = 1 in the attack window.
    """
    rng = np.random.default_rng(seed)
    out = df.copy()
    n = len(out)
    i_start = int(n * start_frac)
    i_end = int(n * end_frac)
    attack_len = i_end - i_start

    if attack_len <= 0:
        return out

    buf_len = int(replay_buffer_s * rate_hz)
    # Capture a buffer from just before the attack window
    buf_start = max(i_start - buf_len, 0)
    buf_end = i_start
    if buf_end <= buf_start:
        buf_start = max(i_start - 1, 0)
        buf_end = i_start

    # Columns to replay (position, velocity, attitude, GPS state).
    # Split into float and integer columns to avoid dtype mismatch.
    replay_float_cols = [
        "lat", "lon", "alt", "vx", "vy", "vz", "groundspeed",
        "roll", "pitch", "yaw", "hdop",
    ]
    replay_int_cols = ["satellites_visible"]


    buffer_float = out.loc[buf_start:buf_end - 1, replay_float_cols].values
    buffer_int = out.loc[buf_start:buf_end - 1, replay_int_cols].values
    actual_buf_len = len(buffer_float)

    if actual_buf_len == 0:
        return out

    # Tile the buffer to cover the attack window
    tiled_f = np.tile(buffer_float, (math.ceil(attack_len / actual_buf_len), 1))
    tiled_f = tiled_f[:attack_len]
    tiled_f = tiled_f + rng.normal(0, 1e-7, size=tiled_f.shape)

    tiled_i = np.tile(buffer_int, (math.ceil(attack_len / actual_buf_len), 1))
    tiled_i = tiled_i[:attack_len]

    out.loc[i_start:i_end - 1, replay_float_cols] = tiled_f
    out.loc[i_start:i_end - 1, replay_int_cols] = tiled_i

    # Freeze timestamps to simulate stale data
    frozen_ts = out.loc[i_start, "timestamp"]
    out.loc[i_start:i_end - 1, "timestamp"] = frozen_ts

    out.loc[i_start:i_end - 1, "label"] = 1
    logger.debug(
        f"Replay injected: rows {i_start}–{i_end - 1} "
        f"({attack_len} rows, buffer={actual_buf_len} frames)"
    )
    return out


# ---------------------------------------------------------------------------
# Composite injection helper
# ---------------------------------------------------------------------------


def inject_all_attacks(
    df: pd.DataFrame,
    *,
    seed: int = 42,
) -> pd.DataFrame:
    """Inject all three attacks at non-overlapping intervals into *df*.

    Attack schedule (fractions of total length):
    - GPS spoofing (slow):  10 %–25 %
    - Packet flooding:      40 %–55 %
    - Replay:               70 %–85 %

    Returns a single DataFrame with ``label`` = 1 wherever an attack is active.
    """
    out = df.copy()
    out["label"] = 0  # ensure clean baseline

    out = inject_gps_spoofing(
        out, start_frac=0.10, end_frac=0.25,
        spoof_rate="slow", seed=seed,
    )
    out = inject_packet_flood(
        out, start_frac=0.40, end_frac=0.55,
        seed=seed + 10,
    )
    out = inject_replay(
        out, start_frac=0.70, end_frac=0.85,
        seed=seed + 20,
    )

    n_attack = int((out["label"] == 1).sum())
    logger.info(
        f"All attacks injected: {n_attack}/{len(out)} rows labelled "
        f"({100 * n_attack / len(out):.1f} %)"
    )
    return out
