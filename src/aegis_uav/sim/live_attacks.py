"""Streaming (per-sample) attack applier for the live pipeline.

The batch injectors in :mod:`aegis_uav.sim.attacks` corrupt a whole DataFrame
at once — perfect for building the labelled eval set.  Live detection needs
the same attacks applied *one sample at a time* so they can be toggled mid-
stream, which requires per-attack state (an accumulating GPS walk-off, a replay
buffer, etc.).  This class provides that; the corruption patterns mirror the
batch versions so the model sees the same signatures it was evaluated on.

The returned metadata (true position, ground-truth attack flag) is for the
dashboard map and latency measurement **only** — the detector never uses it to
decide whether to alarm.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np

from aegis_uav.data.features import _M_PER_DEG_LAT, _M_PER_DEG_LON

# Fields the replay attack freezes (position / velocity / attitude / GPS state).
_REPLAY_FIELDS = (
    "lat", "lon", "alt", "vx", "vy", "vz", "groundspeed",
    "roll", "pitch", "yaw", "hdop", "satellites_visible",
)


class StreamAttacker:
    """Applies a toggle-able attack to a telemetry sample stream.

    Call :meth:`set_attack` to change the active attack (canonical id from
    :mod:`aegis_uav.sim.control`, or None) and :meth:`apply` on each sample.
    """

    def __init__(
        self,
        *,
        rate_hz: int = 10,
        seed: int = 42,
        spoof_drift_up_m: float = 1.1,
        spoof_drift_down_m: float = 0.3,
        spoof_max_offset_m: float = 400.0,
        flood_rate_multiplier: float = 5.0,
        replay_buffer_s: float = 3.0,
    ) -> None:
        self.rate_hz = rate_hz
        self.rng = np.random.default_rng(seed)
        self.spoof_drift_up_m = spoof_drift_up_m
        self.spoof_drift_down_m = spoof_drift_down_m
        self.spoof_max_offset_m = spoof_max_offset_m
        self.flood_rate_multiplier = flood_rate_multiplier

        self.active: str | None = None

        # GPS walk-off state: signed offset (metres) along a fixed bearing.
        self._offset_m = 0.0
        self._bearing = 0.0

        # Replay state.
        self._clean_history: deque[dict] = deque(maxlen=int(replay_buffer_s * rate_hz))
        self._replay_buffer: list[dict] = []
        self._replay_idx = 0
        self._replay_frozen_ts: float | None = None

    def set_attack(self, attack: str | None) -> None:
        """Change the active attack, resetting per-attack state on transition."""
        if attack == self.active:
            return
        if attack == "gps_spoof":
            # New random walk-off bearing each time the spoof is (re)armed.
            self._bearing = float(self.rng.uniform(0, 2 * math.pi))
        if attack == "replay":
            # Capture whatever clean history we have to loop.
            self._replay_buffer = [dict(s) for s in self._clean_history]
            self._replay_idx = 0
            self._replay_frozen_ts = None
        self.active = attack

    def apply(self, sample: dict) -> tuple[dict, dict]:
        """Return ``(corrupted_sample, metadata)`` for one telemetry sample."""
        # Remember the clean sample so replay always has fresh material to loop.
        self._clean_history.append(dict(sample))

        out = dict(sample)
        meta = {
            "attack_active": self.active is not None,
            "attack_type": self.active or "none",
            "true_lat": sample["lat"],
            "true_lon": sample["lon"],
        }

        if self.active == "gps_spoof":
            self._apply_gps_spoof(sample, out)
        elif self.active == "packet_flood":
            self._apply_packet_flood(sample, out)
        elif self.active == "replay":
            self._apply_replay(out)
        else:
            # No active attack: let any residual walk-off ramp gently back to 0
            # so the reported path rejoins the true path without a detectable jump.
            if self._offset_m > 0:
                self._offset_m = max(0.0, self._offset_m - self.spoof_drift_down_m)
                self._offset_to_position(sample, out)

        return out, meta

    # -- individual attacks --------------------------------------------------

    def _apply_gps_spoof(self, sample: dict, out: dict) -> None:
        """Grow the walk-off offset and shift reported position along a bearing.

        The *rate of change* of position (not the absolute offset) is what the
        detector's speed-mismatch feature sees, so a sustained drift keeps the
        alarm live while a frozen offset would fade — realistic spoofer physics.
        """
        self._offset_m = min(self.spoof_max_offset_m, self._offset_m + self.spoof_drift_up_m)
        self._offset_to_position(sample, out)
        # Inconsistent GPS quality, matching the batch spoof signature.
        out["hdop"] = sample["hdop"] + float(self.rng.uniform(0.5, 2.0))
        out["satellites_visible"] = int(
            max(3, sample["satellites_visible"] - self.rng.integers(2, 5))
        )

    def _offset_to_position(self, sample: dict, out: dict) -> None:
        off_lat = self._offset_m * math.cos(self._bearing) / _M_PER_DEG_LAT
        off_lon = self._offset_m * math.sin(self._bearing) / _M_PER_DEG_LON
        out["lat"] = sample["lat"] + off_lat
        out["lon"] = sample["lon"] + off_lon

    def _apply_packet_flood(self, sample: dict, out: dict) -> None:
        out["msg_rate"] = (
            sample["msg_rate"] * self.flood_rate_multiplier * float(self.rng.uniform(0.8, 1.2))
        )
        out["heartbeat_interval"] = float(self.rng.uniform(0.1, 3.0))
        # Duplicate / out-of-order sequence numbers on ~30% of samples.
        if self.rng.random() < 0.3:
            out["seq"] = int(sample["seq"] - self.rng.integers(1, 10))

    def _apply_replay(self, out: dict) -> None:
        if not self._replay_buffer:
            return
        frame = self._replay_buffer[self._replay_idx % len(self._replay_buffer)]
        self._replay_idx += 1
        for field in _REPLAY_FIELDS:
            if field in frame:
                out[field] = frame[field]
        # Freeze the timestamp so the detector's ts_delta_ratio collapses to 0.
        if self._replay_frozen_ts is None:
            self._replay_frozen_ts = out["timestamp"]
        out["timestamp"] = self._replay_frozen_ts
