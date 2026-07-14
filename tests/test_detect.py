"""Tests for the Phase 3 streaming pipeline.

Covers:
- streaming feature windowing matches the batch training pipeline exactly
- the live StreamAttacker reproduces each attack signature
- the control-file toggle round-trips and normalizes aliases
- end-to-end: the detector alarms on a live GPS spoof and attributes it to the
  GPS channel, then recovers to NOMINAL after the attack clears (integration
  test, skipped if trained artifacts are absent)
"""

from __future__ import annotations

import numpy as np
import pytest

from aegis_uav.data.features import (
    REPO_ROOT,
    add_derived_features,
    load_config,
    make_windows,
)
from aegis_uav.detect import window_from_samples
from aegis_uav.severity import NOMINAL
from aegis_uav.sim.control import (
    GPS_SPOOF,
    PACKET_FLOOD,
    REPLAY,
    normalize_attack,
    read_control,
    write_control,
)
from aegis_uav.sim.live_attacks import StreamAttacker
from aegis_uav.sim.telemetry_generator import generate_telemetry

CFG = load_config()
FEATURE_COLS = list(CFG["features"]["columns"]) + list(CFG["features"]["derived"])
W = CFG["features"]["window_size"]
ARTIFACTS_READY = (REPO_ROOT / CFG["paths"]["model"]).exists()


@pytest.fixture(scope="module")
def flight():
    return generate_telemetry(rate_hz=10, seed=11, duration_per_leg_s=12.0, loiter_s=2.0)


# ---------------------------------------------------------------------------
# Streaming windowing matches the batch pipeline
# ---------------------------------------------------------------------------


class TestStreamingWindowConsistency:
    def test_matches_batch_window(self, flight) -> None:
        """A window built from a rolling buffer equals the batch window ending
        at the same row — proving the detector sees exactly what training saw."""
        batch = add_derived_features(flight, rate_hz=10)
        windows, _, ends = make_windows(batch, FEATURE_COLS, window_size=W, stride=1)

        # Pick a window well past the start so its rows have real predecessors.
        k = 40
        end_row = int(ends[k])
        # Feed rows [end_row-W .. end_row] (W+1 samples) through the streaming path.
        raw_samples = flight.iloc[end_row - W : end_row + 1].to_dict("records")
        stream_window = window_from_samples(raw_samples, FEATURE_COLS, W, rate_hz=10)

        np.testing.assert_allclose(stream_window, windows[k], rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# Live attacker signatures
# ---------------------------------------------------------------------------


class TestStreamAttacker:
    def test_inactive_is_passthrough(self, flight) -> None:
        atk = StreamAttacker(rate_hz=10, seed=1)
        sample = flight.iloc[100].to_dict()
        out, meta = atk.apply(sample)
        assert meta["attack_active"] is False
        assert out["lat"] == sample["lat"]
        assert out["msg_rate"] == sample["msg_rate"]

    def test_gps_spoof_walks_off_and_grows(self, flight) -> None:
        atk = StreamAttacker(rate_hz=10, seed=1)
        atk.set_attack(GPS_SPOOF)
        offsets = []
        for i in range(100, 130):
            sample = flight.iloc[i].to_dict()
            out, meta = atk.apply(sample)
            assert meta["true_lat"] == sample["lat"]  # ground truth preserved
            offsets.append(abs(out["lat"] - sample["lat"]) + abs(out["lon"] - sample["lon"]))
        # Walk-off grows monotonically over the first samples.
        assert offsets[-1] > offsets[0]
        assert offsets[5] > offsets[0]

    def test_gps_spoof_ramps_down_on_clear(self, flight) -> None:
        atk = StreamAttacker(rate_hz=10, seed=1)
        atk.set_attack(GPS_SPOOF)
        for i in range(100, 120):
            atk.apply(flight.iloc[i].to_dict())
        atk.set_attack(None)
        first = None
        last = None
        for i in range(120, 200):
            sample = flight.iloc[i % len(flight)].to_dict()
            out, _ = atk.apply(sample)
            dev = abs(out["lat"] - sample["lat"]) + abs(out["lon"] - sample["lon"])
            first = dev if first is None else first
            last = dev
        assert last < first  # offset decays back toward the true path

    def test_packet_flood_spikes_rate(self, flight) -> None:
        atk = StreamAttacker(rate_hz=10, seed=1, flood_rate_multiplier=5.0)
        atk.set_attack(PACKET_FLOOD)
        sample = flight.iloc[100].to_dict()
        out, _ = atk.apply(sample)
        assert out["msg_rate"] > sample["msg_rate"] * 3

    def test_replay_freezes_timestamp(self, flight) -> None:
        atk = StreamAttacker(rate_hz=10, seed=1, replay_buffer_s=2.0)
        # Prime the clean history so the replay buffer is non-empty.
        for i in range(50, 90):
            atk.apply(flight.iloc[i].to_dict())
        atk.set_attack(REPLAY)
        timestamps = []
        for i in range(90, 110):
            sample = flight.iloc[i].to_dict()
            sample["timestamp"] = float(i)  # distinct incoming timestamps
            out, _ = atk.apply(sample)
            timestamps.append(out["timestamp"])
        assert len(set(timestamps)) == 1, "replay must freeze the timestamp"


# ---------------------------------------------------------------------------
# Control-file toggle
# ---------------------------------------------------------------------------


class TestControl:
    def test_normalize_aliases(self) -> None:
        assert normalize_attack("gps") == GPS_SPOOF
        assert normalize_attack("spoof") == GPS_SPOOF
        assert normalize_attack("flood") == PACKET_FLOOD
        assert normalize_attack("inject") == PACKET_FLOOD
        assert normalize_attack("replay") == REPLAY
        assert normalize_attack("clear") is None
        assert normalize_attack(None) is None

    def test_unknown_raises(self) -> None:
        with pytest.raises(ValueError):
            normalize_attack("nonsense")

    def test_roundtrip(self, tmp_path) -> None:
        p = tmp_path / "control.json"
        write_control(p, "gps")
        assert read_control(p) == GPS_SPOOF
        write_control(p, "clear")
        assert read_control(p) is None

    def test_missing_file_is_none(self, tmp_path) -> None:
        assert read_control(tmp_path / "does_not_exist.json") is None


# ---------------------------------------------------------------------------
# End-to-end detection (needs trained artifacts)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not ARTIFACTS_READY, reason="trained artifacts not present")
class TestEndToEndDetection:
    def _run(self, packets):
        from aegis_uav.detect import StreamingDetector

        detector = StreamingDetector(CFG)
        states = []
        for pkt in packets:
            s = detector.update(pkt)
            if s is not None:
                states.append(s)
        return states

    def test_spoof_detected_and_attributed(self) -> None:
        # In-distribution flight: same dynamics as training (default leg/loiter
        # durations), fresh seed the model never saw. Matches what the publisher
        # actually streams, so clean data scores low.
        flight = generate_telemetry(rate_hz=10, seed=99)
        atk = StreamAttacker(rate_hz=10, seed=3)
        packets = []
        # clean samples, then spoofed, then clean (recovery).
        schedule = [(120, None), (80, GPS_SPOOF), (120, None)]
        idx = 0
        for count, attack in schedule:
            atk.set_attack(attack)
            for _ in range(count):
                sample = flight.iloc[idx % len(flight)].to_dict()
                sample["seq"] = idx + 1
                sample["timestamp"] = round((idx + 1) * 0.1, 4)
                corrupted, meta = atk.apply(sample)
                packets.append({**corrupted, **meta})
                idx += 1

        states = self._run(packets)
        tiers = [s["tier"] for s in states]

        # Clean warmup stays nominal.
        assert tiers[10] == NOMINAL
        # Spoof window produces at least one confirmed/suspicious alarm...
        alarmed = [s for s in states if s["attack_active"] and s["tier"] != NOMINAL]
        assert alarmed, "spoof should raise an alarm"
        # ...attributed to the GPS channel.
        assert any(s["top_channel"] == "gps" for s in alarmed)
        # A latency was measured.
        assert any(s["detection_latency_s"] is not None for s in alarmed)
        # Recovers to nominal by the end (no false-alarm lock-up).
        assert tiers[-1] == NOMINAL
