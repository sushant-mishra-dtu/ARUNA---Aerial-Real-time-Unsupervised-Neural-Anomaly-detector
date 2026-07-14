"""Tests for attack injectors and telemetry generator.

Verifies that:
- Each injector actually modifies the targeted channels.
- Returned labels are aligned with corruption windows.
- Normal data carries label 0 everywhere.
- Generation is deterministic under a fixed seed.
"""

from __future__ import annotations

import pandas as pd
import pytest

from aegis_uav.sim.attacks import (
    inject_all_attacks,
    inject_gps_spoofing,
    inject_packet_flood,
    inject_replay,
)
from aegis_uav.sim.telemetry_generator import generate_telemetry

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def clean_df() -> pd.DataFrame:
    """A short clean telemetry DataFrame for testing."""
    return generate_telemetry(rate_hz=10, seed=42, duration_per_leg_s=10.0, loiter_s=2.0)


# ---------------------------------------------------------------------------
# Normal-data tests
# ---------------------------------------------------------------------------


class TestNormalTelemetry:
    """Tests for the synthetic telemetry generator."""

    def test_label_all_zero(self, clean_df: pd.DataFrame) -> None:
        """All rows of normal telemetry must have label=0."""
        assert (clean_df["label"] == 0).all()

    def test_schema_columns(self, clean_df: pd.DataFrame) -> None:
        """Normal telemetry contains all required columns."""
        required = {
            "timestamp", "lat", "lon", "alt", "satellites_visible", "hdop",
            "fix_type", "vx", "vy", "vz", "groundspeed", "roll", "pitch",
            "yaw", "battery_voltage", "battery_current", "msg_rate",
            "heartbeat_interval", "rssi", "seq", "label",
        }
        assert required.issubset(set(clean_df.columns))

    def test_deterministic(self) -> None:
        """Same seed → identical output."""
        a = generate_telemetry(rate_hz=10, seed=99, duration_per_leg_s=5.0, loiter_s=1.0)
        b = generate_telemetry(rate_hz=10, seed=99, duration_per_leg_s=5.0, loiter_s=1.0)
        pd.testing.assert_frame_equal(a, b)

    def test_different_seeds_differ(self) -> None:
        """Different seeds → different output."""
        a = generate_telemetry(rate_hz=10, seed=1, duration_per_leg_s=5.0, loiter_s=1.0)
        b = generate_telemetry(rate_hz=10, seed=2, duration_per_leg_s=5.0, loiter_s=1.0)
        assert not a.equals(b)

    def test_battery_monotonic_drain(self, clean_df: pd.DataFrame) -> None:
        """Battery voltage should trend downward overall."""
        v = clean_df["battery_voltage"].values
        # Allow tiny local fluctuation, but start > end
        assert v[0] > v[-1], "Battery should drain over the flight"

    def test_seq_monotonic(self, clean_df: pd.DataFrame) -> None:
        """Sequence numbers must be strictly increasing in normal data."""
        assert (clean_df["seq"].diff().dropna() > 0).all()


# ---------------------------------------------------------------------------
# GPS Spoofing
# ---------------------------------------------------------------------------


class TestGPSSpoofing:
    """Tests for the GPS spoofing injector."""

    def test_lat_lon_changed(self, clean_df: pd.DataFrame) -> None:
        """Spoofed rows must have different lat/lon from original."""
        spoofed = inject_gps_spoofing(
            clean_df, start_frac=0.3, end_frac=0.5, spoof_rate="fast", seed=42,
        )
        n = len(clean_df)
        i_start, i_end = int(n * 0.3), int(n * 0.5)
        # At least 90 % of rows in the window should differ
        lat_diff = (spoofed["lat"].iloc[i_start:i_end] != clean_df["lat"].iloc[i_start:i_end])
        assert lat_diff.mean() > 0.9

    def test_labels_aligned(self, clean_df: pd.DataFrame) -> None:
        """Labels == 1 only inside the attack window, 0 outside."""
        spoofed = inject_gps_spoofing(
            clean_df, start_frac=0.3, end_frac=0.5, seed=42,
        )
        n = len(spoofed)
        i_start, i_end = int(n * 0.3), int(n * 0.5)
        assert (spoofed["label"].iloc[i_start:i_end] == 1).all()
        assert (spoofed["label"].iloc[:i_start] == 0).all()
        assert (spoofed["label"].iloc[i_end:] == 0).all()

    def test_slow_vs_fast(self, clean_df: pd.DataFrame) -> None:
        """Slow drift should start smaller than fast drift."""
        slow = inject_gps_spoofing(
            clean_df, start_frac=0.3, end_frac=0.6, spoof_rate="slow", seed=42,
        )
        fast = inject_gps_spoofing(
            clean_df, start_frac=0.3, end_frac=0.6, spoof_rate="fast", seed=42,
        )
        n = len(clean_df)
        # Compare offset at 10 % into the attack window
        check_idx = int(n * 0.3) + int(n * 0.03)
        slow_offset = abs(slow["lat"].iloc[check_idx] - clean_df["lat"].iloc[check_idx])
        fast_offset = abs(fast["lat"].iloc[check_idx] - clean_df["lat"].iloc[check_idx])
        assert slow_offset < fast_offset, "Slow drift should be smaller early on"

    def test_pure_no_side_effects(self, clean_df: pd.DataFrame) -> None:
        """Injector must not mutate the input DataFrame."""
        original = clean_df.copy()
        inject_gps_spoofing(clean_df, start_frac=0.2, end_frac=0.4, seed=42)
        pd.testing.assert_frame_equal(clean_df, original)


# ---------------------------------------------------------------------------
# Packet Flooding
# ---------------------------------------------------------------------------


class TestPacketFlood:
    """Tests for the packet-injection / flooding injector."""

    def test_msg_rate_increased(self, clean_df: pd.DataFrame) -> None:
        """msg_rate in the attack window should be significantly higher."""
        flooded = inject_packet_flood(
            clean_df, start_frac=0.4, end_frac=0.6, rate_multiplier=5.0, seed=42,
        )
        n = len(clean_df)
        i_start, i_end = int(n * 0.4), int(n * 0.6)
        mean_normal = clean_df["msg_rate"].mean()
        mean_attack = flooded["msg_rate"].iloc[i_start:i_end].mean()
        assert mean_attack > mean_normal * 3, "Flooded msg_rate should be much higher"

    def test_seq_duplicates(self, clean_df: pd.DataFrame) -> None:
        """Sequence numbers in the attack window should have duplicates."""
        flooded = inject_packet_flood(
            clean_df, start_frac=0.4, end_frac=0.6, duplicate_seq=True, seed=42,
        )
        n = len(flooded)
        i_start, i_end = int(n * 0.4), int(n * 0.6)
        seq_window = flooded["seq"].iloc[i_start:i_end]
        # At least some duplicates
        assert seq_window.duplicated().any(), "Expected duplicate seq numbers"

    def test_labels_aligned(self, clean_df: pd.DataFrame) -> None:
        """Labels == 1 only inside the attack window."""
        flooded = inject_packet_flood(
            clean_df, start_frac=0.4, end_frac=0.6, seed=42,
        )
        n = len(flooded)
        i_start, i_end = int(n * 0.4), int(n * 0.6)
        assert (flooded["label"].iloc[i_start:i_end] == 1).all()
        assert (flooded["label"].iloc[:i_start] == 0).all()
        assert (flooded["label"].iloc[i_end:] == 0).all()

    def test_heartbeat_irregular(self, clean_df: pd.DataFrame) -> None:
        """Heartbeat interval should have higher variance during attack."""
        flooded = inject_packet_flood(
            clean_df, start_frac=0.4, end_frac=0.6, seed=42,
        )
        n = len(flooded)
        i_start, i_end = int(n * 0.4), int(n * 0.6)
        var_normal = clean_df["heartbeat_interval"].var()
        var_attack = flooded["heartbeat_interval"].iloc[i_start:i_end].var()
        assert var_attack > var_normal * 5, "Heartbeat should be irregular during flood"


# ---------------------------------------------------------------------------
# Replay Attack
# ---------------------------------------------------------------------------


class TestReplay:
    """Tests for the replay injector."""

    def test_position_frozen(self, clean_df: pd.DataFrame) -> None:
        """Position should be near-frozen (very low variance) during replay."""
        replayed = inject_replay(
            clean_df, start_frac=0.5, end_frac=0.7, replay_buffer_s=2.0, seed=42,
        )
        n = len(replayed)
        i_start, i_end = int(n * 0.5), int(n * 0.7)
        lat_var = replayed["lat"].iloc[i_start:i_end].var()
        # Normal lat variance should be much higher
        lat_var_normal = clean_df["lat"].var()
        assert lat_var < lat_var_normal, "Replayed lat should have lower variance (frozen)"

    def test_timestamp_frozen(self, clean_df: pd.DataFrame) -> None:
        """Timestamps in the replay window should be frozen (all equal)."""
        replayed = inject_replay(
            clean_df, start_frac=0.5, end_frac=0.7, seed=42,
        )
        n = len(replayed)
        i_start, i_end = int(n * 0.5), int(n * 0.7)
        ts = replayed["timestamp"].iloc[i_start:i_end]
        assert ts.nunique() == 1, "Timestamps should be frozen during replay"

    def test_labels_aligned(self, clean_df: pd.DataFrame) -> None:
        """Labels == 1 only inside the attack window."""
        replayed = inject_replay(
            clean_df, start_frac=0.5, end_frac=0.7, seed=42,
        )
        n = len(replayed)
        i_start, i_end = int(n * 0.5), int(n * 0.7)
        assert (replayed["label"].iloc[i_start:i_end] == 1).all()
        assert (replayed["label"].iloc[:i_start] == 0).all()
        assert (replayed["label"].iloc[i_end:] == 0).all()


# ---------------------------------------------------------------------------
# Composite injection
# ---------------------------------------------------------------------------


class TestCompositeInjection:
    """Tests for inject_all_attacks."""

    def test_has_attacks(self, clean_df: pd.DataFrame) -> None:
        """Composite injection should produce some attack-labelled rows."""
        attacked = inject_all_attacks(clean_df, seed=42)
        assert (attacked["label"] == 1).any()

    def test_has_normal(self, clean_df: pd.DataFrame) -> None:
        """Composite injection should preserve some normal rows."""
        attacked = inject_all_attacks(clean_df, seed=42)
        assert (attacked["label"] == 0).any()

    def test_deterministic(self, clean_df: pd.DataFrame) -> None:
        """Same seed → identical composite output."""
        a = inject_all_attacks(clean_df, seed=42)
        b = inject_all_attacks(clean_df, seed=42)
        pd.testing.assert_frame_equal(a, b)

    def test_row_count_preserved(self, clean_df: pd.DataFrame) -> None:
        """Attack injection must not add or remove rows."""
        attacked = inject_all_attacks(clean_df, seed=42)
        assert len(attacked) == len(clean_df)

    def test_non_overlapping_windows(self, clean_df: pd.DataFrame) -> None:
        """Attack windows (10-25%, 40-55%, 70-85%) should not overlap."""
        attacked = inject_all_attacks(clean_df, seed=42)
        n = len(attacked)
        # Rows between attacks should be label=0
        gap1 = attacked["label"].iloc[int(n * 0.25):int(n * 0.40)]
        gap2 = attacked["label"].iloc[int(n * 0.55):int(n * 0.70)]
        assert (gap1 == 0).all(), "Gap between GPS spoof and flood should be normal"
        assert (gap2 == 0).all(), "Gap between flood and replay should be normal"
