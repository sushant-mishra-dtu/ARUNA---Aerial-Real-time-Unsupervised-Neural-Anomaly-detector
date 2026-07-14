"""Tests for derived features, windowing, scaler, model round-trip, and severity."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from aegis_uav.data.features import add_derived_features, make_windows
from aegis_uav.data.scaler import fit_scaler, transform_windows
from aegis_uav.models.lstm_ae import LSTMAutoencoder, load_model, save_model
from aegis_uav.severity import CONFIRMED, NOMINAL, SUSPICIOUS, SeverityTracker, classify_batch
from aegis_uav.sim.attacks import inject_gps_spoofing, inject_packet_flood, inject_replay
from aegis_uav.sim.telemetry_generator import generate_telemetry

FEATURE_COLS = ["alt", "groundspeed", "gps_speed", "speed_mismatch", "ts_delta_ratio", "seq_delta"]


@pytest.fixture(scope="module")
def clean_df():
    return generate_telemetry(rate_hz=10, seed=7, duration_per_leg_s=10.0, loiter_s=2.0)


# ---------------------------------------------------------------------------
# Derived features
# ---------------------------------------------------------------------------


class TestDerivedFeatures:
    def test_columns_added(self, clean_df) -> None:
        out = add_derived_features(clean_df, rate_hz=10)
        for col in ("gps_speed", "speed_mismatch", "ts_delta_ratio", "seq_delta"):
            assert col in out.columns

    def test_clean_data_is_consistent(self, clean_df) -> None:
        """On normal flight, GPS-derived speed roughly matches reported speed
        and protocol deltas are nominal."""
        out = add_derived_features(clean_df, rate_hz=10)
        # Position noise makes gps_speed noisy, but the mismatch should be
        # bounded (a spoof walk-off pushes it far higher).
        assert out["speed_mismatch"].median() < 5.0
        assert np.allclose(out["ts_delta_ratio"], 1.0, atol=0.01)
        assert (out["seq_delta"] == 1).all()

    def test_replay_freezes_ts_delta(self, clean_df) -> None:
        replayed = inject_replay(clean_df, start_frac=0.5, end_frac=0.7, seed=7)
        out = add_derived_features(replayed, rate_hz=10)
        n = len(out)
        window = out["ts_delta_ratio"].iloc[int(n * 0.5) + 1 : int(n * 0.7)]
        assert (window == 0).all(), "Frozen timestamps should zero ts_delta_ratio"

    def test_flood_breaks_seq_delta(self, clean_df) -> None:
        flooded = inject_packet_flood(clean_df, start_frac=0.4, end_frac=0.6, seed=7)
        out = add_derived_features(flooded, rate_hz=10)
        n = len(out)
        window = out["seq_delta"].iloc[int(n * 0.4) + 1 : int(n * 0.6)]
        assert (window <= 0).any(), "Duplicated packets should produce non-positive seq deltas"

    def test_spoof_raises_speed_mismatch(self, clean_df) -> None:
        spoofed = inject_gps_spoofing(
            clean_df, start_frac=0.3, end_frac=0.6, spoof_rate="slow", seed=7
        )
        clean_out = add_derived_features(clean_df, rate_hz=10)
        spoof_out = add_derived_features(spoofed, rate_hz=10)
        n = len(clean_df)
        sl = slice(int(n * 0.35), int(n * 0.6))  # past the ramp start
        assert (
            spoof_out["speed_mismatch"].iloc[sl].mean()
            > clean_out["speed_mismatch"].iloc[sl].mean()
        ), "Walk-off should raise GPS/velocity inconsistency"

    def test_no_cross_flight_leakage(self, clean_df) -> None:
        """Derivatives restart at flight boundaries instead of spiking."""
        a = clean_df.copy()
        a["flight_id"] = 0
        b = clean_df.copy()
        b["flight_id"] = 1
        both = add_derived_features(pd.concat([a, b], ignore_index=True), rate_hz=10)
        first_of_second = both[both["flight_id"] == 1].iloc[0]
        assert first_of_second["ts_delta_ratio"] == 1.0
        assert first_of_second["seq_delta"] == 1.0


# ---------------------------------------------------------------------------
# Windowing
# ---------------------------------------------------------------------------


class TestWindowing:
    def test_shapes_and_labels(self, clean_df) -> None:
        out = add_derived_features(clean_df, rate_hz=10)
        w, labels, ends = make_windows(out, FEATURE_COLS, window_size=30, stride=1)
        assert w.shape[1:] == (30, len(FEATURE_COLS))
        assert len(w) == len(out) - 30 + 1
        assert len(labels) == len(w) == len(ends)
        assert (labels == 0).all()

    def test_windows_do_not_span_flights(self, clean_df) -> None:
        a = clean_df.copy()
        a["flight_id"] = 0
        b = clean_df.copy()
        b["flight_id"] = 1
        both = add_derived_features(pd.concat([a, b], ignore_index=True), rate_hz=10)
        w, _, _ = make_windows(both, FEATURE_COLS, window_size=30, stride=1)
        per_flight = len(clean_df) - 30 + 1
        assert len(w) == 2 * per_flight, "No window may cross the flight boundary"

    def test_too_short_raises(self, clean_df) -> None:
        out = add_derived_features(clean_df.iloc[:10], rate_hz=10)
        with pytest.raises(ValueError):
            make_windows(out, FEATURE_COLS, window_size=30)


# ---------------------------------------------------------------------------
# Scaler + model round-trip
# ---------------------------------------------------------------------------


class TestScalerAndModel:
    def test_scaler_roundtrip_shape(self, clean_df) -> None:
        out = add_derived_features(clean_df, rate_hz=10)
        w, _, _ = make_windows(out, FEATURE_COLS, window_size=30)
        scaler = fit_scaler(w)
        scaled = transform_windows(scaler, w)
        assert scaled.shape == w.shape
        assert scaled.dtype == np.float32
        # Standardized: near-zero mean per feature
        assert abs(scaled.reshape(-1, len(FEATURE_COLS)).mean(axis=0)).max() < 0.1

    def test_model_forward_and_scores(self) -> None:
        torch.manual_seed(0)
        model = LSTMAutoencoder(n_features=6, hidden_dim=16, latent_dim=4)
        x = torch.randn(8, 30, 6)
        recon = model(x)
        assert recon.shape == x.shape
        scores, per_feature = model.reconstruction_errors(x)
        assert scores.shape == (8,)
        assert per_feature.shape == (8, 6)

    def test_model_save_load_roundtrip(self, tmp_path) -> None:
        torch.manual_seed(0)
        model = LSTMAutoencoder(n_features=6, hidden_dim=16, latent_dim=4)
        p = tmp_path / "model.pt"
        save_model(model, p)
        loaded = load_model(p)
        x = torch.randn(4, 30, 6)
        with torch.no_grad():
            torch.testing.assert_close(model(x), loaded(x))


# ---------------------------------------------------------------------------
# Severity tiers
# ---------------------------------------------------------------------------


class TestSeverity:
    def test_batch_tiers(self) -> None:
        scores = np.array([0.5, 1.5, 3.5, 0.5])
        tiers = classify_batch(
            scores, threshold=1.0, confirm_threshold=3.0, confirm_consecutive=10
        )
        assert tiers == [NOMINAL, SUSPICIOUS, CONFIRMED, NOMINAL]

    def test_sustained_confirms(self) -> None:
        scores = np.full(5, 1.5)
        tiers = classify_batch(
            scores, threshold=1.0, confirm_threshold=99.0, confirm_consecutive=3
        )
        assert tiers == [SUSPICIOUS, SUSPICIOUS, CONFIRMED, CONFIRMED, CONFIRMED]

    def test_tracker_matches_batch(self) -> None:
        scores = np.array([0.5, 1.5, 1.5, 1.5, 5.0, 0.2])
        tracker = SeverityTracker(threshold=1.0, confirm_threshold=3.0, confirm_consecutive=3)
        streamed = [tracker.update(float(s)) for s in scores]
        batch = classify_batch(
            scores, threshold=1.0, confirm_threshold=3.0, confirm_consecutive=3
        )
        assert streamed == batch
