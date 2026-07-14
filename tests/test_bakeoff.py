"""Tests for the naive rule-based envelope and the bake-off stat helper.

The load-bearing claim is that a per-feature envelope is structurally blind to a
cross-feature inconsistency — which is why a GPS walk-off (raw channels plausible,
only position-vs-velocity broken) needs the derived features + autoencoder.
"""

from __future__ import annotations

import numpy as np
import pytest

from aruna.bakeoff import _detection_stats
from aruna.models.rule_based import RuleBasedEnvelope


class TestRuleBasedEnvelope:
    def test_flags_single_feature_outlier(self) -> None:
        rng = np.random.default_rng(0)
        normal = rng.normal(0, 1, size=(300, 30, 3)).astype(np.float32)
        env = RuleBasedEnvelope().fit(normal)
        thr = float(np.percentile(env.scores(normal), 99))
        w = rng.normal(0, 1, size=(1, 30, 3)).astype(np.float32)
        w[0, 15, 0] = 12.0  # one channel blatantly out of range
        assert env.scores(w)[0] > thr

    def test_blind_to_cross_feature_inconsistency(self) -> None:
        """Normal has feature0 == feature1. A window that breaks that coupling
        (feature1 = -feature0) but keeps each channel in its normal range is NOT
        an outlier to the envelope — exactly the walk-off blind spot."""
        rng = np.random.default_rng(1)
        base = rng.normal(0, 1, size=(400, 30, 1))
        normal = np.concatenate([base, base], axis=2).astype(np.float32)  # coupled
        env = RuleBasedEnvelope().fit(normal)

        b = rng.normal(0, 1, size=(1, 30, 1))
        inconsistent = np.concatenate([b, -b], axis=2).astype(np.float32)  # coupling broken
        # Its per-feature deviations are ordinary — not flagged above the normal range.
        assert env.scores(inconsistent)[0] < env.scores(normal).max()

    def test_requires_fit(self) -> None:
        with pytest.raises(RuntimeError):
            RuleBasedEnvelope().scores(np.zeros((1, 30, 3), dtype=np.float32))


class TestDetectionStats:
    def test_rate_and_latency(self) -> None:
        scores = np.array([0.1, 0.1, 0.9, 0.9, 0.1])
        labels = np.array([0, 0, 1, 1, 0])
        ends = np.array([0, 1, 2, 3, 4])
        r = _detection_stats(scores, 0.5, labels, ends, rate_hz=10)
        assert r["detection_rate"] == 1.0
        assert r["latency_s"] == 0.0

    def test_missed_attack_has_no_latency(self) -> None:
        scores = np.array([0.1, 0.1, 0.1, 0.1])
        labels = np.array([0, 0, 1, 1])
        ends = np.array([0, 1, 2, 3])
        r = _detection_stats(scores, 0.5, labels, ends, rate_hz=10)
        assert r["detection_rate"] == 0.0
        assert r["latency_s"] is None
