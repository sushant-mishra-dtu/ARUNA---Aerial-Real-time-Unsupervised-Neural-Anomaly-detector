"""Naive rule-based envelope detector — the baseline a skeptic proposes.

Learns a per-feature normal envelope (mean/std) and flags a window by its
*largest single-feature deviation*.  This is exactly the "just bounds-check the
GPS channels" approach: it catches a blatant outlier (an hdop spike, a msg-rate
flood) but is structurally blind to a **cross-feature inconsistency** — a GPS
walk-off where every individual channel stays inside its normal range while the
reported position drifts away from the reported velocity.

Included so the bake-off can show, honestly, exactly what the obvious approach
misses and why the learned dynamics model is worth the added complexity.  By
default it scores only the *raw* channels (not our derived consistency
features) — that is what "naive" means here.
"""

from __future__ import annotations

import numpy as np


class RuleBasedEnvelope:
    """Per-feature normal-envelope outlier detector over windows."""

    def __init__(self) -> None:
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None

    def fit(self, windows: np.ndarray) -> RuleBasedEnvelope:
        """Learn per-feature mean/std from normal windows of shape (N, W, F)."""
        flat = windows.reshape(-1, windows.shape[-1])
        self.mean = flat.mean(axis=0)
        self.std = np.maximum(flat.std(axis=0), 1e-9)
        return self

    def scores(self, windows: np.ndarray) -> np.ndarray:
        """Anomaly score per window = largest per-feature deviation (max |z|).

        Shape (N, W, F) -> (N,).  Higher = more anomalous.
        """
        if self.mean is None or self.std is None:
            raise RuntimeError("RuleBasedEnvelope must be fit before scoring")
        z = np.abs((windows - self.mean) / self.std)
        return z.max(axis=(1, 2))
