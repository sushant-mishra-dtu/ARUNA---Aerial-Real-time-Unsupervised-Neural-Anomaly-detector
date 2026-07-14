"""IsolationForest baseline on flattened windows.

A deliberately simple benchmark: if the LSTM autoencoder can't beat this,
the added complexity isn't earning its keep.  Fit on normal data only,
like the autoencoder — the comparison is apples-to-apples unsupervised.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest


class IsolationForestBaseline:
    """Wraps IsolationForest with the same (N, W, F) window interface."""

    def __init__(self, *, seed: int = 42, n_estimators: int = 100) -> None:
        self.forest = IsolationForest(
            n_estimators=n_estimators, random_state=seed, contamination="auto"
        )

    @staticmethod
    def _flatten(windows: np.ndarray) -> np.ndarray:
        n = windows.shape[0]
        return windows.reshape(n, -1)

    def fit(self, windows: np.ndarray) -> IsolationForestBaseline:
        """Fit on normal windows of shape (N, W, F)."""
        self.forest.fit(self._flatten(windows))
        return self

    def scores(self, windows: np.ndarray) -> np.ndarray:
        """Anomaly scores (higher = more anomalous), shape (N,)."""
        return -self.forest.decision_function(self._flatten(windows))
