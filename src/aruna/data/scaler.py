"""StandardScaler fit/save/load helpers.

The scaler is fit on **normal training data only** and reused everywhere else
(validation, evaluation, live detection) so the model always sees inputs in
the same normalized space.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler


def fit_scaler(windows: np.ndarray) -> StandardScaler:
    """Fit a StandardScaler on windowed data of shape (N, W, F).

    The scaler is fit per-feature over all timesteps of all windows.
    Zero-variance features (e.g. constant deltas in clean data) are handled
    by sklearn, which leaves their scale at 1.
    """
    n, w, f = windows.shape
    scaler = StandardScaler()
    scaler.fit(windows.reshape(n * w, f))
    return scaler


def transform_windows(scaler: StandardScaler, windows: np.ndarray) -> np.ndarray:
    """Apply *scaler* to (N, W, F) windows, preserving shape."""
    n, w, f = windows.shape
    return scaler.transform(windows.reshape(n * w, f)).reshape(n, w, f).astype(np.float32)


def save_scaler(scaler: StandardScaler, path: Path) -> None:
    """Pickle *scaler* to *path*, creating parent dirs as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(scaler, fh)


def load_scaler(path: Path) -> StandardScaler:
    """Load a pickled StandardScaler from *path*."""
    with open(path, "rb") as fh:
        return pickle.load(fh)
