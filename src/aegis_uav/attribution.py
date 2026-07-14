"""Per-channel attribution from per-feature reconstruction error.

Each feature's *excess* error — how far its reconstruction error exceeds the
normal-flight baseline — is averaged within its channel group.  The channel
with the highest mean excess is the one the model thinks was attacked.

We use excess error (``err - normal_mean``, clamped at 0) rather than a z-score
(``(err - mean) / std``) deliberately: z-scoring divides by each feature's
normal error *std*, which explodes tight-variance channels (e.g. attitude,
battery) into huge scores on any global reconstruction wobble — even though the
attack never touched them.  Subtracting the baseline mean zeroes out normal
error (so NOMINAL reads ~0 across channels) without that amplification, and the
attacked channel's features genuinely carry the largest absolute error.

Shared by ``evaluate.py`` (batch) and ``detect.py`` (streaming) so both
produce identical attribution.
"""

from __future__ import annotations

import numpy as np


def attribute_channels(per_feature_err: np.ndarray, info: dict) -> dict[str, float]:
    """Aggregate per-feature excess error into channel scores.

    Parameters
    ----------
    per_feature_err : np.ndarray
        Shape (F,) mean squared error per feature for a single window.
    info : dict
        The saved ``threshold.json`` contents — needs ``feature_cols``,
        ``channels`` and ``val_per_feature_err_mean``.

    Returns
    -------
    dict[str, float]
        Channel name → mean excess error (higher = more anomalous; ~0 = normal).
    """
    mean = np.asarray(info["val_per_feature_err_mean"])
    excess = np.maximum(per_feature_err - mean, 0.0)
    feature_idx = {name: i for i, name in enumerate(info["feature_cols"])}
    return {
        channel: float(np.mean([excess[feature_idx[f]] for f in feats]))
        for channel, feats in info["channels"].items()
    }


def top_channel(attribution: dict[str, float]) -> str:
    """Return the channel with the highest attribution score."""
    return max(attribution, key=attribution.get)
