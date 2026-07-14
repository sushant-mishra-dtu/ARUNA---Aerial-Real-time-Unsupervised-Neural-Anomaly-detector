"""Severity tiers on top of the raw anomaly score.

A binary alarm is operationally crude.  Scores are bucketed into:

- ``NOMINAL``    — score at or below the detection threshold.
- ``SUSPICIOUS`` — score above threshold but not yet confirmed.
- ``CONFIRMED``  — score above ``confirm_threshold`` (a hard exceedance), OR
  above threshold for ``confirm_consecutive`` windows in a row (sustained).

Both rules come from the validation-set error distribution — no attack
labels are involved.
"""

from __future__ import annotations

import numpy as np

NOMINAL = "NOMINAL"
SUSPICIOUS = "SUSPICIOUS"
CONFIRMED = "CONFIRMED"


def classify_batch(
    scores: np.ndarray,
    *,
    threshold: float,
    confirm_threshold: float,
    confirm_consecutive: int = 10,
) -> list[str]:
    """Classify a chronological sequence of window scores into tiers."""
    tiers: list[str] = []
    streak = 0
    for s in scores:
        if s <= threshold:
            streak = 0
            tiers.append(NOMINAL)
        else:
            streak += 1
            if s > confirm_threshold or streak >= confirm_consecutive:
                tiers.append(CONFIRMED)
            else:
                tiers.append(SUSPICIOUS)
    return tiers


class SeverityTracker:
    """Stateful streaming variant of :func:`classify_batch` for live detection."""

    def __init__(
        self,
        *,
        threshold: float,
        confirm_threshold: float,
        confirm_consecutive: int = 10,
    ) -> None:
        self.threshold = threshold
        self.confirm_threshold = confirm_threshold
        self.confirm_consecutive = confirm_consecutive
        self._streak = 0

    def update(self, score: float) -> str:
        """Feed one score, get the current tier."""
        if score <= self.threshold:
            self._streak = 0
            return NOMINAL
        self._streak += 1
        if score > self.confirm_threshold or self._streak >= self.confirm_consecutive:
            return CONFIRMED
        return SUSPICIOUS
