"""Torch Dataset wrapping pre-scaled telemetry windows."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset


class TelemetryWindows(Dataset):
    """Windows of shape (N, W, F) as float32 tensors.

    The autoencoder's target is its own input, so ``__getitem__`` returns a
    single tensor per window.
    """

    def __init__(self, windows: np.ndarray) -> None:
        self.windows = torch.from_numpy(np.ascontiguousarray(windows, dtype=np.float32))

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.windows[idx]
