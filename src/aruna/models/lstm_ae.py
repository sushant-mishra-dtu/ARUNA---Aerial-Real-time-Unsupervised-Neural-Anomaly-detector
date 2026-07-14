"""LSTM autoencoder for unsupervised telemetry anomaly detection.

Trained on **normal flight only**.  Reconstruction error spikes on dynamics
the model has never seen, so unseen attacks are detected without a single
labelled attack example.  The per-feature reconstruction error additionally
attributes an alarm to the channel that was attacked.

Architecture (per BUILD_PLAN §3):
    Encoder: LSTM(F → hidden) → LSTM(hidden → latent)
    Decoder: LSTM(latent → hidden) → Linear(hidden → F) per timestep
    Loss:    MSE(reconstruction, input)
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn


class LSTMAutoencoder(nn.Module):
    """Sequence-to-sequence LSTM autoencoder over telemetry windows."""

    def __init__(
        self,
        n_features: int,
        *,
        hidden_dim: int = 64,
        latent_dim: int = 16,
    ) -> None:
        super().__init__()
        self.n_features = n_features
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim

        self.encoder_1 = nn.LSTM(n_features, hidden_dim, batch_first=True)
        self.encoder_2 = nn.LSTM(hidden_dim, latent_dim, batch_first=True)
        self.decoder_1 = nn.LSTM(latent_dim, hidden_dim, batch_first=True)
        self.output = nn.Linear(hidden_dim, n_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Reconstruct a batch of windows.  x: (B, W, F) → (B, W, F)."""
        window_size = x.shape[1]
        h, _ = self.encoder_1(x)
        _, (latent, _) = self.encoder_2(h)           # latent: (1, B, latent_dim)
        # Repeat the latent vector across the window and decode.
        z = latent.permute(1, 0, 2).repeat(1, window_size, 1)  # (B, W, latent_dim)
        d, _ = self.decoder_1(z)
        return self.output(d)

    @torch.no_grad()
    def reconstruction_errors(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-window anomaly scores and per-feature errors.

        Returns
        -------
        (scores, per_feature)
            ``scores``      — (B,) mean squared error over the window
            ``per_feature`` — (B, F) mean squared error per feature
        """
        recon = self.forward(x)
        sq_err = (recon - x) ** 2                    # (B, W, F)
        per_feature = sq_err.mean(dim=1)             # (B, F)
        scores = per_feature.mean(dim=1)             # (B,)
        return scores, per_feature


def save_model(model: LSTMAutoencoder, path: Path) -> None:
    """Save weights + hyperparameters so the model can be rebuilt blind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "hyper": {
                "n_features": model.n_features,
                "hidden_dim": model.hidden_dim,
                "latent_dim": model.latent_dim,
            },
        },
        path,
    )


def load_model(path: Path) -> LSTMAutoencoder:
    """Rebuild an LSTMAutoencoder from a checkpoint written by save_model."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = LSTMAutoencoder(
        ckpt["hyper"]["n_features"],
        hidden_dim=ckpt["hyper"]["hidden_dim"],
        latent_dim=ckpt["hyper"]["latent_dim"],
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model
