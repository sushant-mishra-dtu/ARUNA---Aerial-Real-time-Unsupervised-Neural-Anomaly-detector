"""Train the LSTM autoencoder on normal telemetry only.

Pipeline: load normal CSVs → derived features → windows → fit scaler on
train → train autoencoder → pick the detection threshold from held-out
normal reconstruction errors → save all artifacts.

No attack data and no labels are ever seen during training — that is the
whole point: the detector flags *anything* it has never seen.

Run: ``python -m aegis_uav.train``
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from loguru import logger
from torch import nn
from torch.utils.data import DataLoader

from aegis_uav.data.dataset import TelemetryWindows
from aegis_uav.data.features import REPO_ROOT, load_config, prepare_windows
from aegis_uav.data.scaler import fit_scaler, save_scaler, transform_windows
from aegis_uav.models.lstm_ae import LSTMAutoencoder, save_model


def train_autoencoder(
    model: LSTMAutoencoder,
    train_windows: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    learning_rate: float,
) -> list[float]:
    """Train *model* in place; returns per-epoch mean losses."""
    loader = DataLoader(
        TelemetryWindows(train_windows), batch_size=batch_size, shuffle=True
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()

    model.train()
    losses: list[float] = []
    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        for batch in loader:
            optimizer.zero_grad()
            recon = model(batch)
            loss = criterion(recon, batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(batch)
        epoch_loss /= len(loader.dataset)
        losses.append(epoch_loss)
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            logger.info(f"epoch {epoch:3d}/{epochs}  train MSE {epoch_loss:.6f}")
    model.eval()
    return losses


def main() -> None:
    cfg = load_config()
    seed = cfg["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)

    # --- Data ----------------------------------------------------------------
    t0 = time.perf_counter()
    train_w, train_labels, _, feature_cols = prepare_windows(
        REPO_ROOT / cfg["paths"]["normal_train"], cfg
    )
    val_w, val_labels, _, _ = prepare_windows(REPO_ROOT / cfg["paths"]["normal_val"], cfg)
    assert (train_labels == 0).all() and (val_labels == 0).all(), (
        "Training/validation data must be normal-only (label 0)"
    )
    logger.info(
        f"windows: train {train_w.shape}, val {val_w.shape} "
        f"({len(feature_cols)} features) in {time.perf_counter() - t0:.1f}s"
    )

    scaler = fit_scaler(train_w)
    train_s = transform_windows(scaler, train_w)
    val_s = transform_windows(scaler, val_w)

    # --- Model -----------------------------------------------------------------
    model = LSTMAutoencoder(
        n_features=len(feature_cols),
        hidden_dim=cfg["model"]["hidden_dim"],
        latent_dim=cfg["model"]["latent_dim"],
    )
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"LSTM-AE: {n_params:,} parameters")

    t0 = time.perf_counter()
    losses = train_autoencoder(
        model,
        train_s,
        epochs=cfg["model"]["epochs"],
        batch_size=cfg["model"]["batch_size"],
        learning_rate=cfg["model"]["learning_rate"],
    )
    logger.info(f"training done in {time.perf_counter() - t0:.1f}s")

    # --- Threshold from held-out NORMAL data only ------------------------------
    val_scores, val_per_feature = model.reconstruction_errors(torch.from_numpy(val_s))
    val_scores = val_scores.numpy()
    val_per_feature = val_per_feature.numpy()

    pct = cfg["threshold"]["percentile"]
    threshold = float(np.percentile(val_scores, pct))
    confirm_threshold = threshold * cfg["threshold"]["confirm_ratio"]
    logger.info(
        f"threshold (p{pct} of val normal error) = {threshold:.6f}, "
        f"confirm = {confirm_threshold:.6f}"
    )

    # --- Save artifacts ---------------------------------------------------------
    model_path = REPO_ROOT / cfg["paths"]["model"]
    save_model(model, model_path)
    save_scaler(scaler, REPO_ROOT / cfg["paths"]["scaler"])

    threshold_path = REPO_ROOT / cfg["paths"]["threshold_file"]
    threshold_path.parent.mkdir(parents=True, exist_ok=True)
    threshold_info = {
        "threshold": threshold,
        "confirm_threshold": confirm_threshold,
        "confirm_consecutive": cfg["threshold"]["confirm_consecutive"],
        "percentile": pct,
        "window_size": cfg["features"]["window_size"],
        "rate_hz": cfg["telemetry"]["rate_hz"],
        "feature_cols": feature_cols,
        "channels": cfg["features"]["channels"],
        # Per-feature error stats on held-out normal data: used to normalize
        # per-feature errors for channel attribution.
        "val_per_feature_err_mean": val_per_feature.mean(axis=0).tolist(),
        "val_per_feature_err_std": np.maximum(val_per_feature.std(axis=0), 1e-12).tolist(),
        "final_train_mse": losses[-1],
    }
    with open(threshold_path, "w") as f:
        json.dump(threshold_info, f, indent=2)

    logger.info(
        f"artifacts saved: {model_path.name}, "
        f"{Path(cfg['paths']['scaler']).name}, {threshold_path.name}"
    )


if __name__ == "__main__":
    main()
