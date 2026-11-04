"""Module: vae
Stage: Library
Author: KafuuChino
Date: 2026-11-04
Description: Tabular Variational Autoencoder (VAE) representation learning
architecture, ELBO loss computation, feature type partitioning, and checkpointing
for hemodialysis clinical feature compression according to ADR-0003.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812
from torch.utils.data import DataLoader, TensorDataset

logger = logging.getLogger(__name__)

# Quarantined metadata and target columns excluded from tabular VAE encoding
EXCLUDED_COLUMNS: tuple[str, ...] = (
    "is_death_3yr",
    "is_death",
    "PatientID",
    "fold",
    "year",
    "record_id",
    "index_date",
    "報告年度",
    "首次出現年度",
    "醫療狀態",
)


class TabularVAE(nn.Module):
    """Variational Autoencoder for mixed continuous and binary tabular data.

    Compresses high-dimensional patient tabular features into a regularized,
    continuous latent space for downstream gating and representation learning.
    Architectural layers follow ADR-0003: Linear, LayerNorm, LeakyReLU(0.2),
    Dropout, and Linear projections for both encoder and decoder.

    Attributes:
        input_dim: Number of input features (default 143).
        latent_dim: Dimensionality of latent Gaussian representation (default 32).
        hidden_dim: Dimensionality of intermediate hidden representations (default 64).
        dropout_rate: Dropout probability in encoder and decoder (default 0.1).
        encoder: Encoder neural network mapping input to latent parameters.
        decoder: Decoder neural network reconstructing inputs from latent samples.
    """

    def __init__(
        self,
        input_dim: int = 143,
        latent_dim: int = 32,
        hidden_dim: int = 64,
        dropout_rate: float = 0.1,
    ) -> None:
        """Initialize TabularVAE modules.

        Args:
            input_dim: Number of input tabular feature dimensions.
            latent_dim: Dimensionality of compressed latent representation.
            hidden_dim: Hidden layer dimension for encoder and decoder.
            dropout_rate: Dropout regularization probability.
        """
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.dropout_rate = dropout_rate

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, latent_dim * 2),
        )

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, input_dim),
        )

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Apply the reparameterization trick to sample from latent Gaussian.

        Args:
            mu: Mean tensor of the latent distribution.
            logvar: Log-variance tensor of the latent distribution.

        Returns:
            Sampled latent vector z = mu + eps * exp(0.5 * logvar).
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Perform forward pass through encoder, reparameterization, and decoder.

        Args:
            x: Input feature tensor of shape (batch_size, input_dim).

        Returns:
            Tuple of (x_recon, mu, logvar) containing the reconstructed features,
            the latent distribution mean, and the latent log-variance.
        """
        orig_device = x.device
        param_device = next(self.parameters()).device
        if x.device != param_device:
            x = x.to(param_device)

        h = self.encoder(x)
        mu = h[:, : self.latent_dim]
        logvar = h[:, self.latent_dim :]
        z = self.reparameterize(mu, logvar)
        x_recon = self.decoder(z)

        if orig_device != param_device:
            return x_recon.to(orig_device), mu.to(orig_device), logvar.to(orig_device)
        return x_recon, mu, logvar

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Extract deterministic latent mean representation without gradients.

        Serves as a fixed clinical phenotype feature extractor (ADR-0003),
        disabling dropout and gradient computation to eliminate gradient interference.
        The returned tensor is automatically placed on the same device as the input.

        Args:
            x: Input feature tensor of shape (batch_size, input_dim).

        Returns:
            Detached latent mean tensor of shape (batch_size, latent_dim).
        """
        orig_device = x.device
        param_device = next(self.parameters()).device
        if x.device != param_device:
            x = x.to(param_device)

        was_training = self.training
        self.eval()
        try:
            with torch.no_grad():
                h = self.encoder(x)
                mu = h[:, : self.latent_dim]
                detached_mu = mu.detach()
                if orig_device != param_device:
                    return detached_mu.to(orig_device)
                return detached_mu
        finally:
            if was_training:
                self.train()


def compute_vae_loss(
    x: torch.Tensor,
    x_recon: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    continuous_indices: list[int],
    binary_indices: list[int],
    beta: float = 0.01,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute Evidence Lower Bound (ELBO) loss for mixed tabular data.

    Evaluates Mean Squared Error (MSE) on continuous features, Binary Cross-Entropy
    with logits on binary comorbidity flags, and analytical KL divergence against
    a standard Gaussian prior N(0, I) weighted by beta.

    Args:
        x: Ground truth input feature tensor of shape (batch_size, input_dim).
        x_recon: Reconstructed feature tensor of shape (batch_size, input_dim).
        mu: Latent distribution mean tensor of shape (batch_size, latent_dim).
        logvar: Latent distribution log-variance of shape (batch_size, latent_dim).
        continuous_indices: List of column indices corresponding to continuous features.
        binary_indices: List of column indices corresponding to binary features.
        beta: Weighting hyperparameter on the KL divergence term (default 0.01).

    Returns:
        Tuple of (total_loss, metrics_dict) where total_loss is a scalar Tensor
        suitable for backward(), and metrics_dict contains float metrics.
    """
    batch_size = x.size(0)

    # 1. Continuous reconstruction loss (MSE)
    if len(continuous_indices) > 0:
        mse_loss = F.mse_loss(
            x_recon[:, continuous_indices],
            x[:, continuous_indices],
            reduction="mean",
        )
    else:
        mse_loss = torch.tensor(0.0, device=x.device, dtype=x.dtype)

    # 2. Binary reconstruction loss (BCE with logits)
    if len(binary_indices) > 0:
        target_bin = torch.clamp(x[:, binary_indices], 0.0, 1.0)
        bce_loss = F.binary_cross_entropy_with_logits(
            x_recon[:, binary_indices],
            target_bin,
            reduction="mean",
        )
    else:
        bce_loss = torch.tensor(0.0, device=x.device, dtype=x.dtype)

    recon_loss = mse_loss + bce_loss

    # 3. KL Divergence with numerical clamping:
    # -0.5 * sum(1 + logvar - mu^2 - exp(logvar)) / batch_size
    logvar_clamped = torch.clamp(logvar, min=-20.0, max=20.0)
    kl_loss = (
        -0.5
        * torch.sum(1.0 + logvar_clamped - mu.pow(2) - logvar_clamped.exp())
        / max(batch_size, 1)
    )

    total_loss = recon_loss + beta * kl_loss

    metrics = {
        "loss": float(total_loss.item()),
        "recon_loss": float(recon_loss.item()),
        "mse_loss": float(mse_loss.item()),
        "bce_loss": float(bce_loss.item()),
        "kl_loss": float(kl_loss.item()),
    }
    return total_loss, metrics


def identify_feature_types(
    df: pd.DataFrame, feature_cols: list[str]
) -> tuple[list[int], list[int]]:
    """Identify column indices of continuous and binary features.

    Examines unique values and data types to partition feature columns into
    continuous and binary subsets. Columns whose non-null values are a subset
    of {0, 1} or have boolean dtypes are classified as binary.

    Args:
        df: Input DataFrame containing the feature columns.
        feature_cols: Ordered list of feature column names.

    Returns:
        Tuple of (continuous_indices, binary_indices) where elements are 0-based
        integer indices relative to feature_cols.
    """
    continuous_indices: list[int] = []
    binary_indices: list[int] = []

    for idx, col in enumerate(feature_cols):
        series = df[col].dropna()
        is_bool = pd.api.types.is_bool_dtype(series.dtype)
        unique_vals = set(series.unique())
        is_bin = is_bool or unique_vals.issubset({0, 1, 0.0, 1.0})

        if is_bin:
            binary_indices.append(idx)
        else:
            continuous_indices.append(idx)

    return continuous_indices, binary_indices


def train_tabular_vae(
    data_path: str = "data/processed/train_cleaned_rolling_3yr.parquet",
    checkpoint_path: str = "models/checkpoints/tabular_vae.pt",
    epochs: int = 40,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = 42,
    excluded_columns: Sequence[str] | set[str] | None = None,
) -> tuple[TabularVAE, dict[str, list[float]]]:
    """Train Tabular VAE representation network and persist checkpoint.

    Loads the processed cohort data, partitions continuous vs binary features,
    optimizes the VAE over specified epochs using Adam, and saves the final
    model checkpoint for downstream MoE gating.

    Args:
        data_path: Path to cleaned training parquet or DataFrame.
        checkpoint_path: Path where the trained PyTorch checkpoint will be stored.
        epochs: Number of training epochs (default 40).
        batch_size: Mini-batch size for training (default 64).
        lr: Learning rate for Adam optimizer (default 1e-3).
        seed: Random seed for reproducibility (default 42).
        excluded_columns: Optional sequence of metadata/target columns to quarantine
            from tabular VAE encoding (defaults to EXCLUDED_COLUMNS).

    Returns:
        Tuple of (model, history) where model is the trained TabularVAE and
        history maps metric names to their per-epoch average values.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Resolve data path against current directory or project root
    resolved_path = Path(data_path)
    if not resolved_path.is_absolute() and not resolved_path.exists():
        project_root = Path(__file__).resolve().parents[3]
        if (project_root / resolved_path).exists():
            resolved_path = project_root / resolved_path
        else:
            resolved_path = Path.cwd() / resolved_path

    df = pd.read_parquet(resolved_path)

    # Exclude metadata, target, and fold columns to extract raw tabular features
    quarantined = set(
        excluded_columns if excluded_columns is not None else EXCLUDED_COLUMNS
    )
    feature_cols = [c for c in df.columns if c not in quarantined]
    feature_df = df[feature_cols]

    continuous_indices, binary_indices = identify_feature_types(
        feature_df, feature_cols
    )
    input_dim = len(feature_cols)

    logger.info(
        "Training TabularVAE on %d samples with %d features (%d continuous, %d binary)",
        len(feature_df),
        input_dim,
        len(continuous_indices),
        len(binary_indices),
    )

    x_tensor = torch.tensor(feature_df.values.astype(np.float32), dtype=torch.float32)
    dataset = TensorDataset(x_tensor)
    dataloader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True, drop_last=False
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TabularVAE(
        input_dim=input_dim,
        latent_dim=32,
        hidden_dim=64,
        dropout_rate=0.1,
    )
    model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history: dict[str, list[float]] = {
        "loss": [],
        "recon_loss": [],
        "mse_loss": [],
        "bce_loss": [],
        "kl_loss": [],
    }

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_metrics: dict[str, float] = {k: 0.0 for k in history}
        batch_count = 0

        for (x_batch,) in dataloader:
            x_batch = x_batch.to(device)
            optimizer.zero_grad()

            x_recon, mu, logvar = model(x_batch)
            loss, loss_dict = compute_vae_loss(
                x=x_batch,
                x_recon=x_recon,
                mu=mu,
                logvar=logvar,
                continuous_indices=continuous_indices,
                binary_indices=binary_indices,
                beta=0.01,
            )

            loss.backward()
            optimizer.step()

            for k, v in loss_dict.items():
                epoch_metrics[k] += v
            batch_count += 1

        for k in history:
            history[k].append(epoch_metrics[k] / max(batch_count, 1))

        if epoch % 5 == 0 or epoch == epochs:
            logger.info(
                "Epoch %3d/%3d - Loss: %.4f (Recon: %.4f [MSE: %.4f, BCE: %.4f], "
                "KL: %.4f)",
                epoch,
                epochs,
                history["loss"][-1],
                history["recon_loss"][-1],
                history["mse_loss"][-1],
                history["bce_loss"][-1],
                history["kl_loss"][-1],
            )

    model.eval()

    # Ensure checkpoint directory exists and persist model
    checkpoint_dir = os.path.dirname(os.path.abspath(checkpoint_path))
    if checkpoint_dir:
        os.makedirs(checkpoint_dir, exist_ok=True)

    # Save state_dict with CPU weights for portable loading
    torch.save(model.cpu().state_dict(), checkpoint_path)
    model.to(device)
    logger.info("Saved TabularVAE checkpoint to %s", checkpoint_path)

    return model, history


def load_tabular_vae(
    checkpoint_path: str = "models/checkpoints/tabular_vae.pt",
    input_dim: int = 143,
    latent_dim: int = 32,
    hidden_dim: int = 64,
    dropout_rate: float = 0.1,
    device: str | torch.device | None = None,
) -> TabularVAE:
    """Load a trained TabularVAE from a saved checkpoint file.

    Args:
        checkpoint_path: Path to saved PyTorch checkpoint.
        input_dim: Number of input features (default 143).
        latent_dim: Latent representation dimension (default 32).
        hidden_dim: Hidden layer dimension (default 64).
        dropout_rate: Dropout rate (default 0.1).
        device: Device to place loaded model on (default auto-detect).

    Returns:
        Instantiated and evaluated TabularVAE model with loaded weights.
    """
    target_device = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    model = TabularVAE(
        input_dim=input_dim,
        latent_dim=latent_dim,
        hidden_dim=hidden_dim,
        dropout_rate=dropout_rate,
    )

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        model.load_state_dict(checkpoint["state_dict"])
    elif isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.to(target_device)
    model.eval()
    return model
