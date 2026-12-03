"""Module: vae_cache
Stage: Library
Author: KafuuChino
Date: 2026-11-22
Description: Tabular Variational Autoencoder (VAE) representation learning and
dynamic on-demand latent cache for Mixture-of-Experts architecture search
according to ADR-0003 and ADR-0005.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812
from torch.utils.data import DataLoader, TensorDataset

logger = logging.getLogger(__name__)

# Canonical 11 quarantined clinical metadata and target columns excluded from VAE
EXCLUDED_TABULAR_COLUMNS: tuple[str, ...] = (
    "PatientID",
    "index_date",
    "First_HD_date",
    "year",
    "fold",
    "is_death_3yr",
    "is_death",
    "record_id",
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
    continuous_indices: Sequence[int],
    binary_indices: Sequence[int],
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
        continuous_indices: Column indices corresponding to continuous features.
        binary_indices: Column indices corresponding to binary features.
        beta: Weighting hyperparameter on the KL divergence term (default 0.01).

    Returns:
        Tuple of (total_loss, metrics_dict) where total_loss is a scalar Tensor
        suitable for backward(), and metrics_dict contains float metrics.
    """
    batch_size = x.size(0)
    cont_idx = list(continuous_indices)
    bin_idx = list(binary_indices)

    # 1. Continuous reconstruction loss (MSE)
    if len(cont_idx) > 0:
        mse_loss = F.mse_loss(
            x_recon[:, cont_idx],
            x[:, cont_idx],
            reduction="mean",
        )
    else:
        mse_loss = torch.tensor(0.0, device=x.device, dtype=x.dtype)

    # 2. Binary reconstruction loss (BCE with logits)
    if len(bin_idx) > 0:
        target_bin = torch.clamp(x[:, bin_idx], 0.0, 1.0)
        bce_loss = F.binary_cross_entropy_with_logits(
            x_recon[:, bin_idx],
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
    df: pd.DataFrame, feature_cols: Sequence[str]
) -> tuple[list[int], list[int]]:
    """Identify column indices of continuous and binary features.

    Examines unique values and data types to partition feature columns into
    continuous and binary subsets. Columns whose non-null values are a subset
    of {0, 1} or have boolean dtypes are classified as binary.

    Args:
        df: Input DataFrame containing the feature columns.
        feature_cols: Ordered sequence of feature column names.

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


class DynamicVAELatentCache:
    """Dynamic on-demand VAE latent cache and multi-scale feature store.

    Caches and provides compressed latent representations for arbitrary
    latent dimensions d_z in [2, 32]. If the representation for a given
    d_z is already in memory, it is returned in 0 ms. If an on-disk checkpoint
    exists under checkpoint_dir, it is loaded without retraining. Otherwise,
    a fast TabularVAE is trained on train_df, persisted to disk, and cached
    in memory.

    Zero patient leakage is strictly guaranteed: TabularVAE is trained solely
    on train_df (excluding target/metadata columns), and test_df is only
    passed through the trained encoder in eval mode.

    Attributes:
        checkpoint_dir: Directory path where VAE checkpoints are stored.
        device: PyTorch device utilized for VAE training and feature extraction.
        epochs: Number of training epochs for on-demand VAE training.
        batch_size: Mini-batch size for DataLoader passes.
        lr: Learning rate for Adam optimizer.
        hidden_dim: Intermediate hidden dimension for TabularVAE encoder/decoder.
        dropout_rate: Dropout regularization rate in TabularVAE.
        beta: Weighting hyperparameter on the ELBO KL divergence term.
        seed: Random seed for deterministic weight initialization.
        feature_cols: Filtered list of tabular feature column names.
        input_dim: Number of input tabular feature dimensions.
        continuous_indices: Feature indices identified as continuous variables.
        binary_indices: Feature indices identified as binary flags.
    """

    def __init__(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        checkpoint_dir: str | Path = "models/checkpoints/genetic_search",
        device: str | torch.device | None = None,
        epochs: int = 25,
        batch_size: int = 128,
        lr: float = 1e-3,
        hidden_dim: int = 64,
        dropout_rate: float = 0.1,
        beta: float = 0.01,
        seed: int = 42,
        excluded_columns: Sequence[str] | set[str] | None = None,
    ) -> None:
        """Initialize DynamicVAELatentCache and ingest cohort DataFrames.

        Args:
            train_df: Training cohort DataFrame (N=4,029 records).
            test_df: Independent test cohort DataFrame (N=1,112 records).
            checkpoint_dir: Directory where trained VAE weights are cached on disk.
            device: PyTorch device for training (defaults to CUDA if available).
            epochs: Number of training epochs for newly queried latent dimensions.
            batch_size: Mini-batch size for training and latent extraction.
            lr: Learning rate for Adam optimizer during VAE fitting.
            hidden_dim: Intermediate hidden representation dimension.
            dropout_rate: Dropout rate for encoder/decoder regularization.
            beta: Weight on KL divergence loss term.
            seed: Random seed for reproducibility.
            excluded_columns: Custom metadata/target columns to quarantine from VAE.
                Defaults to EXCLUDED_TABULAR_COLUMNS.

        Raises:
            ValueError: If no valid feature columns remain after exclusion, or if
                test_df is missing required feature columns present in train_df.
        """
        if device is not None:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.hidden_dim = hidden_dim
        self.dropout_rate = dropout_rate
        self.beta = beta
        self.seed = seed

        # Separate raw clinical features from quarantined metadata/targets
        quarantined = set(
            excluded_columns
            if excluded_columns is not None
            else EXCLUDED_TABULAR_COLUMNS
        )
        self.feature_cols: list[str] = [
            c for c in train_df.columns if c not in quarantined
        ]
        if not self.feature_cols:
            raise ValueError(
                "No feature columns identified after applying quarantined exclusions."
            )

        missing_in_test = [c for c in self.feature_cols if c not in test_df.columns]
        if missing_in_test:
            raise ValueError(
                f"test_df is missing {len(missing_in_test)} required feature columns: "
                f"{missing_in_test[:5]}"
            )

        self.input_dim: int = len(self.feature_cols)
        self.continuous_indices, self.binary_indices = identify_feature_types(
            train_df[self.feature_cols], self.feature_cols
        )

        # Pre-convert tabular data into float32 Tensors
        self._x_train: torch.Tensor = torch.tensor(
            train_df[self.feature_cols].to_numpy(dtype=np.float32),
            dtype=torch.float32,
        )
        self._x_test: torch.Tensor = torch.tensor(
            test_df[self.feature_cols].to_numpy(dtype=np.float32),
            dtype=torch.float32,
        )

        self._cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._models: dict[int, TabularVAE] = {}

    def _checkpoint_path(self, latent_dim: int) -> Path:
        """Build the on-disk checkpoint path for a given latent dimension."""
        return self.checkpoint_dir / f"tabular_vae_{latent_dim}d.pt"

    def _build_vae(self, latent_dim: int) -> TabularVAE:
        """Instantiate a TabularVAE configured with cache architecture settings."""
        return TabularVAE(
            input_dim=self.input_dim,
            latent_dim=latent_dim,
            hidden_dim=self.hidden_dim,
            dropout_rate=self.dropout_rate,
        )

    def is_cached_in_memory(self, latent_dim: int) -> bool:
        """Check if the given latent dimension is already cached in memory.

        Args:
            latent_dim: Latent representation dimensionality.

        Returns:
            True if latents are stored in memory cache, False otherwise.
        """
        return latent_dim in self._cache

    def is_cached_on_disk(self, latent_dim: int) -> bool:
        """Check if a serialized VAE checkpoint exists on disk.

        Args:
            latent_dim: Latent representation dimensionality.

        Returns:
            True if the checkpoint file exists, False otherwise.
        """
        return self._checkpoint_path(latent_dim).exists()

    def clear_memory_cache(self) -> None:
        """Clear in-memory latent and model caches without deleting disk checkpoints."""
        self._cache.clear()
        self._models.clear()

    def _train_vae(self, latent_dim: int) -> TabularVAE:
        """Train a new TabularVAE model for latent_dim and persist checkpoint to disk.

        Args:
            latent_dim: Latent representation dimension.

        Returns:
            Trained TabularVAE model in eval mode.
        """
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        if torch.cuda.is_available() and self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.seed)

        model = self._build_vae(latent_dim).to(self.device)

        dataset = TensorDataset(self._x_train)
        dataloader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            drop_last=False,
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)

        logger.info(
            "Training on-demand TabularVAE (latent_dim=%d) for %d epochs on %d samples",
            latent_dim,
            self.epochs,
            len(self._x_train),
        )

        for _ in range(1, self.epochs + 1):
            model.train()
            for (x_batch,) in dataloader:
                x_batch = x_batch.to(self.device)
                optimizer.zero_grad()

                x_recon, mu, logvar = model(x_batch)
                loss, _ = compute_vae_loss(
                    x=x_batch,
                    x_recon=x_recon,
                    mu=mu,
                    logvar=logvar,
                    continuous_indices=self.continuous_indices,
                    binary_indices=self.binary_indices,
                    beta=self.beta,
                )
                loss.backward()
                optimizer.step()

        model.eval()

        # Save state_dict with CPU weights for portable cross-device loading
        ckpt_path = self._checkpoint_path(latent_dim)
        torch.save(model.cpu().state_dict(), ckpt_path)
        model.to(self.device)
        logger.info("Persisted TabularVAE checkpoint to %s", ckpt_path)

        return model

    def _load_vae(self, latent_dim: int) -> TabularVAE:
        """Load a trained TabularVAE checkpoint from disk.

        Args:
            latent_dim: Latent representation dimension.

        Returns:
            Loaded TabularVAE model in eval mode.
        """
        ckpt_path = self._checkpoint_path(latent_dim)
        model = self._build_vae(latent_dim)
        state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if isinstance(state_dict, dict) and "state_dict" in state_dict:
            model.load_state_dict(state_dict["state_dict"])
        elif isinstance(state_dict, dict) and "model_state_dict" in state_dict:
            model.load_state_dict(state_dict["model_state_dict"])
        else:
            model.load_state_dict(state_dict)

        model.to(self.device)
        model.eval()
        logger.info("Loaded TabularVAE checkpoint from %s", ckpt_path)
        return model

    def _extract_latents(self, model: TabularVAE, x: torch.Tensor) -> torch.Tensor:
        """Extract deterministic latent representations in batches without gradients.

        Args:
            model: TabularVAE model in eval mode.
            x: Input tensor of shape (N, input_dim).

        Returns:
            Detached latent representation tensor of shape (N, latent_dim) on CPU.
        """
        latent_batches: list[torch.Tensor] = []
        num_samples = len(x)

        for start_idx in range(0, num_samples, self.batch_size):
            batch = x[start_idx : start_idx + self.batch_size].to(self.device)
            z_batch = model.encode(batch)
            latent_batches.append(z_batch.cpu())

        return torch.cat(latent_batches, dim=0)

    def get_model(self, latent_dim: int) -> TabularVAE:
        """Retrieve or train the TabularVAE model for the specified latent dimension.

        Args:
            latent_dim: Dimensionality of compressed latent representation.

        Returns:
            Trained TabularVAE model instance in eval mode.

        Raises:
            ValueError: If latent_dim is not a positive integer.
        """
        if latent_dim <= 0:
            raise ValueError(f"latent_dim must be a positive integer, got {latent_dim}")
        if latent_dim in self._models:
            return self._models[latent_dim]

        if self._checkpoint_path(latent_dim).exists():
            model = self._load_vae(latent_dim)
        else:
            model = self._train_vae(latent_dim)

        self._models[latent_dim] = model
        return model

    def get_latents(
        self,
        latent_dim: int,
        device: str | torch.device | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Retrieve compressed latent representations for train and test cohorts.

        Checks the in-memory cache first; on cache hit, returns the cached
        (z_train, z_test) tuple in 0 ms. If not cached in memory, checks if an
        on-disk checkpoint exists. If not on disk, trains a TabularVAE on raw features
        from train_df, persists the checkpoint, extracts latents, and caches them.

        Args:
            latent_dim: Latent representation dimensionality d_z in [2, 32].
            device: Optional target device for returned tensors. Defaults to None
                (returning the cached CPU tensors directly).

        Returns:
            Tuple of (z_train, z_test) representing the detached latent mean tensors.
            z_train has shape (len(train_df), latent_dim), and z_test has shape
            (len(test_df), latent_dim).

        Raises:
            ValueError: If latent_dim is not a positive integer.
        """
        if latent_dim <= 0:
            raise ValueError(f"latent_dim must be a positive integer, got {latent_dim}")

        if latent_dim not in self._cache:
            model = self.get_model(latent_dim)
            z_train = self._extract_latents(model, self._x_train)
            z_test = self._extract_latents(model, self._x_test)
            self._cache[latent_dim] = (z_train, z_test)

        z_train, z_test = self._cache[latent_dim]
        if device is not None:
            return z_train.to(device), z_test.to(device)
        return z_train, z_test


__all__ = [
    "EXCLUDED_TABULAR_COLUMNS",
    "DynamicVAELatentCache",
    "TabularVAE",
    "compute_vae_loss",
    "identify_feature_types",
]
