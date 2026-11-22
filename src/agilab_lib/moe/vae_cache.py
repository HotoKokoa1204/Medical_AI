"""Module: vae_cache
Stage: Library
Author: KafuuChino
Date: 2026-11-22
Description: Dynamic on-demand VAE latent cache and multi-scale feature store
for Mixture-of-Experts architecture search according to ADR-0005.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from agilab_lib.moe.vae import (
    TabularVAE,
    compute_vae_loss,
    identify_feature_types,
)

logger = logging.getLogger(__name__)

# Quarantined clinical metadata and target columns excluded from VAE encoding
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
        ckpt_path = self.checkpoint_dir / f"tabular_vae_{latent_dim}d.pt"
        return ckpt_path.exists()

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

        model = TabularVAE(
            input_dim=self.input_dim,
            latent_dim=latent_dim,
            hidden_dim=self.hidden_dim,
            dropout_rate=self.dropout_rate,
        ).to(self.device)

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
        ckpt_path = self.checkpoint_dir / f"tabular_vae_{latent_dim}d.pt"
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
        ckpt_path = self.checkpoint_dir / f"tabular_vae_{latent_dim}d.pt"
        model = TabularVAE(
            input_dim=self.input_dim,
            latent_dim=latent_dim,
            hidden_dim=self.hidden_dim,
            dropout_rate=self.dropout_rate,
        )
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
            Detached latent representation tensor of shape (N, latent_dim).
        """
        was_training = model.training
        model.eval()
        latent_batches: list[torch.Tensor] = []
        num_samples = len(x)

        with torch.no_grad():
            for start_idx in range(0, num_samples, self.batch_size):
                batch = x[start_idx : start_idx + self.batch_size].to(self.device)
                z_batch = model.encode(batch)
                latent_batches.append(z_batch.detach().cpu())

        if was_training:
            model.train()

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

        ckpt_path = self.checkpoint_dir / f"tabular_vae_{latent_dim}d.pt"
        if ckpt_path.exists():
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
