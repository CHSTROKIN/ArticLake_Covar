"""Trainer module with WandB integration for model training."""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Dict, Any, Optional
import logging
from pathlib import Path
from tqdm import tqdm
from datetime import datetime

from artic_lake.training.losses import OffDiagonalLoss

try:
    import wandb

    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

from artic_lake.models.base import EWMABaseline

logger = logging.getLogger(__name__)


def snapshot_weights(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Keep the selected epoch independent of later optimizer updates."""
    return {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}


def _warmup_numba(n_assets: int = 3):
    """JIT compile"""
    import numpy as np
    from artic_lake.data.processor import _compute_hy_matrix_numba
    logger.info("Warming up Numba JIT (one-time compilation)...")
    dummy_len = 10
    starts  = np.zeros((n_assets, dummy_len), dtype=np.int64)
    ends    = np.ones((n_assets, dummy_len),  dtype=np.int64)
    returns = np.random.randn(n_assets, dummy_len)
    lengths = np.full(n_assets, dummy_len,    dtype=np.int64)
    _compute_hy_matrix_numba(starts, ends, returns, lengths)
    logger.info("Numba JIT warmup complete.")

class Trainer:
    """Trainer class for correlation prediction models.

    Supports:
        - WandB integration for experiment tracking
        - Early stopping
        - Model checkpointing
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        n_assets: int,
        config: Optional[Dict[str, Any]] = None,
        model_params: Optional[Dict[str, Any]] = None,
        use_wandb: bool = True,
        wandb_project: str = "artic_lake",
        wandb_entity: Optional[str] = None,
        device: str = "cuda",
        checkpoint_dir: Optional[Path] = None,
        criterion: Optional[nn.Module] = None,
        model_regularizer: Optional[nn.Module] = None,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device

        self.config = config or {
            "epochs": 50,
            "batch_size": 32,
            "learning_rate": 1e-3,
            "weight_decay": 0.0,
            "patience": 10,
            "min_delta": 1e-4,
        }

        # model_params carries architecture + data params (model name, window_size,
        # stride, n_assets, etc.) that are separate from the training hyperparams.
        self.model_params = model_params or {}

        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.config.get("learning_rate", 1e-3),
            weight_decay=self.config.get("weight_decay", 0.0),
        )
        self.criterion = criterion if criterion is not None else OffDiagonalLoss()
        logger.info("Training criterion: %s", self.criterion)
        self.model_regularizer = model_regularizer
        if model_regularizer is not None:
            logger.info(f"Model regularizer: {model_regularizer}")


        self.use_wandb = use_wandb and WANDB_AVAILABLE
        if self.use_wandb:
            wandb.init(
                project=wandb_project,
                entity=wandb_entity,
                config={**self.config, **self.model_params},
            )
            logger.info(f"WandB initialized: {wandb_project}")

        self.checkpoint_dir = checkpoint_dir
        if checkpoint_dir:
            checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.epoch = 0
        self.best_loss = float("inf")
        self.patience_counter = 0
        self.loss_history = []

        self.n_assets = n_assets

        self.off_diag_mask = torch.tril(
            torch.ones(self.n_assets, self.n_assets, device=device), diagonal=-1
        ).bool()
        # Numba warmup can cause segfault on some HPC systems; make it optional
        try:
            logger.info("Warming up Numba JIT (optional)...")
            _warmup_numba(n_assets=self.n_assets)
            logger.info("Numba JIT warmup complete.")
        except Exception as e:
            logger.warning(f"Numba JIT warmup skipped (training will still work): {e}")

        self.run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    def _prepare_input(self, X: torch.Tensor) -> torch.Tensor:
        """Handle multi-feature input for different model architectures.

        If the input is 4D (batch, window, n_assets, n_features) and the model
        does NOT natively support multi-feature input (i.e. lacks `n_features`
        attribute — Transformer, SimpleNN), slice to use only feature 0
        (mid_price log returns).

        GraphTransformer has `n_features` and accepts 4D input directly.
        """
        if X.dim() == 4:
            if hasattr(self.model, 'n_features'):
                # GraphTransformer: pass 4D input directly
                return X
            else:
                # Transformer / SimpleNN: use only price returns (feature 0)
                return X[..., 0]
        return X

    def _checkpoint_filename(self, suffix: str) -> str:
        model_name  = self.model_params.get("model", self.model.__class__.__name__)
        window_size = self.model_params.get("window_size", "?")
        target_size = self.model_params.get("target_size", "?")
        stride      = self.model_params.get("stride", "?")
        bar_size    = self.model_params.get("bar_size", "?")
        n_metals    = self.model_params.get("n_metals", "?")
        n_tenors    = self.model_params.get("n_tenors", "?")
        loss        = self.model_params.get("loss", "?")
        return (
            f"{model_name}_w{window_size}_t{target_size}_s{stride}"
            f"_bar{bar_size}_m{n_metals}t{n_tenors}_{loss}"
            f"_{self.run_timestamp}_{suffix}.pt"
        )

    def train_epoch(self) -> Dict[str, float]:
        return self._run_epoch(self.train_loader, "train")

    @torch.no_grad()
    def evaluate(self, loader: DataLoader, split: str) -> Dict[str, float]:
        return self._run_epoch(loader, split)

    def _run_epoch(self, loader: DataLoader, split: str) -> Dict[str, float]:
        training = split == "train"
        self.model.train(training)
        samples = 0
        loss_sum = full_sse = off_diag_sse = 0.0
        min_sum = max_sum = condition_sum = 0.0
        batches = tqdm(loader, desc="Training") if training else loader

        for x, y, vol, *_ in batches:
            x, y = x.to(self.device), y.to(self.device)
            if hasattr(self.criterion, "set_vol_target"):
                self.criterion.set_vol_target(vol.to(self.device))
            if training:
                self.optimizer.zero_grad()

            pred = self.model(self._prepare_input(x))
            if not torch.isfinite(pred).all() or not torch.isfinite(y).all():
                raise ValueError(f"Non-finite {split} prediction or target at sample {samples}")
            loss = self.criterion(pred, y)
            if self.model_regularizer is not None:
                loss = loss + self.model_regularizer(self.model)
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite {split} loss at sample {samples}")

            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()

            with torch.no_grad():
                samples += len(x)
                loss_sum += loss.item() * len(x)
                squared = (pred - y).square()
                full_sse += squared.sum().item()
                off_diag_sse += squared[:, self.off_diag_mask].sum().item()
                eigenvalues = torch.linalg.eigvalsh(pred)
                min_sum += eigenvalues[:, 0].sum().item()
                max_sum += eigenvalues[:, -1].sum().item()
                # Symmetric matrices have singular values equal to |eigenvalues|.
                values = eigenvalues.abs()
                smallest = values.amin(dim=1)
                condition = torch.where(smallest > 0, values.amax(dim=1) / smallest, torch.inf)
                condition_sum += condition.sum().item()

        if not samples:
            raise ValueError(f"No {split} samples. Check dates and window sizes.")
        metrics = {
            "loss": loss_sum / samples,
            "full_rmse": (full_sse / (samples * self.n_assets**2)) ** 0.5,
            "off_diag_rmse": (off_diag_sse / (samples * self.off_diag_mask.sum().item())) ** 0.5,
            "min_eigval": min_sum / samples,
            "max_eigval": max_sum / samples,
            "condition_number": condition_sum / samples,
        }
        if hasattr(self.criterion, "get_loss_components"):
            metrics.update(self.criterion.get_loss_components())
        return {f"{split}_{key}": value for key, value in metrics.items()}

    def train(
        self, epochs: Optional[int] = None, early_stopping: bool = False,
        test_loader: Optional[DataLoader] = None,
    ) -> Dict[str, Any]:
        if epochs is None:
            epochs = self.config.get("epochs", 50)
        if epochs < 1:
            raise ValueError("epochs must be positive")
        patience = self.config.get("patience", 1000)
        best_state = None

        logger.info(f"Starting training for {epochs} epochs...")

        try:
            for epoch in range(epochs):
                self.epoch = epoch + 1
                train_metrics = self.train_epoch()
                eval_metrics = self.evaluate(self.val_loader, "val")

                # Combine all metrics for logging
                all_metrics = {**train_metrics, **eval_metrics}
                train_loss = train_metrics["train_loss"]

                if self.use_wandb:
                    wandb.log({"epoch": self.epoch, **all_metrics})

                logger.info(
                    f"Epoch {self.epoch}/{epochs} - Train: {train_loss:.4f}, Validation: {eval_metrics['val_loss']:.4f}"
                )

                self.loss_history.append(
                    {"epoch": self.epoch, **all_metrics}
                )

                if eval_metrics["val_loss"] < self.best_loss:
                    self.best_loss = eval_metrics["val_loss"]
                    best_state = snapshot_weights(self.model)
                    self.patience_counter = 0
                    if self.checkpoint_dir:
                        self.save_checkpoint(self._checkpoint_filename("best"))
                else:
                    self.patience_counter += 1

                if self.checkpoint_dir:
                    self.save_checkpoint(self._checkpoint_filename("last"))

                if early_stopping and self.patience_counter >= patience:
                    logger.info(f"Early stopping at epoch {self.epoch}")
                    break
            if best_state is not None:
                self.model.load_state_dict(best_state)
            final_metrics = {}
            if test_loader is not None:
                final_metrics = self.evaluate(test_loader, "test")
                logger.info("Held-out test metrics: %s", final_metrics)
                if self.use_wandb:
                    wandb.log(final_metrics)
        finally:
            if self.use_wandb:
                wandb.finish()

        return {
            "history": self.loss_history,
            "best_loss": self.best_loss,
            "final_metrics": final_metrics,
        }

    def save_checkpoint(self, filename: str):
        if not self.checkpoint_dir:
            return
        path = self.checkpoint_dir / filename

        save_config = self.config.copy()
        if hasattr(self.model, "get_config"):
            save_config["model_config"] = self.model.get_config()

        torch.save(
            {
                "epoch": self.epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "best_loss": self.best_loss,
                "config": save_config,
                "model_params": self.model_params,
            },
            path,
        )
        logger.info(f"Saved checkpoint: {path}")

    def load_checkpoint(self, filename: str):
        if not self.checkpoint_dir:
            raise ValueError("No checkpoint directory set")
        path = self.checkpoint_dir / filename
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.epoch = checkpoint["epoch"]
        self.best_loss = checkpoint["best_loss"]
        logger.info(f"Loaded checkpoint: {path}")


def compare_with_baseline(
    model: nn.Module, baseline: EWMABaseline, test_loader: DataLoader, device: str = "cuda"
) -> Dict[str, float]:
    model.eval()
    
    total_model_off_diag_sse = 0.0
    total_baseline_off_diag_sse = 0.0
    total_samples = 0
    off_diag_mask = None

    with torch.no_grad():
        for X, Y, *_ in test_loader:  # V (volatility), P_start/P_end not used
            X, Y = X.to(device), Y.to(device)
            
            # Initialize mask on first batch
            if off_diag_mask is None:
                n_assets = Y.shape[-1]
                off_diag_mask = torch.tril(torch.ones(n_assets, n_assets, device=device), diagonal=-1).bool()
            
            X_model = X
            if X.dim() == 4 and not hasattr(model, 'n_features'):
                X_model = X[..., 0]
                
            pred_model = model(X_model)
            pred_baseline = baseline.predict(X)
            
            batch_size = X.size(0)
            total_samples += batch_size

            # Accumulate Model SSE
            model_diff = pred_model[:, off_diag_mask] - Y[:, off_diag_mask]
            total_model_off_diag_sse += torch.sum(model_diff ** 2).item()

            # Accumulate Baseline SSE
            baseline_diff = pred_baseline[:, off_diag_mask] - Y[:, off_diag_mask]
            total_baseline_off_diag_sse += torch.sum(baseline_diff ** 2).item()

    num_off_diag_elements_per_matrix = off_diag_mask.sum().item()
    total_off_diag_elements = total_samples * num_off_diag_elements_per_matrix

    model_rmse = (total_model_off_diag_sse / total_off_diag_elements) ** 0.5
    baseline_rmse = (total_baseline_off_diag_sse / total_off_diag_elements) ** 0.5

    return {
        "model_off_diag_rmse": model_rmse,
        "baseline_off_diag_rmse": baseline_rmse,
        "improvement": baseline_rmse - model_rmse,
    }