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
        test_loader: DataLoader,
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
        self.test_loader = test_loader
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
        if criterion is None:
            logger.info("We are using defualt criterion: OffDiagonalLoss")
        else:
            logger.info(f"We are using: {criterion} as loss")
        self.criterion = criterion if criterion is not None else OffDiagonalLoss()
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
            self.model.train()
            total_loss = 0.0
            total_min_eigval = 0.0
            total_max_eigval = 0.0
            total_samples = 0
            
            # Track Sum of Squared Errors (SSE) for accurate RMSE
            total_full_sse = 0.0
            total_off_diag_sse = 0.0

            pbar = tqdm(self.train_loader, desc="Training")
            for X, Y, V, *_ in pbar:  # V = per-asset realized vol; passed to FullCovGMVLoss
                X, Y = X.to(self.device), Y.to(self.device)
                V = V.to(self.device)
                if hasattr(self.criterion, "set_vol_target"):
                    self.criterion.set_vol_target(V)
                X_prepared = self._prepare_input(X)
                
                self.optimizer.zero_grad()
                pred = self.model(X_prepared)
                loss = self.criterion(pred, Y)
                if self.model_regularizer is not None:
                    reg_loss = self.model_regularizer(self.model)
                    loss = loss + reg_loss

                if torch.isnan(loss):
                    logger.error("NaN loss detected! Saving debug state...")
                    save_dir = self.checkpoint_dir if self.checkpoint_dir else Path(".")
                    save_path = save_dir / f"nan_debug_state_{self.run_timestamp}.pt"
                    debug_state = {
                        "X_raw": X.cpu(),
                        "X_prepared": X_prepared.cpu(),
                        "Y": Y.cpu(),
                        "pred": pred.detach().cpu(),
                        "model_state_dict": self.model.state_dict(),
                        "optimizer_state_dict": self.optimizer.state_dict(),
                    }
                    torch.save(debug_state, save_path)
                    logger.error(f"Debug state successfully saved to: {save_path}")
                    raise ValueError(f"Training aborted due to NaN loss. Debug state saved at {save_path}")

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()

                # Weight by batch size
                batch_size = X.size(0)
                total_loss += loss.item() * batch_size
                total_samples += batch_size

                with torch.no_grad():
                    # Accumulate SSE
                    total_full_sse += torch.sum((pred - Y) ** 2).item()
                    off_diag_diff = pred[:, self.off_diag_mask] - Y[:, self.off_diag_mask]
                    total_off_diag_sse += torch.sum(off_diag_diff ** 2).item()
                    
                    # Eigenvalue check
                    if torch.isnan(pred).any():
                        logger.warning("NaN detected in predictions, skipping eigenvalue computation")
                        batch_min_eigval = float('nan')
                        batch_max_eigval = float('nan')
                    else:
                        eigvals = torch.linalg.eigvalsh(pred)
                        batch_min_eigval = eigvals.min(dim=-1)[0].mean().item()
                        batch_max_eigval = eigvals.max(dim=-1)[0].mean().item()
                        if not torch.isnan(torch.tensor(batch_min_eigval)):
                            total_min_eigval += batch_min_eigval * batch_size
                            total_max_eigval += batch_max_eigval * batch_size

                # Compute running metrics for progress bar
                num_off_diag_elements = self.off_diag_mask.sum().item()
                num_total_elements = Y.shape[-1] * Y.shape[-2]
                
                pbar.set_postfix(
                    avg_loss=f"{(total_loss / total_samples):.4f}",
                    full_rmse=f"{((total_full_sse / (total_samples * num_total_elements)) ** 0.5):.4f}",
                    off_diag_rmse=f"{((total_off_diag_sse / (total_samples * num_off_diag_elements)) ** 0.5):.4f}",
                    min_eig=f"{batch_min_eigval:.4e}",
                    max_eig=f"{batch_max_eigval:.4e}",
                )


            avg_min_eig = total_min_eigval / total_samples
            avg_max_eig = total_max_eigval / total_samples
            metrics = {
                "train_loss": total_loss / total_samples,
                "train_full_rmse": (total_full_sse / (total_samples * num_total_elements)) ** 0.5,
                "train_off_diag_rmse": (total_off_diag_sse / (total_samples * num_off_diag_elements)) ** 0.5,
                "train_min_eigval": avg_min_eig,
                "train_max_eigval": avg_max_eig,
                "train_condition_number": avg_max_eig / (avg_min_eig + 1e-8),
            }
            if hasattr(self.criterion, "get_loss_components"):
                for k, v in self.criterion.get_loss_components().items():
                    metrics[f"train_{k}"] = v
            return metrics


    @torch.no_grad()
    def evaluate(self) -> Dict[str, float]:
        self.model.eval()
        
        total_loss = 0.0
        total_off_diag_sse = 0.0
        total_samples = 0
        total_min_eigval = 0.0
        total_max_eigval = 0.0

        for X, Y, V, *_ in self.test_loader:  # V = per-asset realized vol
            X, Y = X.to(self.device), Y.to(self.device)
            V = V.to(self.device)
            if hasattr(self.criterion, "set_vol_target"):
                self.criterion.set_vol_target(V)
            X_prepared = self._prepare_input(X)
            pred = self.model(X_prepared)

            batch_size = X.size(0)
            loss = self.criterion(pred, Y)
            if self.model_regularizer is not None:
                loss = loss + self.model_regularizer(self.model)

            total_loss += loss.item() * batch_size
            total_samples += batch_size

            # Accumulate SSE for off-diagonal
            off_diag_diff = pred[:, self.off_diag_mask] - Y[:, self.off_diag_mask]
            total_off_diag_sse += torch.sum(off_diag_diff ** 2).item()
            
            # Monitor stability
            if torch.isnan(pred).any():
                logger.warning("NaN detected in evaluation predictions.")
            else:
                eigvals = torch.linalg.eigvalsh(pred)
                total_min_eigval += eigvals.min(dim=-1)[0].sum().item()
                total_max_eigval += eigvals.max(dim=-1)[0].sum().item()

        num_off_diag_elements_per_matrix = self.off_diag_mask.sum().item()
        total_off_diag_elements = total_samples * num_off_diag_elements_per_matrix

        avg_min_eig = total_min_eigval / total_samples
        avg_max_eig = total_max_eigval / total_samples
        metrics = {
            "test_loss": total_loss / total_samples,
            "test_off_diag_rmse": (total_off_diag_sse / total_off_diag_elements) ** 0.5,
            "test_min_eigval": avg_min_eig,
            "test_max_eigval": avg_max_eig,
            "test_condition_number": avg_max_eig / (avg_min_eig + 1e-8),
        }
        if hasattr(self.criterion, "get_loss_components"):
            for k, v in self.criterion.get_loss_components().items():
                metrics[f"test_{k}"] = v
        return metrics

    def train(self, epochs: Optional[int] = None, early_stopping: bool = False) -> Dict[str, Any]:
        epochs = epochs or self.config.get("epochs", 50)
        patience = self.config.get("patience", 1000)
        # min_delta = self.config.get("min_delta", 1e-4)

        logger.info(f"Starting training for {epochs} epochs...")

        try:
            for epoch in range(epochs):
                self.epoch = epoch + 1
                train_metrics = self.train_epoch()
                eval_metrics = self.evaluate()

                # Combine all metrics for logging
                all_metrics = {**train_metrics, **eval_metrics}
                train_loss = train_metrics["train_loss"]

                if self.use_wandb:
                    wandb.log({"epoch": self.epoch, **all_metrics})

                logger.info(
                    f"Epoch {self.epoch}/{epochs} - Train: {train_loss:.4f}, Test: {eval_metrics['test_loss']:.4f}"
                )

                self.loss_history.append(
                    {"epoch": self.epoch, **all_metrics}
                )

                if eval_metrics["test_loss"] < self.best_loss:
                    self.best_loss = eval_metrics["test_loss"]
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
        finally:
            if self.use_wandb:
                wandb.finish()

        final_metrics = self.evaluate()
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