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

from src.training.losses import OffDiagonalLoss

try:
    import wandb

    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

from src.models.base import EWMABaseline

logger = logging.getLogger(__name__)

def _warmup_numba(n_assets: int = 3):
    """JIT compile"""
    import numpy as np
    from src.data.processor import _compute_hy_matrix_numba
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
        use_wandb: bool = True,
        wandb_project: str = "artic_lake",
        wandb_entity: Optional[str] = None,
        device: str = "cuda",
        checkpoint_dir: Optional[Path] = None,
        criterion: Optional[nn.Module] = None,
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


        self.use_wandb = use_wandb and WANDB_AVAILABLE
        if self.use_wandb:
            wandb.init(project=wandb_project, entity=wandb_entity, config=self.config)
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
        logger.info("start to compile numba!")
        _warmup_numba(n_assets=self.n_assets)
        logger.info("numba compiled!")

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

    def train_epoch(self) -> float:
        self.model.train()
        total_loss = 0.0
        n_batches = 0
        pbar = tqdm(self.train_loader, desc="Training")
        for X, Y in pbar:
            X, Y = X.to(self.device), Y.to(self.device)
            X_prepared = self._prepare_input(X)
            self.optimizer.zero_grad()
            pred = self.model(X_prepared)
            loss = self.criterion(pred, Y)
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
            total_loss += loss.item()
            n_batches += 1
            avg_loss = total_loss / n_batches
            with torch.no_grad():
                full_rmse = torch.sqrt(torch.mean((pred - Y) ** 2)).item()
                off_diag_rmse = torch.sqrt(
                    torch.mean((pred[:, self.off_diag_mask] - Y[:, self.off_diag_mask]) ** 2)
                ).item()
            pbar.set_postfix(
                avg_loss=f"{avg_loss:.4f}", 
                full_rmse=f"{full_rmse:.4f}", 
                off_diag_rmse=f"{off_diag_rmse:.4f}"
            )

        return total_loss / n_batches

    @torch.no_grad()
    def evaluate(self) -> Dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        all_preds, all_targets = [], []
        n_batches = 0

        for X, Y in self.test_loader:
            X, Y = X.to(self.device), Y.to(self.device)
            X = self._prepare_input(X)
            pred = self.model(X)
            loss = self.criterion(pred, Y)
            total_loss += loss.item()
            all_preds.append(pred)
            all_targets.append(Y)
            n_batches += 1

        all_preds = torch.cat(all_preds, dim=0)
        all_targets = torch.cat(all_targets, dim=0)

        off_diag_rmse = torch.sqrt(
            torch.mean((all_preds[:, self.off_diag_mask] - all_targets[:, self.off_diag_mask]) ** 2)
        ).item()

        return {"test_loss": total_loss / n_batches, "off_diag_rmse": off_diag_rmse}

    def train(self, epochs: Optional[int] = None, early_stopping: bool = False) -> Dict[str, Any]:
        epochs = epochs or self.config.get("epochs", 50)
        patience = self.config.get("patience", 1000)
        # min_delta = self.config.get("min_delta", 1e-4)

        logger.info(f"Starting training for {epochs} epochs...")

        for epoch in range(epochs):
            self.epoch = epoch + 1
            train_loss = self.train_epoch()
            eval_metrics = self.evaluate()

            if self.use_wandb:
                wandb.log({"epoch": self.epoch, "train_loss": train_loss, **eval_metrics})

            logger.info(
                f"Epoch {self.epoch}/{epochs} - Train: {train_loss:.4f}, Test: {eval_metrics['test_loss']:.4f}"
            )

            self.loss_history.append(
                {"epoch": self.epoch, "train_loss": train_loss, **eval_metrics}
            )

            if eval_metrics["test_loss"] < self.best_loss:
                self.best_loss = eval_metrics["test_loss"]
                self.patience_counter = 0
                if self.checkpoint_dir:
                    model_name = self.model.__class__.__name__
                    filename = f"{model_name}_{self.run_timestamp}_best_model.pt"
                    self.save_checkpoint(filename)
            else:
                self.patience_counter += 1

            if early_stopping and self.patience_counter >= patience:
                logger.info(f"Early stopping at epoch {self.epoch}")
                break

        final_metrics = self.evaluate()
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
    all_model_preds, all_baseline_preds, all_targets = [], [], []

    with torch.no_grad():
        for X, Y in test_loader:
            X, Y = X.to(device), Y.to(device)
            # Handle multi-feature input for models that expect 3D
            X_model = X
            if X.dim() == 4 and not hasattr(model, 'n_features'):
                X_model = X[..., 0]
            all_model_preds.append(model(X_model))
            all_baseline_preds.append(baseline.predict(X))
            all_targets.append(Y)

    all_model_preds = torch.cat(all_model_preds, dim=0)
    all_baseline_preds = torch.cat(all_baseline_preds, dim=0)
    all_targets = torch.cat(all_targets, dim=0)

    n_assets = all_targets.shape[-1]
    off_diag_mask = torch.tril(torch.ones(n_assets, n_assets, device=device), diagonal=-1).bool()

    model_rmse = torch.sqrt(
        torch.mean((all_model_preds[:, off_diag_mask] - all_targets[:, off_diag_mask]) ** 2)
    ).item()
    baseline_rmse = torch.sqrt(
        torch.mean((all_baseline_preds[:, off_diag_mask] - all_targets[:, off_diag_mask]) ** 2)
    ).item()

    return {
        "model_off_diag_rmse": model_rmse,
        "baseline_off_diag_rmse": baseline_rmse,
        "improvement": baseline_rmse - model_rmse,
    }
