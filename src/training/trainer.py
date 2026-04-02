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

try:
    import wandb

    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

from src.models.base import EWMABaseline

logger = logging.getLogger(__name__)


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
        self.criterion = criterion if criterion is not None else nn.MSELoss()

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

        sample_batch = next(iter(train_loader))
        self.n_assets = sample_batch[1].shape[-1]

        self.off_diag_mask = torch.tril(
            torch.ones(self.n_assets, self.n_assets, device=device), diagonal=-1
        ).bool()

        self.run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    def train_epoch(self) -> float:
        self.model.train()
        total_loss = 0.0
        n_batches = 0

        for X, Y in tqdm(self.train_loader):
            X, Y = X.to(self.device), Y.to(self.device)
            self.optimizer.zero_grad()
            pred = self.model(X)
            loss = self.criterion(pred, Y)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
            n_batches += 1

        return total_loss / n_batches

    @torch.no_grad()
    def evaluate(self) -> Dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        all_preds, all_targets = [], []
        n_batches = 0

        for X, Y in self.test_loader:
            X, Y = X.to(self.device), Y.to(self.device)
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
        min_delta = self.config.get("min_delta", 1e-4)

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

            if eval_metrics["test_loss"] < self.best_loss - min_delta:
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
            all_model_preds.append(model(X))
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
