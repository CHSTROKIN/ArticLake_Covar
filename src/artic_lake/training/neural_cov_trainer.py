"""Trainer for End-to-End Neural Covariance Cleaning model.

Custom trainer that uses portfolio variance as the loss function,
enabling backpropagation from portfolio performance to input parameters.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Dict, Any, Optional, Tuple
import logging
from pathlib import Path
from tqdm import tqdm
from datetime import datetime
import numpy as np

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

from artic_lake.models.neural_cov_cleaner import NeuralCovarianceCleaner, NeuralCovPredictor
from artic_lake.training.losses import PortfolioVarianceLoss, CombinedCovarianceLoss

logger = logging.getLogger(__name__)


class NeuralCovarianceTrainer:
    """Trainer for Neural Covariance Cleaning architecture.

    Key differences from standard Trainer:
        - Uses portfolio variance loss (not MSE)
        - Requires both input returns AND future returns for loss
        - Gradient clipping for stability
        - Dimension-agnostic training (optional)
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: DataLoader,
        config: Optional[Dict[str, Any]] = None,
        use_wandb: bool = True,
        wandb_project: str = "artic_lake",
        wandb_entity: Optional[str] = None,
        device: str = "cuda",
        checkpoint_dir: Optional[Path] = None,
    ):
        """Initialize trainer.

        Args:
            model: NeuralCovarianceCleaner or NeuralCovPredictor model
            train_loader: Training DataLoader
            val_loader: Validation DataLoader
            test_loader: Test DataLoader
            config: Training configuration dict
            use_wandb: Whether to use Weights & Biases
            wandb_project: WandB project name
            wandb_entity: WandB entity (username/org)
            device: Device for computation
            checkpoint_dir: Directory for saving checkpoints
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.device = device

        # Training config with paper-recommended defaults
        self.config = config or {
            "epochs": 50,
            "batch_size": 1,
            "learning_rate": 1e-4,
            "weight_decay": 0.0,
            "patience": 10,
            "min_delta": 1e-6,
            "grad_clip_norm": 1.0,
            "lr_decay_factor": 0.5,
            "lr_decay_patience": 5,
        }

        # Adam optimizer (paper recommendation)
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.config.get("learning_rate", 1e-4),
            weight_decay=self.config.get("weight_decay", 0.0),
        )

        # Primary loss: portfolio variance
        self.loss_fn = PortfolioVarianceLoss(scale_by_n=True)

        # Optional combined loss with auxiliary terms
        self.use_combined_loss = self.config.get("use_combined_loss", False)
        if self.use_combined_loss:
            self.combined_loss_fn = CombinedCovarianceLoss(
                port_var_weight=self.config.get("port_var_weight", 1.0),
                corr_mse_weight=self.config.get("corr_mse_weight", 0.1),
                eigenvalue_reg_weight=self.config.get("eigenvalue_reg_weight", 0.0),
                weight_reg_weight=self.config.get("weight_reg_weight", 0.0),
            )

        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=self.config.get("lr_decay_factor", 0.5),
            patience=self.config.get("lr_decay_patience", 5),
            verbose=True,
        )

        # WandB setup
        self.use_wandb = use_wandb and WANDB_AVAILABLE
        if self.use_wandb:
            wandb.init(
                project=wandb_project,
                entity=wandb_entity,
                config=self.config,
            )
            logger.info(f"WandB initialized: {wandb_project}")

        # Checkpoint setup
        self.checkpoint_dir = checkpoint_dir
        if checkpoint_dir:
            checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Training state
        self.epoch = 0
        self.best_loss = float("inf")
        self.patience_counter = 0
        self.loss_history = []
        self.run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    def train_epoch(self) -> Tuple[float, Dict[str, float]]:
        """Train for one epoch.

        Returns:
            Tuple of (average_loss, loss_components_dict)
        """
        self.model.train()
        total_loss = 0.0
        n_batches = 0
        all_components = {}

        grad_clip_norm = self.config.get("grad_clip_norm", 1.0)

        for batch_data in tqdm(self.train_loader, desc="Training"):
            # Handle different data formats
            if isinstance(batch_data, tuple):
                if len(batch_data) == 2:
                    # (R_in, R_out) for portfolio variance loss
                    R_in, R_out = batch_data
                    
                    # Compute realized covariance from out-of-sample returns
                    # R_out shape: (batch, window_out, n) or (batch, n)
                    if R_out.dim() == 3:
                        # Covariance over time axis
                        R_out_centered = R_out - R_out.mean(dim=1, keepdim=True)
                        realized_cov = torch.bmm(
                            R_out_centered.transpose(1, 2), R_out_centered
                        ) / (R_out.shape[1] - 1)
                    elif R_out.dim() == 2:
                        # Single period: outer product approximation
                        realized_cov = R_out.unsqueeze(-1) * R_out.unsqueeze(-2)
                    else:
                        realized_cov = R_out  # Already a covariance matrix
                    
                elif len(batch_data) == 3:
                    # (R_in, R_out, target_corr) for combined loss
                    R_in, R_out, target_corr = batch_data
                    
                    if R_out.dim() == 3:
                        R_out_centered = R_out - R_out.mean(dim=1, keepdim=True)
                        realized_cov = torch.bmm(
                            R_out_centered.transpose(1, 2), R_out_centered
                        ) / (R_out.shape[1] - 1)
                    elif R_out.dim() == 2:
                        realized_cov = R_out.unsqueeze(-1) * R_out.unsqueeze(-2)
                    else:
                        realized_cov = R_out
                else:
                    continue
            else:
                continue

            # Ensure on device
            R_in = R_in.to(self.device)
            realized_cov = realized_cov.to(self.device)
            if len(batch_data) == 3:
                target_corr = target_corr.to(self.device)

            self.optimizer.zero_grad()

            # Forward pass
            if hasattr(self.model, 'forward_full'):
                Sigma_inv_NN, w_gmv, corr_NN, intermediate = self.model.forward_full(R_in)
            else:
                # If using NeuralCovPredictor wrapper
                _, w_gmv, corr_NN, intermediate = self.model.cleaner(R_in)

            # Compute loss
            if self.use_combined_loss and len(batch_data) == 3:
                eigenvalues = intermediate.get("inv_eigen_values", None)
                if eigenvalues is not None:
                    loss, components = self.combined_loss_fn(
                        weights=w_gmv,
                        realized_cov=realized_cov,
                        pred_corr=corr_NN,
                        target_corr=target_corr,
                        eigenvalues=eigenvalues,
                    )
                else:
                    loss = self.loss_fn(w_gmv, realized_cov)
                    components = {"portfolio_variance": loss.item()}
            else:
                loss = self.loss_fn(w_gmv, realized_cov)
                components = {"portfolio_variance": loss.item()}

            # Backward pass
            loss.backward()

            # Gradient clipping (paper recommendation: norm = 1.0)
            if grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip_norm)

            self.optimizer.step()

            # Accumulate
            total_loss += loss.item()
            n_batches += 1
            for k, v in components.items():
                all_components[k] = all_components.get(k, 0.0) + v

        # Average loss
        avg_loss = total_loss / max(n_batches, 1)
        avg_components = {k: v / max(n_batches, 1) for k, v in all_components.items()}

        return avg_loss, avg_components

    @torch.no_grad()
    def evaluate(self, loader: Optional[DataLoader] = None) -> Dict[str, float]:
        """Evaluate model on given loader.

        Args:
            loader: DataLoader to evaluate (defaults to test_loader)

        Returns:
            Dictionary of evaluation metrics
        """
        if loader is None:
            loader = self.test_loader

        self.model.eval()
        total_loss = 0.0
        n_batches = 0
        all_weights = []
        all_realized_vars = []

        for batch_data in loader:
            if isinstance(batch_data, tuple) and len(batch_data) >= 2:
                R_in, R_out = batch_data[0], batch_data[1]

                # Compute realized covariance
                if R_out.dim() == 3:
                    R_out_centered = R_out - R_out.mean(dim=1, keepdim=True)
                    realized_cov = torch.bmm(
                        R_out_centered.transpose(1, 2), R_out_centered
                    ) / (R_out.shape[1] - 1)
                elif R_out.dim() == 2:
                    realized_cov = R_out.unsqueeze(-1) * R_out.unsqueeze(-2)
                else:
                    realized_cov = R_out
            else:
                continue

            R_in = R_in.to(self.device)
            realized_cov = realized_cov.to(self.device)

            # Forward pass
            if hasattr(self.model, 'forward_full'):
                Sigma_inv_NN, w_gmv, corr_NN, intermediate = self.model.forward_full(R_in)
            else:
                _, w_gmv, corr_NN, intermediate = self.model.cleaner(R_in)

            # Loss
            loss = self.loss_fn(w_gmv, realized_cov)
            total_loss += loss.item()

            # Track per-sample portfolio variance for analysis
            n = w_gmv.shape[-1]
            w = w_gmv.unsqueeze(1)  # (batch, 1, n)
            port_var = torch.bmm(w, torch.bmm(realized_cov, w.transpose(1, 2))).squeeze()
            realized_var = port_var.cpu().numpy()

            all_weights.append(w_gmv.cpu().numpy())
            all_realized_vars.append(realized_var)
            n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)

        # Aggregate metrics
        metrics = {"eval_loss": avg_loss, "eval_portfolio_variance": avg_loss}

        if all_realized_vars:
            all_vars = np.concatenate(all_realized_vars)
            metrics["eval_mean_variance"] = float(np.mean(all_vars))
            metrics["eval_std_variance"] = float(np.std(all_vars))
            metrics["eval_median_variance"] = float(np.median(all_vars))

        if all_weights:
            all_w = np.concatenate(all_weights, axis=0)
            metrics["eval_mean_turnover"] = float(np.mean(np.abs(np.diff(all_w, axis=0))))

        return metrics

    def train(
        self, epochs: Optional[int] = None, early_stopping: bool = False
    ) -> Dict[str, Any]:
        """Run the full training loop.

        Args:
            epochs: Number of epochs (overrides config)
            early_stopping: Whether to use early stopping

        Returns:
            Dictionary with training results
        """
        epochs = epochs or self.config.get("epochs", 50)
        patience = self.config.get("patience", 10)
        min_delta = self.config.get("min_delta", 1e-6)

        logger.info(f"Starting Neural Covariance training for {epochs} epochs...")
        logger.info(f"Optimizer: Adam, LR={self.config.get('learning_rate', 1e-4)}, "
                    f"Grad Clip={self.config.get('grad_clip_norm', 1.0)}")

        for epoch in range(epochs):
            self.epoch = epoch + 1

            # Train
            train_loss, train_components = self.train_epoch()

            # Validate
            eval_metrics = self.evaluate(self.val_loader)

            # Log
            log_dict = {
                "epoch": self.epoch,
                "train_loss": train_loss,
                **{f"train_{k}": v for k, v in train_components.items()},
                **{f"val_{k}": v for k, v in eval_metrics.items()},
            }

            if self.use_wandb:
                wandb.log(log_dict)

            logger.info(
                f"Epoch {self.epoch}/{epochs} - "
                f"Train Loss: {train_loss:.6f} - "
                f"Val Loss: {eval_metrics.get('eval_loss', 'N/A'):.6f}"
            )

            self.loss_history.append({
                "epoch": self.epoch,
                "train_loss": train_loss,
                "train_components": train_components,
                **eval_metrics,
            })

            # Learning rate scheduling
            self.scheduler.step(eval_metrics.get("eval_loss", train_loss))

            # Checkpointing
            current_eval_loss = eval_metrics.get("eval_loss", float("inf"))
            if current_eval_loss < self.best_loss - min_delta:
                self.best_loss = current_eval_loss
                self.patience_counter = 0
                if self.checkpoint_dir:
                    self.save_checkpoint("best_model.pt")
            else:
                self.patience_counter += 1

            if early_stopping and self.patience_counter >= patience:
                logger.info(f"Early stopping at epoch {self.epoch}")
                break

        # Final evaluation on test set
        test_metrics = self.evaluate(self.test_loader)
        logger.info(f"Test Portfolio Variance: {test_metrics.get('eval_loss', 'N/A'):.6f}")

        if self.use_wandb:
            wandb.finish()

        return {
            "history": self.loss_history,
            "best_loss": self.best_loss,
            "test_metrics": test_metrics,
        }

    def save_checkpoint(self, filename: str):
        """Save model checkpoint."""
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
                "scheduler_state_dict": self.scheduler.state_dict(),
                "best_loss": self.best_loss,
                "config": save_config,
            },
            path,
        )
        logger.info(f"Saved checkpoint: {path}")

    def load_checkpoint(self, filename: str) -> Dict[str, Any]:
        """Load model checkpoint.

        Args:
            filename: Checkpoint filename

        Returns:
            Checkpoint dict
        """
        if not self.checkpoint_dir:
            raise ValueError("No checkpoint directory set")
        path = self.checkpoint_dir / filename
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if "scheduler_state_dict" in checkpoint:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.epoch = checkpoint["epoch"]
        self.best_loss = checkpoint["best_loss"]
        logger.info(f"Loaded checkpoint: {path}")
        return checkpoint