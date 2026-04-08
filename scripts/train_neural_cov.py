"""Training script for End-to-End Neural Covariance Cleaning model.

Based on the architecture described in Bongiorno et al. (2026):
- Learnable Lag-Transformation
- Eigenvalue Cleaning (BiLSTM)
- Marginal Volatility Scaling (MLP)
- Portfolio Variance Loss for end-to-end training
"""

import argparse
import logging
import random
import numpy as np
import torch

# Add parent directory to path
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data import (
    ArrowDataFetcher,
    DataProcessor,
    create_time_split_dataloaders,
)
from src.data.neural_cov_dataset import NeuralCovarianceDataset, create_neural_cov_dataloaders
from src.models.neural_cov_cleaner import NeuralCovarianceCleaner, NeuralCovPredictor
from src.training.neural_cov_trainer import NeuralCovarianceTrainer
from config.constants import (
    DEFAULT_ASSETS,
    DEFAULT_ARROW_PATH,
    DEFAULT_BAR_SIZE_TRAIN,
    DEFAULT_N_METALS,
    DEFAULT_N_TENORS,
    DEFAULT_WINDOW_SIZE,
    DEFAULT_STRIDE,
    DEFAULT_SEED,
    DEFAULT_CHECKPOINT_DIR,
    DEFAULT_CACHE_DIR,
    TRAIN_START,
    TRAIN_END,
    TRAIN_TEST_START,
    TRAIN_TEST_END,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def set_seed(seed: int = 42):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main(args):
    """Main training function."""
    # Set seed
    set_seed(args.seed)

    # Device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    # Data fetching
    logger.info("Fetching data...")
    fetcher = ArrowDataFetcher(
        data_path=args.arrow_path, bar_size=args.bar_size, max_tenors=args.n_tenors
    )

    # Discover available assets
    logger.info("Discovering available assets...")
    discovered_assets = fetcher.peek_available_assets()
    available_assets = [col for col in args.assets if col in discovered_assets]
    if not available_assets:
        for asset in args.assets:
            matched_cols = [c for c in discovered_assets if c.startswith(f"{asset}_")]
            available_assets.extend(matched_cols)
    if not available_assets:
        available_assets = list(discovered_assets)

    n_assets = len(available_assets)
    logger.info(f"Using {n_assets} assets: {available_assets}")

    processor = DataProcessor(window_size=args.window_size, stride=args.stride)

    cache_dir = args.cache_dir if args.cache_dir else None
    cache_enabled = not args.no_cache

    # For neural covariance model, we need (R_in, R_out) pairs
    # R_in: lookback window, R_out: forward window for OOS covariance
    train_loader, val_loader, test_loader = create_neural_cov_dataloaders(
        fetcher=fetcher,
        processor=processor,
        available_assets=available_assets,
        train_start=args.train_start,
        train_end=args.train_end,
        test_start=args.test_start,
        test_end=args.test_end,
        n_splits=args.n_splits,
        fold_idx=args.fold_idx,
        window_in=args.window_size,
        window_out=args.window_out,
        batch_size=args.batch_size,
        cache_dir=cache_dir,
        cache_enabled=cache_enabled,
    )

    # Model
    # Use larger window for neural covariance (paper uses 1200)
    # For compatibility with existing data, we use what's available
    n_metals = args.n_metals
    n_tenors = args.n_tenors
    if n_metals * n_tenors != n_assets:
        n_metals = n_assets
        n_tenors = 1

    logger.info(f"Creating NeuralCovarianceCleaner: "
                f"n_assets={n_assets}, window_size={args.window_size}, "
                f"bilstm_hidden={args.bilstm_hidden}")

    model = NeuralCovarianceCleaner(
        n_assets=n_assets,
        window_size=args.window_size,
        bilstm_hidden=args.bilstm_hidden,
        device=device,
    )
    logger.info(f"Model: {model}")

    # Training config with paper-recommended defaults
    train_config = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "patience": args.patience,
        "min_delta": args.min_delta,
        "grad_clip_norm": args.grad_clip,
        "lr_decay_factor": args.lr_decay_factor,
        "lr_decay_patience": args.lr_decay_patience,
    }

    # Trainer
    trainer = NeuralCovarianceTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        config=train_config,
        use_wandb=args.wandb,
        device=device,
        checkpoint_dir=Path(args.checkpoint_dir) if args.checkpoint_dir else None,
    )

    # Train
    logger.info("Starting Neural Covariance training...")
    results = trainer.train(epochs=args.epochs, early_stopping=args.early_stopping)

    logger.info(f"Training complete. Best loss: {results['best_loss']:.6f}")
    logger.info(f"Test metrics: {results['test_metrics']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train End-to-End Neural Covariance Cleaning model"
    )

    # Data args
    parser.add_argument("--assets", type=str, nargs="+", default=DEFAULT_ASSETS)
    parser.add_argument("--arrow_path", type=str, default=DEFAULT_ARROW_PATH)
    parser.add_argument("--bar_size", type=str, default=DEFAULT_BAR_SIZE_TRAIN)

    # Time-based split args
    parser.add_argument("--train_start", type=str, default=TRAIN_START)
    parser.add_argument("--train_end", type=str, default=TRAIN_END)
    parser.add_argument("--test_start", type=str, default=TRAIN_TEST_START)
    parser.add_argument("--test_end", type=str, default=TRAIN_TEST_END)
    parser.add_argument("--n_splits", type=int, default=10)
    parser.add_argument("--fold_idx", type=int, default=-1)

    # Caching args
    parser.add_argument("--cache_dir", type=str, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--no_cache", action="store_true", default=False)

    # Model args
    parser.add_argument("--n_metals", type=int, default=DEFAULT_N_METALS)
    parser.add_argument("--n_tenors", type=int, default=DEFAULT_N_TENORS)
    parser.add_argument("--window_size", type=int, default=DEFAULT_WINDOW_SIZE)
    parser.add_argument(
        "--window_out",
        type=int,
        default=5,
        help="Forward window for OOS covariance computation (default: 5 days)",
    )
    parser.add_argument(
        "--bilstm_hidden",
        type=int,
        default=64,
        help="BiLSTM hidden size (omega=64 in paper)",
    )

    # Training args
    parser.add_argument("--stride", type=int, default=DEFAULT_STRIDE)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument(
        "--lr", type=float, default=1e-4, help="Learning rate (paper: 1e-4)"
    )
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument(
        "--grad_clip", type=float, default=1.0, help="Gradient clipping norm (paper: 1.0)"
    )
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--min_delta", type=float, default=1e-6)
    parser.add_argument("--lr_decay_factor", type=float, default=0.5)
    parser.add_argument("--lr_decay_patience", type=int, default=5)
    parser.add_argument("--early_stopping", action="store_true", default=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)

    # Options
    parser.add_argument("--wandb", action="store_true", default=True)
    parser.add_argument("--checkpoint_dir", type=str, default=DEFAULT_CHECKPOINT_DIR)

    args = parser.parse_args()
    main(args)