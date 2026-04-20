"""Hyperparameter tuning script for ArticLake models using Optuna."""

import argparse
import logging
import random
import numpy as np
import torch
import optuna

# Add parent directory to path
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data import (
    MetalDataFetcher,
    ArrowDataFetcher,
    DataProcessor,
    DataProcessor,
    create_dataloaders,
    create_time_split_dataloaders,
)
from src.models import SimpleNN, TimeSeriesTransformer, GraphTransformer
from src.training import Trainer
from config.settings import DataFetcherConfig
from config.constants import (
    DEFAULT_ASSETS,
    DEFAULT_ARROW_PATH,
    DEFAULT_BAR_SIZE_TRAIN,
    DEFAULT_OUTPUT_DIR,
    TRAIN_START,
    TRAIN_END,
    TRAIN_TEST_START,
    TRAIN_TEST_END,
    DEFAULT_MODEL,
    DEFAULT_N_METALS,
    DEFAULT_N_TENORS,
    DEFAULT_WINDOW_SIZE,
    DEFAULT_STRIDE,
    DEFAULT_EPOCHS,
    DEFAULT_SEED,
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


def objective_streaming(trial: optuna.Trial, args, fetcher, processor, available_assets):
    """Optuna objective using streaming dataloaders (arrow datasets)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Hyperparameter search space
    lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
    batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])
    weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
    d_model = trial.suggest_categorical("d_model", [16, 32, 64, 128])
    n_head = trial.suggest_categorical("n_head", [2, 4, 8])
    num_layers = trial.suggest_int("num_layers", 1, 4)

    # Each trial gets its own streaming dataloaders (re-iterates data from disk)
    train_loader, val_loader, test_loader = create_time_split_dataloaders(
        fetcher=fetcher,
        processor=processor,
        available_assets=available_assets,
        train_start=args.train_start,
        train_end=args.train_end,
        test_start=args.test_start,
        test_end=args.test_end,
        batch_size=batch_size,
    )

    # Model
    n_assets = len(available_assets)

    if args.model == "SimpleNN":
        hidden_dim = trial.suggest_categorical("hidden_dim", [64, 128, 256])
        encoder_dim = trial.suggest_categorical("encoder_dim", [32, 64, 128])
        model = SimpleNN(
            n_assets=n_assets,
            window_size=args.window_size,
            hidden_dim=hidden_dim,
            encoder_dim=encoder_dim,
            device=device,
        )
    elif args.model == "TimeSeriesTransformer":
        model = TimeSeriesTransformer(
            n_assets=n_assets,
            window_size=args.window_size,
            d_model=d_model,
            n_head=n_head,
            num_layers=num_layers,
            device=device,
        )
    elif args.model == "GraphTransformer":
        n_metals = args.n_metals
        n_tenors = args.n_tenors
        if n_metals * n_tenors != n_assets:
            n_metals = n_assets
            n_tenors = 1
        model = GraphTransformer(
            n_metals=n_metals,
            n_tenors=n_tenors,
            window_size=args.window_size,
            d_model=d_model,
            n_head=n_head,
            device=device,
        )
    else:
        raise ValueError(f"Unknown model: {args.model}")

    # Training config
    train_config = {
        "epochs": args.epochs,
        "batch_size": batch_size,
        "learning_rate": lr,
        "weight_decay": weight_decay,
        "patience": 10,
    }

    # Trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        test_loader=val_loader,  # Tune against the validation split
        config=train_config,
        use_wandb=args.wandb,
        device=device,
    )

    # Train and return validation loss
    results = trainer.train(epochs=args.epochs)

    return results["best_loss"]


def objective_legacy(trial: optuna.Trial, args, X_train, Y_train, X_test, Y_test, available_assets):
    """Optuna objective using in-memory dataloaders (yahoo datasets, legacy)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"

    lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
    batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])
    weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
    d_model = trial.suggest_categorical("d_model", [16, 32, 64, 128])
    n_head = trial.suggest_categorical("n_head", [2, 4, 8])
    num_layers = trial.suggest_int("num_layers", 1, 4)

    train_loader, test_loader = create_dataloaders(
        X_train, Y_train, X_test, Y_test, batch_size=batch_size
    )

    n_assets = len(available_assets)

    if args.model == "SimpleNN":
        hidden_dim = trial.suggest_categorical("hidden_dim", [64, 128, 256])
        encoder_dim = trial.suggest_categorical("encoder_dim", [32, 64, 128])
        model = SimpleNN(
            n_assets=n_assets,
            window_size=args.window_size,
            hidden_dim=hidden_dim,
            encoder_dim=encoder_dim,
            device=device,
        )
    elif args.model == "TimeSeriesTransformer":
        model = TimeSeriesTransformer(
            n_assets=n_assets,
            window_size=args.window_size,
            d_model=d_model,
            n_head=n_head,
            num_layers=num_layers,
            device=device,
        )
    elif args.model == "GraphTransformer":
        n_metals, n_tenors = args.n_metals, args.n_tenors
        if n_metals * n_tenors != n_assets:
            n_metals, n_tenors = n_assets, 1
        model = GraphTransformer(
            n_metals=n_metals,
            n_tenors=n_tenors,
            window_size=args.window_size,
            d_model=d_model,
            n_head=n_head,
            device=device,
        )
    else:
        raise ValueError(f"Unknown model: {args.model}")

    train_config = {
        "epochs": args.epochs,
        "batch_size": batch_size,
        "learning_rate": lr,
        "weight_decay": weight_decay,
        "patience": 10,
    }
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        config=train_config,
        use_wandb=args.wandb,
        device=device,
    )
    results = trainer.train(epochs=args.epochs)
    return results["best_loss"]


def main(args):
    """Main hyperparameter tuning function."""
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    if args.dataset == "arrow":
        # ── Streaming path (default) ──
        logger.info("Using streaming Arrow dataset for tuning...")

        # Peek with a temporary fetcher to discover columns
        peek_fetcher = ArrowDataFetcher(
            data_path=args.arrow_path, bar_size=args.bar_size, max_tenors=args.n_tenors
        )
        logger.info("Peeking first chunk to establish column schema...")
        peek_gen = peek_fetcher.iter_data_in_arrow_file(chunk_rows=50000)
        try:
            first_chunk = next(peek_gen)
            prices_columns = first_chunk.columns
        except StopIteration:
            logger.error("No data found in streaming batches.")
            return
        finally:
            peek_gen.close()
            del peek_fetcher

        available_assets = [col for col in args.assets if col in prices_columns]
        if not available_assets:
            for asset in args.assets:
                matched_cols = [c for c in prices_columns if c.startswith(f"{asset}_")]
                available_assets.extend(matched_cols)
        if not available_assets:
            available_assets = list(prices_columns)

        logger.info(f"Using streaming assets: {available_assets}")

        # Fresh fetcher for actual streaming (each Optuna trial will re-iterate)
        if not all([args.train_start, args.train_end, args.test_start, args.test_end]):
            raise ValueError(
                "Date ranges are required for out-of-core streaming. "
                "Pass --train_start, --train_end, --test_start, --test_end."
            )

        fetcher = ArrowDataFetcher(
            data_path=args.arrow_path, bar_size=args.bar_size, max_tenors=args.n_tenors
        )
        processor = DataProcessor(window_size=args.window_size, stride=args.stride)

        study = optuna.create_study(direction="minimize")
        study.optimize(
            lambda trial: objective_streaming(trial, args, fetcher, processor, available_assets),
            n_trials=args.n_trials,
        )
    else:
        # ── Legacy in-memory path (yahoo) ──
        logger.info("Using legacy in-memory Yahoo dataset for tuning...")
        fetcher_config = DataFetcherConfig(
            interval=args.interval, period=args.period, output_dir=Path(args.output_dir)
        )
        fetcher = MetalDataFetcher(fetcher_config)

        try:
            prices = fetcher.get_merged_prices()
        except Exception as e:
            logger.error(f"Failed to fetch data: {e}")
            return

        available_assets = [col for col in args.assets if col in prices.columns]
        if not available_assets:
            logger.warning("None of the specified assets found. Using all available.")
            available_assets = list(prices.columns)

        processor = DataProcessor(window_size=args.window_size, stride=args.stride)
        filled_prices, raw_prices = processor.clean_data(prices, available_assets)
        X, Y, _ = processor.process_data(filled_prices, raw_prices, available_assets)
        X_train, X_test, Y_train, Y_test = processor.split_data(X, Y, train_split=0.8)

        study = optuna.create_study(direction="minimize")
        study.optimize(
            lambda trial: objective_legacy(
                trial, args, X_train, Y_train, X_test, Y_test, available_assets
            ),
            n_trials=args.n_trials,
        )

    logger.info("Hyperparameter tuning finished.")
    logger.info(f"Best trial validation loss: {study.best_trial.value}")
    logger.info("Best parameters found: ")
    for key, value in study.best_trial.params.items():
        logger.info(f"  {key}: {value}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tune ArticLake correlation model")

    # Data args
    parser.add_argument("--interval", type=str, default=DataFetcherConfig().interval)
    parser.add_argument("--period", type=str, default=DataFetcherConfig().period)
    parser.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--assets",
        type=str,
        nargs="+",
        default=DEFAULT_ASSETS,
    )
    parser.add_argument("--dataset", type=str, default="arrow", choices=["yahoo", "arrow"])
    parser.add_argument("--arrow_path", type=str, default=DEFAULT_ARROW_PATH)
    parser.add_argument("--bar_size", type=str, default=DEFAULT_BAR_SIZE_TRAIN)

    # Time-based split args (arrow dataset only)
    parser.add_argument("--train_start", type=str, default=TRAIN_START)
    parser.add_argument("--train_end", type=str, default=TRAIN_END)
    parser.add_argument("--test_start", type=str, default=TRAIN_TEST_START)
    parser.add_argument("--test_end", type=str, default=TRAIN_TEST_END)

    # Model args
    parser.add_argument(
        "--model",
        type=str,
        default="SimpleNN",
        choices=["SimpleNN", "TimeSeriesTransformer", "GraphTransformer"],
    )
    parser.add_argument("--n_metals", type=int, default=DEFAULT_N_METALS)
    parser.add_argument("--n_tenors", type=int, default=DEFAULT_N_TENORS)

    # Tuning args
    parser.add_argument("--n_trials", type=int, default=50)
    parser.add_argument("--window_size", type=int, default=DEFAULT_WINDOW_SIZE)
    parser.add_argument("--stride", type=int, default=DEFAULT_STRIDE)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)

    # Options
    parser.add_argument(
        "--wandb",
        action="store_true",
        default=False,
        help="Disable wandb for tuning to avoid clutter.",
    )

    args = parser.parse_args()
    main(args)
