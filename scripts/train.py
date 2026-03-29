"""Training script for ArticLake correlation prediction models."""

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
    MetalDataFetcher, DataProcessor, create_dataloaders,
    ArrowDataFetcher, create_streaming_dataloaders, create_time_split_dataloaders,
)
from src.models import SimpleNN, TimeSeriesTransformer, GraphTransformer, EWMABaseline, DCCGARCHBaseline
from src.training import Trainer, compare_with_baseline
from src.visualization import CorrelationPlotter
from config.settings import (
    DataFetcherConfig, 
    DatasetConfig, 
    TrainingConfig,
    SimpleNNConfig,
    TransformerConfig,
    GraphTransformerConfig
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
    if args.dataset == "arrow":
        fetcher = ArrowDataFetcher(
            data_path=args.arrow_path,
            bar_size=args.bar_size,
            max_tenors=args.n_tenors
        )
        
        # Safe schema discovery — reads a small sample via Arrow-native slice, no generator
        logger.info("Discovering available assets from Arrow schema...")
        discovered_assets = fetcher.peek_available_assets()
        logger.info("Finish discovering!")
        available_assets = [col for col in args.assets if col in discovered_assets]
        if not available_assets:
            for asset in args.assets:
                matched_cols = [c for c in discovered_assets if c.startswith(f"{asset}_")]
                available_assets.extend(matched_cols)
        if not available_assets:
            available_assets = discovered_assets
            
        logger.info(f"Using streaming assets: {available_assets}")
        
        processor = DataProcessor(window_size=args.window_size, stride=args.stride)
        
        cache_dir = args.cache_dir if args.cache_dir else None  # None → auto-detect
        cache_enabled = not args.no_cache

        dates_provided = all([
            args.train_start, args.train_end, args.test_start, args.test_end
        ])

        if dates_provided:
            logger.info(
                f"Using time-split dataloaders: "
                f"train=[{args.train_start}, {args.train_end})  "
                f"test=[{args.test_start}, {args.test_end})  "
                f"K={args.n_splits}  fold={args.fold_idx}"
            )
            train_loader, val_loader, test_loader = create_time_split_dataloaders(
                fetcher=fetcher,
                processor=processor,
                available_assets=available_assets,
                train_start=args.train_start,
                train_end=args.train_end,
                test_start=args.test_start,
                test_end=args.test_end,
                n_splits=args.n_splits,
                fold_idx=args.fold_idx,
                batch_size=args.batch_size,
                cache_dir=cache_dir,
                cache_enabled=cache_enabled,
            )
        else:
            logger.warning(
                "No date range specified — falling back to legacy chunk-modulo split. "
                "Pass --train_start, --train_end, --test_start, --test_end for "
                "reproducible time-based splits."
            )
            train_loader, test_loader = create_streaming_dataloaders(
                fetcher, processor, available_assets,
                batch_size=args.batch_size,
                cache_dir=cache_dir,
                cache_enabled=cache_enabled,
            )
            val_loader = None  # Not available in legacy mode

        # We'll sample test data lazily during plotting/comparison, not eagerly here
        X_test_sample = None
        Y_test_sample = None

    else:
        fetcher_config = DataFetcherConfig(
            interval=args.interval,
            period=args.period,
            output_dir=Path(args.output_dir)
        )
        fetcher = MetalDataFetcher(fetcher_config)
    
        try:
            prices = fetcher.get_merged_prices()
        except Exception as e:
            logger.error(f"Failed to fetch data: {e}")
            return
        
        # Select assets
        assert prices is not None 
        assert prices.shape[0] > args.window_size 
        logger.info(f'shape of the prices is {prices.shape}')
        available_assets = [col for col in args.assets if col in prices.columns]
        
        if not available_assets:
            # Check if columns are prefixed with the requested assets (like 'Copper (Cu)_CAD3M')
            for asset in args.assets:
                matched_cols = [c for c in prices.columns if c.startswith(f"{asset}_")]
                available_assets.extend(matched_cols)
                
        if not available_assets:
            logger.warning(f"None of the specified assets found. Using all available.")
            available_assets = list(prices.columns)
        
        logger.info(f"Using assets: {available_assets}")
        
        # Data processing
        processor = DataProcessor(
            window_size=args.window_size,
            stride=args.stride
        )
        
        filled_prices, raw_prices = processor.prepare_data(prices, available_assets)
        X, Y = processor.create_samples(filled_prices, raw_prices, available_assets)
        X_train, X_test, Y_train, Y_test = processor.split_data(X, Y, train_split=0.8)
        
        # Create dataloaders
        train_loader, test_loader = create_dataloaders(
            X_train, Y_train, X_test, Y_test,
            batch_size=args.batch_size
        )
        
        logger.info(f"Train: {len(X_train)} samples, Test: {len(X_test)} samples")
        
        X_test_sample = X_test
        Y_test_sample = Y_test
    
    # Model
    n_assets = len(available_assets)
    
    if args.model == "SimpleNN":
        model = SimpleNN(
            n_assets=n_assets,
            window_size=args.window_size,
            hidden_dim=128,
            encoder_dim=64,
            device=device
        )
    elif args.model == "Transformer":
        model = TimeSeriesTransformer(
            n_assets=n_assets,
            window_size=args.window_size,
            d_model=32,
            n_head=4,
            num_layers=2,
            device=device
        )
    elif args.model == "GraphTransformer":
        # For graph transformer, need to specify metals and tenors
        n_metals = args.n_metals
        n_tenors = args.n_tenors
        if n_metals * n_tenors != n_assets:
            logger.warning(f"args.n_metals ({n_metals}) * args.n_tenors ({n_tenors}) != n_assets ({n_assets}). Overriding to n_metals={n_assets}, n_tenors=1.")
            n_metals = n_assets
            n_tenors = 1
            
        model = GraphTransformer(
            n_metals=n_metals,
            n_tenors=n_tenors,
            window_size=args.window_size,
            d_model=32,
            n_head=4,
            device=device
        )
    else:
        raise ValueError(f"Unknown model: {args.model}")
    
    logger.info(f"Model: {model}")
    
    # Training config
    train_config = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "patience": args.patience,
    }
    
    # Trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        config=train_config,
        use_wandb=args.wandb,
        device=device,
        checkpoint_dir=Path(args.checkpoint_dir) if args.checkpoint_dir else None
    )
    
    # Train
    logger.info("Starting training...")
    results = trainer.train(epochs=args.epochs)
    
    logger.info(f"Training complete. Best loss: {results['best_loss']:.4f}")
    
    # Compare with baseline
    if args.compare_baseline:
        logger.info("Comparing with EWMA baseline...")
        baseline = EWMABaseline()
        comparison = compare_with_baseline(model, baseline, test_loader, device)
        logger.info(f"Model RMSE: {comparison['model_off_diag_rmse']:.4f}")
        logger.info(f"Baseline RMSE: {comparison['baseline_off_diag_rmse']:.4f}")
        logger.info(f"Improvement: {comparison['improvement']:.4f}")
    
    # Compare with DCC-GARCH baseline
    if args.compare_dcc_garch:
        logger.info("Fitting DCC-GARCH(1,1) baseline...")
        dcc_baseline = DCCGARCHBaseline()
        # Collect training returns for fitting
        train_returns = []
        for batch_x, _ in train_loader:
            train_returns.append(batch_x.numpy())
            if len(train_returns) * args.batch_size > 5000:
                break  # Use first ~5000 samples for fitting
        train_returns = np.concatenate(train_returns, axis=0)
        # Reshape: take the full concatenated window as a long return series
        fit_returns = train_returns.reshape(-1, n_assets)
        dcc_baseline.fit(fit_returns)
        
        dcc_comparison = compare_with_baseline(model, dcc_baseline, test_loader, device)
        logger.info(f"Model RMSE: {dcc_comparison['model_off_diag_rmse']:.4f}")
        logger.info(f"DCC-GARCH RMSE: {dcc_comparison['baseline_off_diag_rmse']:.4f}")
        logger.info(f"Improvement over DCC-GARCH: {dcc_comparison['improvement']:.4f}")
    
    # Save plots
    if args.plot:
        plotter = CorrelationPlotter()
        
        # Training history
        plotter.plot_training_history(
            results["history"],
            save_path=Path(args.output_dir) / "training_history.png"
        )
        
        # Prediction comparison — lazily sample test data if not already available
        if X_test_sample is None:
            try:
                test_batch = next(iter(test_loader))
                X_test_sample = test_batch[0].numpy()
                Y_test_sample = test_batch[1].numpy()
            except StopIteration:
                logger.warning("No test data available for plotting.")
        
        if X_test_sample is not None:
            model.eval()
            with torch.no_grad():
                pred = model(torch.tensor(X_test_sample[:1], dtype=torch.float32).to(device))
                true_corr = Y_test_sample[0]
                pred_corr = pred.cpu().numpy()[0]
        
            plotter.plot_prediction_comparison(
                true_corr, pred_corr,
                save_path=Path(args.output_dir) / "prediction_comparison.png"
            )
        
        # Plot learned graph if GraphTransformer
        if args.model == "GraphTransformer":
            try:
                plotter.plot_learned_graph(
                    model.adj_mask[:n_assets, :n_assets],
                    available_assets,
                    save_path=Path(args.output_dir) / "learned_graph.png"
                )
                logger.info("Learned graph visualized.")
            except Exception as e:
                logger.error(f"Failed to visualize learned graph: {e}")
                
        logger.info("Plots saved.")
    
    logger.info("Done!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ArticLake correlation model")
    
    # Data args
    parser.add_argument("--interval", type=str, default="5m")
    parser.add_argument("--period", type=str, default="1mo")
    parser.add_argument("--output_dir", type=str, default="data_metals")
    parser.add_argument("--assets", type=str, nargs="+", 
                        default=['Copper (Cu)', 'Aluminum (Al)', 'Nickel (Ni)', 'Lead (Pb)', 'Zinc (Zn)'])
    parser.add_argument("--dataset", type=str, default="arrow", choices=["yahoo", "arrow"])
    parser.add_argument("--arrow_path", type=str, default="dataset/*.arrow")
    parser.add_argument("--bar_size", type=str, default="1s")

    # Time-based split args (arrow dataset only)
    parser.add_argument("--train_start", type=str, default=None,
                        help="Inclusive start of training window, e.g. '2020-01-01'")
    parser.add_argument("--train_end", type=str, default=None,
                        help="Exclusive end of training window, e.g. '2024-01-01'")
    parser.add_argument("--test_start", type=str, default=None,
                        help="Inclusive start of test window, e.g. '2024-01-01'")
    parser.add_argument("--test_end", type=str, default=None,
                        help="Exclusive end of test window, e.g. '2025-01-01'")
    parser.add_argument("--n_splits", type=int, default=5,
                        help="Number of K-fold splits within the train window")
    parser.add_argument("--fold_idx", type=int, default=-1,
                        help="Which fold to use as validation (-1 = last / most recent)")

    # Caching args
    parser.add_argument("--cache_dir", type=str, default=None,
                        help="Cache directory for processed .npz files "
                             "(default: $RDS_EPHEMERAL/cache or ./cache)")
    parser.add_argument("--no_cache", action="store_true", default=False,
                        help="Disable .npz caching (always recompute from Arrow)")
    
    # Model args
    parser.add_argument("--model", type=str, default="GraphTransformer",
                        choices=["SimpleNN", "Transformer", "GraphTransformer"])
    parser.add_argument("--n_metals", type=int, default=2)
    parser.add_argument("--n_tenors", type=int, default=3)
    
    # Training args
    parser.add_argument("--window_size", type=int, default=100)
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    
    # Options
    parser.add_argument("--wandb", action="store_true", default=False)
    parser.add_argument("--compare_baseline", action="store_true", default=True)
    parser.add_argument("--compare_dcc_garch", action="store_true", default=True)
    parser.add_argument("--plot", action="store_true", default=True)
    parser.add_argument("--checkpoint_dir", type=str, default=None)
    
    args = parser.parse_args()
    main(args)
