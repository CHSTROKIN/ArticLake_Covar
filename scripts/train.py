"""Training script for ArticLake correlation prediction models."""

import argparse
import logging
import random
import numpy as np
import torch

import sys
from pathlib import Path

from artic_lake.data.prepared import parse_cache_args
from artic_lake.data import (
    DataProcessor,
    ArrowDataFetcher,
    create_time_split_dataloaders,
    CacheManager,
    OUTRIGHT_ASSETS,
    MIXED_ASSETS,
)

from artic_lake.models import (
    SimpleNN,
    TimeSeriesTransformer,
    GraphTransformer,
    GraphFactorTransformer,
    EWMABaseline,
    DCCGARCHBaseline,
    GraphTransformerAbalation,
    GraphTransformerAbalationAverage,
    GraphAblationTransformerAxial,
    GraphTransformerDual,
    GraphTransformerJoint,
    GraphTransformerJointAblationAverage,
    GraphTransformerJointAblationNoAxial,
)
from artic_lake.training import Trainer, compare_with_baseline
from artic_lake.training.losses import OffDiagonalLoss, FisherZHuberLoss, SteinLoss, LogHuberLoss
from artic_lake.visualization import CorrelationPlotter
from artic_lake.config.settings import (
    DataFetcherConfig,
    DatasetConfig,
    TrainingConfig,
    SimpleNNConfig,
    TransformerConfig,
    GraphTransformerConfig,
)
from artic_lake.config.constants import (
    DEFAULT_ARROW_PATH,
    DEFAULT_BAR_SIZE_TRAIN,
    DEFAULT_OUTPUT_DIR,
    TRAIN_START,
    TRAIN_END,
    TRAIN_TEST_START,
    TRAIN_TEST_END,
    DEFAULT_N_SPLITS,
    DEFAULT_MODEL,
    DEFAULT_N_METALS,
    DEFAULT_N_TENORS,
    DEFAULT_WINDOW_SIZE,
    DEFAULT_STRIDE,
    DEFAULT_BATCH_SIZE_TRAIN,
    DEFAULT_EPOCHS,
    DEFAULT_LR,
    DEFAULT_SEED,
    DEFAULT_CHECKPOINT_DIR,
    DEFAULT_CACHE_DIR,
    DEFAULT_TARGET_HORIZON,
    DEFAULT_N_LEVEL,
)

from artic_lake.training.losses import (
    WeightedOffDiagonalLoss, GMVPortfolioLoss, WeightedSumLoss, PrecisionL1Loss,
    EigenvalueBarrierLoss, DualMatrixLoss, FullCovGMVLoss, VolAuxLoss,
    QLikeLoss, LogMSELoss, VolRMSELoss, VolMAELoss, LogHuberLoss
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def build_loss_module(name: str, args) -> torch.nn.Module:
    if name == "OffDiagonal":
        return OffDiagonalLoss()
    elif name == "FisherZHuber":
        return FisherZHuberLoss(delta=args.loss_delta)
    elif name == "Stein":
        return SteinLoss(eps=args.loss_eps)
    elif name == "WeightedOffDiagonal":
        return WeightedOffDiagonalLoss(
            threshold=args.loss_threshold,
            active_weight=args.active_weight,
            base_weight=args.base_weight,
        )
    elif name == "GMVPortfolio":
        return GMVPortfolioLoss(eps=args.gmv_eps, scale_by_n=not args.no_scale_by_n)
    elif name == "EigenvalueBarrier":
        return EigenvalueBarrierLoss(tau=args.eigen_barrier_tau)
    elif name == "DualMatrix":
        return DualMatrixLoss(lambda_sparse=args.dual_lambda_sparse, beta_consist=args.dual_beta_consist)
    elif name == "FullCovGMV":
        return FullCovGMVLoss(eps=args.gmv_eps, scale_by_n=not args.no_scale_by_n)
    elif name == "VolQLike":
        return VolAuxLoss(inner_loss=QLikeLoss(eps=args.loss_eps))
    elif name == "VolLogMSE":
        return VolAuxLoss(inner_loss=LogMSELoss(eps=args.loss_eps))
    elif name == "VolRMSE":
        return VolAuxLoss(inner_loss=VolRMSELoss())
    elif name == "VolMAE":
        return VolAuxLoss(inner_loss=VolMAELoss())
    elif name == "LogHuberLoss":
        return VolAuxLoss(inner_loss=LogHuberLoss())
    else:
        raise ValueError(
            f"Unknown loss '{name}'. Valid: OffDiagonal, FisherZHuber, Stein, WeightedOffDiagonal, "
            f"GMVPortfolio, EigenvalueBarrier, DualMatrix, FullCovGMV, VolQLike, VolLogMSE, VolRMSE, VolMAE"
        )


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
        data_path=args.arrow_path, max_tenors=args.n_tenors, n_levels=args.n_levels
    )

    outright_assets = list(OUTRIGHT_ASSETS)
    mixed_assets = list(MIXED_ASSETS)
    available_assets = outright_assets  # legacy name used for model output / plots
    logger.info(f"Outright targets ({len(outright_assets)}): {outright_assets}")
    logger.info(f"Mixed HY inputs  ({len(mixed_assets)}): {mixed_assets}")

    processor = DataProcessor(
        bar_size=args.bar_size,
        window_size=args.window_size,
        stride=args.stride,
        target_horizon=args.target_size,
        n_levels=args.n_levels,
    )

    cache_dir = args.cache_dir if args.cache_dir else None  # None → auto-detect
    cache_enabled = not args.no_cache

    cache_manager = CacheManager(cache_dir=cache_dir, cache_enabled=cache_enabled)

    dates_provided = all([args.train_start, args.train_end, args.test_start, args.test_end])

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
            cache_manager=cache_manager,  # Pass the new CacheManager
            mixed_assets=mixed_assets,
            outright_assets=outright_assets,
            train_start=args.train_start,
            train_end=args.train_end,
            test_start=args.test_start,
            test_end=args.test_end,
            n_splits=args.n_splits,
            fold_idx=args.fold_idx,
            batch_size=args.batch_size,
            prepared_cache=args.prepared_cache,
        )
    else:
        raise ValueError(
            "Date ranges are required for out-of-core streaming. "
            "Pass --train_start, --train_end, --test_start, --test_end "
            "to define the dataset cuts."
        )

    # We'll sample test data lazily during plotting/comparison, not eagerly here
    X_test_sample = None
    Y_test_sample = None

    # Model
    n_assets = len(available_assets)
    
    # Peek at the data to determine the number of features dynamically
    try:
        first_batch_x, *_ = next(iter(train_loader))
        n_features = first_batch_x.shape[-1] if first_batch_x.dim() == 4 else 1
    except StopIteration as exc:
        raise ValueError("No training samples. Check dates and window sizes.") from exc

    if args.model == "SimpleNN":
        model = SimpleNN(
            n_assets=n_assets,
            window_size=args.window_size,
            hidden_dim=128,
            encoder_dim=64,
            device=device,
        )
    elif args.model == "Transformer":
        model = TimeSeriesTransformer(
            n_assets=n_assets,
            window_size=args.window_size,
            d_model=32,
            n_head=4,
            num_layers=2,
            device=device,
        )
    elif args.model == "GraphTransformer":
        # For graph transformer, need to specify metals and tenors
        n_metals = args.n_metals
        n_tenors = args.n_tenors
        if n_metals * n_tenors != n_assets:
            logger.warning(
                f"args.n_metals ({n_metals}) * args.n_tenors ({n_tenors}) != n_assets ({n_assets}). Overriding to n_metals={n_assets}, n_tenors=1."
            )
            n_metals = n_assets
            n_tenors = 1

        model = GraphTransformer(
            n_metals=n_metals,
            n_tenors=n_tenors,
            window_size=args.window_size,
            d_model=32,
            n_head=4,
            n_features=n_features,
            device=device,
        )
    elif args.model == "GraphFactorTransformer":
        n_metals = args.n_metals
        n_tenors = args.n_tenors
        if n_metals * n_tenors != n_assets:
            logger.warning(
                f"args.n_metals ({n_metals}) * args.n_tenors ({n_tenors}) != n_assets ({n_assets}). Overriding to n_metals={n_assets}, n_tenors=1."
            )
            n_metals = n_assets
            n_tenors = 1

        model = GraphFactorTransformer(
            n_metals=n_metals,
            n_tenors=n_tenors,
            window_size=args.window_size,
            d_model=64,
            n_head=4,
            rank=4,
            n_features=n_features,
            device=device,
        )
    elif args.model == "GraphTransformerAbalation":
        n_metals = args.n_metals
        n_tenors = args.n_tenors
        if n_metals * n_tenors != n_assets:
            logger.warning(
                f"args.n_metals ({n_metals}) * args.n_tenors ({n_tenors}) != n_assets ({n_assets}). Overriding to n_metals={n_assets}, n_tenors=1."
            )
            n_metals = n_assets
            n_tenors = 1

        model = GraphTransformerAbalation(
            n_metals=n_metals,
            n_tenors=n_tenors,
            window_size=args.window_size,
            d_model=64,
            n_head=4,
            rank=4,
            n_features=n_features,
            device=device,
        )
    elif args.model == "GraphTransformerAbalationAverage":
        n_metals = args.n_metals
        n_tenors = args.n_tenors
        if n_metals * n_tenors != n_assets:
            logger.warning(
                f"args.n_metals ({n_metals}) * args.n_tenors ({n_tenors}) != n_assets ({n_assets}). Overriding to n_metals={n_assets}, n_tenors=1."
            )
            n_metals = n_assets
            n_tenors = 1

        model = GraphTransformerAbalationAverage(
            n_metals=n_metals,
            n_tenors=n_tenors,
            window_size=args.window_size,
            d_model=64,
            n_head=4,
            rank=4,
            n_features=n_features,
            device=device,
        )
    elif args.model == "GraphAblationTransformerAxial":
        n_metals = args.n_metals
        n_tenors = args.n_tenors
        if n_metals * n_tenors != n_assets:
            logger.warning(
                f"args.n_metals ({n_metals}) * args.n_tenors ({n_tenors}) != n_assets ({n_assets}). Overriding to n_metals={n_assets}, n_tenors=1."
            )
            n_metals = n_assets
            n_tenors = 1

        model = GraphAblationTransformerAxial(
            n_metals=n_metals,
            n_tenors=n_tenors,
            window_size=args.window_size,
            d_model=64,
            n_head=4,
            rank=10,
            n_features=n_features,
            device=device,
        )
    elif args.model == "GraphTransformerDual":
        n_metals = args.n_metals
        n_tenors = args.n_tenors
        if n_metals * n_tenors != n_assets:
            logger.warning(
                f"args.n_metals ({n_metals}) * args.n_tenors ({n_tenors}) != n_assets ({n_assets}). Overriding to n_metals={n_assets}, n_tenors=1."
            )
            n_metals = n_assets
            n_tenors = 1

        model = GraphTransformerDual(
            n_metals=n_metals,
            n_tenors=n_tenors,
            window_size=args.window_size,
            # d_model=64,
            # n_head=4,
            # rank=4,
            n_features=n_features,
            device=device,
        )
    elif args.model == "GraphTransformerJoint":
        n_metals = args.n_metals
        n_tenors = args.n_tenors
        if n_metals * n_tenors != n_assets:
            logger.warning(
                f"args.n_metals ({n_metals}) * args.n_tenors ({n_tenors}) != n_assets ({n_assets}). Overriding to n_metals={n_assets}, n_tenors=1."
            )
            n_metals = n_assets
            n_tenors = 1

        model = GraphTransformerJoint(
            n_metals=n_metals,
            n_tenors=n_tenors,
            window_size=args.window_size,
            d_model=64,
            n_head=4,
            l_max=60,
            n_features=n_features,
            device=device,
        )
    elif args.model == "GraphTransformerJointAblationAverage":
        n_metals = args.n_metals
        n_tenors = args.n_tenors
        if n_metals * n_tenors != n_assets:
            logger.warning(
                f"args.n_metals ({n_metals}) * args.n_tenors ({n_tenors}) != n_assets ({n_assets}). Overriding to n_metals={n_assets}, n_tenors=1."
            )
            n_metals = n_assets
            n_tenors = 1

        model = GraphTransformerJointAblationAverage(
            n_metals=n_metals,
            n_tenors=n_tenors,
            window_size=args.window_size,
            d_model=64,
            n_head=4,
            l_max=60,
            n_features=n_features,
            device=device,
        )
    elif args.model == "GraphTransformerJointNoAxial":
        n_metals = args.n_metals
        n_tenors = args.n_tenors
        if n_metals * n_tenors != n_assets:
            logger.warning(
                f"args.n_metals ({n_metals}) * args.n_tenors ({n_tenors}) != n_assets ({n_assets}). Overriding to n_metals={n_assets}, n_tenors=1."
            )
            n_metals = n_assets
            n_tenors = 1

        model = GraphTransformerJointAblationNoAxial(
            n_metals=n_metals,
            n_tenors=n_tenors,
            window_size=args.window_size,
            d_model=64,
            n_head=4,
            l_max=60,
            n_features=n_features,
            device=device,
        )
    else:
        raise ValueError(f"Unknown model: {args.model}")

    # Load pre-trained weights if provided
    if args.checkpoint_path:
        checkpoint_path = Path(args.checkpoint_path)
        if checkpoint_path.exists():
            logger.info(f"Loading weights from {checkpoint_path}...")
            checkpoint = torch.load(checkpoint_path, map_location=device)
            state_dict = (
                checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
            )
            model.load_state_dict(state_dict)
            logger.info("Model weights loaded successfully.")
        else:
            logger.error(f"Checkpoint file not found: {args.checkpoint_path}")
            sys.exit(1)

    logger.info(f"Model: {model}")

    # Training config
    train_config = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "patience": args.patience,
    }

    # Criterion
    if args.losses is not None:
        weights = args.loss_weights if args.loss_weights is not None else [1.0] * len(args.losses)
        if len(weights) != len(args.losses):
            raise ValueError(
                f"--losses ({len(args.losses)} items) and --loss_weights ({len(weights)} items) must have the same length"
            )
        modules = [build_loss_module(n, args) for n in args.losses]
        criterion = WeightedSumLoss(list(zip(args.losses, modules, weights)))
        loss_name = "+".join(f"{n}x{w}" for n, w in zip(args.losses, weights))
        logger.info(f"Using WeightedSumLoss: {loss_name}")

    else:
        criterion = build_loss_module(args.loss, args)
        loss_name = args.loss

    # Bind model reference into any loss that needs it (DualMatrixLoss, FullCovGMVLoss, VolAuxLoss, …)
    # WeightedSumLoss.set_model cascades to all sub-losses automatically.
    def _bind_model_losses(loss_module, model):
        if hasattr(loss_module, "set_model"):
            loss_module.set_model(model)

    _bind_model_losses(criterion, model)

    # Optional model regularizer (GraphFactorTransformer only)
    model_regularizer = None
    if args.precision_l1 > 0.0:
        if args.model != "GraphFactorTransformer":
            logger.warning("--precision_l1 is only supported for GraphFactorTransformer; ignoring.")
        else:
            model_regularizer = PrecisionL1Loss(lambda_l1=args.precision_l1)
            logger.info(f"PrecisionL1Loss enabled: lambda_l1={args.precision_l1}")

    # Collect model/data params that identify this run — embedded in the
    # checkpoint filename and logged to WandB so every artefact is self-describing.
    model_params = {
        "model": args.model,
        "window_size": args.window_size,
        "stride": args.stride,
        "batch_size": args.batch_size,
        "n_assets": len(available_assets),
        "n_metals": args.n_metals,
        "n_tenors": args.n_tenors,
        "bar_size": args.bar_size,
        "target_size": args.target_size,
        "loss": loss_name,
        "n_splits": args.n_splits,
        "fold_idx": args.fold_idx,
        "train_start": args.train_start,
        "train_end": args.train_end,
        "test_start": args.test_start,
        "test_end": args.test_end,
    }

    # Trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        n_assets=len(available_assets),
        config=train_config,
        model_params=model_params,
        use_wandb=args.wandb,
        device=device,
        checkpoint_dir=Path(args.checkpoint_dir) if args.checkpoint_dir else None,
        criterion=criterion,
        model_regularizer=model_regularizer,
    )

    # Train
    logger.info("Starting training...")
    results = trainer.train(epochs=args.epochs, test_loader=test_loader)

    logger.info(f"Training complete. Best validation loss: {results['best_loss']:.4f}")

    # Save plots
    if args.plot:
        plotter = CorrelationPlotter()

        # Training history
        plotter.plot_training_history(
            results["history"], save_path=Path(args.output_dir) / "training_history.png"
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
                x_input = torch.tensor(X_test_sample[:1], dtype=torch.float32).to(device)
                # Handle multi-feature input for models that expect 3D
                if x_input.dim() == 4 and not hasattr(model, 'n_features'):
                    x_input = x_input[..., 0]
                pred = model(x_input)
                true_corr = Y_test_sample[0]
                pred_corr = pred.cpu().numpy()[0]

            plotter.plot_prediction_comparison(
                true_corr, pred_corr, save_path=Path(args.output_dir) / "prediction_comparison.png"
            )

        # Plot learned graph if GraphTransformer
        if args.model in ("GraphTransformer", "GraphFactorTransformer"):
            try:
                plotter.plot_learned_graph(
                    attention_matrix=model.last_attention, 
                    asset_names=available_assets,
                    save_path=Path(args.output_dir) / "learned_lead_lag_graph.png",
                )
                logger.info("Learned graph visualized.")
            except Exception as e:
                logger.error(f"Failed to visualize learned graph: {e}")

        logger.info("Plots saved.")

    logger.info("Done!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ArticLake correlation model")

    # Data args
    parser.add_argument("--interval", type=str, default=DataFetcherConfig().interval)
    parser.add_argument("--period", type=str, default=DataFetcherConfig().period)
    parser.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--dataset", type=str, default="arrow", choices=["arrow"])
    parser.add_argument("--arrow_path", type=str, default=DEFAULT_ARROW_PATH)
    parser.add_argument("--bar_size", type=str, default=DEFAULT_BAR_SIZE_TRAIN)
    parser.add_argument(
        "--n_levels",
        type=int,
        default=DEFAULT_N_LEVEL,
        help="Number of order book levels to include as features (1=L1 only, 10=full book). "
             "n_features = 6 + 4*(n_levels-1) (ch0-2: return + L1 log-sizes; ch3-5: OFI, "
             "relative spread, micro-price deviation; per level: log-depth x2 + log-size x2).",
    )

    # Time-based split args (arrow dataset only)
    parser.add_argument(
        "--train_start",
        type=str,
        default=TRAIN_START,
        help="Inclusive start of training window, e.g. '2020-01-01'",
    )
    parser.add_argument(
        "--train_end",
        type=str,
        default=TRAIN_END,
        help="Exclusive end of training window, e.g. '2024-01-01'",
    )
    parser.add_argument(
        "--test_start",
        type=str,
        default=TRAIN_TEST_START,
        help="Inclusive start of test window, e.g. '2024-01-01'",
    )
    parser.add_argument(
        "--test_end",
        type=str,
        default=TRAIN_TEST_END,
        help="Exclusive end of test window, e.g. '2025-01-01'",
    )
    parser.add_argument(
        "--n_splits", type=int, default=10, help="Number of K-fold splits within the train window"
    )
    parser.add_argument(
        "--fold_idx",
        type=int,
        default=-1,
        help="Which fold to use as validation (-1 = last / most recent)",
    )

    # Caching args
    parser.add_argument(
        "--cache_dir",
        type=str,
        default=DEFAULT_CACHE_DIR,
        help="Cache directory for processed .npz files "
        "(default: /rds/general/user/hq122/ephemeral/cache or ./cache)",
    )
    parser.add_argument(
        "--no_cache",
        action="store_true",
        default=False,
        help="Disable .npz caching (always recompute from Arrow)",
    )

    # Model args
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        choices=["SimpleNN", "Transformer", "GraphTransformer", "GraphFactorTransformer",
                 "GraphTransformerAbalation", "GraphTransformerAbalationAverage", "GraphAblationTransformerAxial",
                 "GraphTransformerDual", "GraphTransformerJoint", "GraphTransformerJointAblationAverage",
                 "GraphTransformerJointNoAxial"],
    )
    parser.add_argument("--n_metals", type=int, default=DEFAULT_N_METALS)
    parser.add_argument("--n_tenors", type=int, default=DEFAULT_N_TENORS)

    # Training args
    parser.add_argument("--window_size", type=int, default=DEFAULT_WINDOW_SIZE)
    parser.add_argument("--target_size", type=int, default=DEFAULT_TARGET_HORIZON)
    parser.add_argument("--stride", type=int, default=DEFAULT_STRIDE)
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE_TRAIN)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)

    # Loss args
    parser.add_argument("--loss", type=str, default=None, choices=["OffDiagonal", "FisherZHuber", "Stein", "WeightedOffDiagonal", "GMVPortfolio", "DualMatrix", "FullCovGMV", "VolQLike", "VolLogMSE", "VolRMSE", "VolMAE", "LogHuberLoss"])
    parser.add_argument("--loss_eps", type=float, default=1e-3, help="Epsilon for Stein loss regularization")
    parser.add_argument("--loss_delta", type=float, default=1.0, help="Delta for Huber loss in FisherZHuber")
    parser.add_argument("--loss_threshold", type=float, default=0.5, help="Threshold for WeightedOffDiagonal loss")
    parser.add_argument("--active_weight", type=float, default=10.0, help="Weight for active elements in WeightedOffDiagonal loss")
    parser.add_argument("--base_weight", type=float, default=1.0, help="Weight for inactive elements in WeightedOffDiagonal loss")
    parser.add_argument("--losses", type=str, nargs="+", default=["FullCovGMV", "FisherZHuber", "EigenvalueBarrier", "VolQLike", "LogHuberLoss"],
                        metavar="LOSS_NAME",
                        help="Space-separated list of loss names for multi-loss mode. "
                             "Valid: OffDiagonal FisherZHuber Stein WeightedOffDiagonal GMVPortfolio "
                             "EigenvalueBarrier FullCovGMV VolQLike VolLogMSE VolRMSE VolMAE LogHuberLoss."
                             "VolQLike/VolLogMSE/VolRMSE/VolMAE require GraphTransformerJoint (or JointAblationAverage). "
                             "Use with --loss_weights. Takes precedence over --loss.")
    parser.add_argument("--loss_weights", type=float, nargs="+", default=[50.0, 10.0, 10.0, 1.0, 5.0],
                        metavar="W",
                        help="Space-separated weights for each loss in --losses (same order). Defaults to 1.0 for each.")

    # Portfolio / combined loss args
    parser.add_argument("--recon_weight", type=float, default=1.0, help="Weight for reconstruction loss term when using --portfolio_weight > 0")
    parser.add_argument("--gmv_eps", type=float, default=1e-4, help="Tikhonov epsilon for matrix regularisation in GMVPortfolioLoss")
    parser.add_argument("--no_scale_by_n", action="store_true", default=False, help="Disable n-asset dimensional scaling in GMVPortfolioLoss")
    parser.add_argument("--eigen_barrier_tau", type=float, default=0.3,
                        help="Minimum eigenvalue threshold tau for EigenvalueBarrierLoss. "
                             "Penalises lambda_min(C_pred) < tau via relu hinge. Only used when EigenvalueBarrier is in --losses.")
    parser.add_argument("--dual_lambda_sparse", type=float, default=1e-3,
                        help="L1 sparsity weight for off-diagonal precision in DualMatrixLoss.")
    parser.add_argument("--dual_beta_consist", type=float, default=1.0,
                        help="Consistency weight (C @ P ≈ I) in DualMatrixLoss.")
    parser.add_argument("--precision_l1", type=float, default=0.0,
                        help="Lambda for PrecisionL1Loss sparsity regularizer on off-diagonal precision matrix. "
                             "Only used with --model GraphFactorTransformer. 0 = disabled.")

    # Options
    parser.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--plot", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--checkpoint_dir", type=str, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default=None,
        help="Path to pre-trained model weights to load before training.",
    )

    args = parse_cache_args(parser)
    main(args)
