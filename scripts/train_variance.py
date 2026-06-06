"""Training script for the VariancePredictor model.

Trains a per-asset volatility predictor using the same data pipeline as train.py.
Target is V (realized volatility from HY diagonal), not Y (correlation matrix).
"""

import argparse
import logging
import random
import numpy as np
import torch
import sys
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
import torch.nn as nn

import torch.nn.functional as F
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

from artic_lake.data import (
    DataProcessor,
    ArrowDataFetcher,
    create_time_split_dataloaders,
    CacheManager,
    OUTRIGHT_ASSETS,
    MIXED_ASSETS,
)
from artic_lake.models.variance_predictor import VariancePredictor
from artic_lake.training.losses import QLikeLoss, LogMSELoss, WeightedSumLoss, VolRMSELoss, VolMAELoss, LogHuberLoss
from artic_lake.config.constants import (
    DEFAULT_ARROW_PATH,
    DEFAULT_BAR_SIZE_TRAIN,
    TRAIN_START,
    TRAIN_END,
    TRAIN_TEST_START,
    TRAIN_TEST_END,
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
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def build_variance_loss_module(name: str) -> torch.nn.Module:
    if name == "QLike":
        return QLikeLoss()
    elif name == "LogMSE":
        return LogMSELoss()
    elif name == "VolRMSE":
        return VolRMSELoss()
    elif name == "VolMAE":
        return VolMAELoss()
    elif name == "LogHuber":
        return LogHuberLoss() 
    else:
        raise ValueError(f"Unknown variance loss '{name}'. Valid: QLike, LogMSE, VolRMSE, VolMAE")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, total_mse, total_samples = 0.0, 0.0, 0
    pbar = tqdm(loader, desc="Training")

    # Dead water: true vol < 1e-4 (0.01% per bar) — pure noise, mask out
    # Quiet:      1e-4 <= true vol < 1e-3 — downweight rather than mask
    DEAD_THRESHOLD = 1e-4
    QUIET_THRESHOLD = 1e-3
    QUIET_WEIGHT = 0.1

    for batch in pbar:
        X, _Y, V, _ps, _pe = batch
        X, V = X.to(device), V.to(device)

        optimizer.zero_grad()
        pred_vol = model(X)

        # Build per-element weight: 0 for dead, 0.1 for quiet, 1.0 for active
        dead_mask = (V <= DEAD_THRESHOLD).float()
        quiet_mask = ((V > DEAD_THRESHOLD) & (V <= QUIET_THRESHOLD)).float()
        active_mask = (V > QUIET_THRESHOLD).float()
        weight = active_mask + QUIET_WEIGHT * quiet_mask  # dead -> 0

        if weight.sum() == 0:
            continue

        # Neutral substitution where weight=0 so log/ratio losses stay finite
        valid = (weight > 0).float()
        safe_pred = pred_vol * valid + (1.0 - valid)
        safe_V = V * valid + (1.0 - valid)

        raw_loss = criterion(safe_pred, safe_V)
        # Rescale: criterion took mean over all elements, but only `weight` should count
        total_w = weight.sum()
        loss = raw_loss * (weight.numel() / total_w.clamp(min=1.0))

        if torch.isnan(loss) or torch.isinf(loss):
            logger.error("NaN/Inf loss detected — skipping batch.")
            continue

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
        optimizer.step()

        bs = X.size(0)
        valid_mse_sum = (((pred_vol - V) * (weight > 0).float()) ** 2).sum().item()
        n_valid = (weight > 0).float().sum().item()

        total_loss += loss.item() * n_valid
        total_mse += valid_mse_sum
        total_samples += n_valid
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    n = max(total_samples, 1)
    return total_loss / n, (total_mse / n) ** 0.5


@torch.no_grad()
def eval_epoch(model, loader, criterion, device):
    model.eval()
    total_loss, total_mse, total_samples = 0.0, 0.0, 0
    DEAD_THRESHOLD = 1e-4
    QUIET_THRESHOLD = 1e-3
    QUIET_WEIGHT = 0.1

    for batch in loader:
        X, _Y, V, _ps, _pe = batch
        X, V = X.to(device), V.to(device)
        pred_vol = model(X)

        dead_mask = (V <= DEAD_THRESHOLD).float()
        quiet_mask = ((V > DEAD_THRESHOLD) & (V <= QUIET_THRESHOLD)).float()
        active_mask = (V > QUIET_THRESHOLD).float()
        weight = active_mask + QUIET_WEIGHT * quiet_mask

        if weight.sum() == 0:
            continue

        valid = (weight > 0).float()
        safe_pred = pred_vol * valid + (1.0 - valid)
        safe_V = V * valid + (1.0 - valid)

        raw_loss = criterion(safe_pred, safe_V)
        total_w = weight.sum()
        loss = raw_loss * (weight.numel() / total_w.clamp(min=1.0))

        valid_mse_sum = (((pred_vol - V) * (weight > 0).float()) ** 2).sum().item()
        n_valid = (weight > 0).float().sum().item()

        total_loss += loss.item() * n_valid
        total_mse += valid_mse_sum
        total_samples += n_valid

    n = max(total_samples, 1)
    return total_loss / n, (total_mse / n) ** 0.5
    
def main(args):
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    # ---- Data ----------------------------------------------------------------
    fetcher = ArrowDataFetcher(data_path=args.arrow_path, max_tenors=args.n_tenors, n_levels=args.n_levels)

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
    cache_manager = CacheManager(
        cache_dir=args.cache_dir if args.cache_dir else None,
        cache_enabled=not args.no_cache,
    )

    train_loader, val_loader, test_loader = create_time_split_dataloaders(
        fetcher=fetcher,
        processor=processor,
        cache_manager=cache_manager,
        mixed_assets=mixed_assets,
        outright_assets=outright_assets,
        train_start=args.train_start,
        train_end=args.train_end,
        test_start=args.test_start,
        test_end=args.test_end,
        n_splits=1,
        fold_idx=-1,
        batch_size=args.batch_size,
    )

    # ---- Model ---------------------------------------------------------------
    # Detect n_features from first batch
    try:
        first_x, *_ = next(iter(train_loader))
        n_features = first_x.shape[-1] if first_x.dim() == 4 else 1
    except StopIteration:
        n_features = 1

    n_assets = len(available_assets)
    n_metals = args.n_metals
    n_tenors = args.n_tenors
    if n_metals * n_tenors != n_assets:
        logger.warning(
            f"n_metals ({n_metals}) * n_tenors ({n_tenors}) != n_assets ({n_assets}). "
            "Overriding to n_metals=n_assets, n_tenors=1."
        )
        n_metals = n_assets
        n_tenors = 1

    model = VariancePredictor(
        n_metals=n_metals,
        n_tenors=n_tenors,
        window_size=args.window_size,
        target_size=args.target_size,  # <--- 加上这一行
        d_model=args.d_model,
        n_features=n_features,
        device=device,
    ).to(device)

    # Resume from checkpoint if provided
    if args.checkpoint_path:
        cp = Path(args.checkpoint_path)
        if cp.exists():
            logger.info(f"Resuming from {cp}...")
            ckpt = torch.load(cp, map_location=device)
            model.load_state_dict(ckpt["model_state_dict"])
        else:
            logger.error(f"Checkpoint not found: {args.checkpoint_path}")
            sys.exit(1)

    logger.info(f"Model: {model}")

    # ---- Loss ----------------------------------------------------------------
    if args.losses is not None:
        weights = args.loss_weights if args.loss_weights is not None else [1.0] * len(args.losses)
        if len(weights) != len(args.losses):
            raise ValueError(
                f"--losses ({len(args.losses)} items) and --loss_weights ({len(weights)} items) must have the same length"
            )
        modules = [build_variance_loss_module(n) for n in args.losses]
        criterion = WeightedSumLoss(list(zip(args.losses, modules, weights)))
        loss_name = "+".join(f"{n}x{w}" for n, w in zip(args.losses, weights))
    else:
        criterion = build_variance_loss_module(args.loss)
        loss_name = args.loss
    logger.info(f"Loss: {loss_name}")

    # ---- Optimizer -----------------------------------------------------------
    optimizer = torch.optim.AdamW(   # 改 Adam -> AdamW
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    # Cosine annealing with warm restart-free schedule
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=args.lr * 0.01,
    )


    # ---- WandB ---------------------------------------------------------------
    use_wandb = args.wandb and WANDB_AVAILABLE
    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if use_wandb:
        wandb.init(
            project="artic_lake_variance",
            config={
                "model": "VariancePredictor",
                "loss": loss_name,
                "n_metals": n_metals,
                "n_tenors": n_tenors,
                "n_assets": n_assets,
                "window_size": args.window_size,
                "target_size": args.target_size,
                "stride": args.stride,
                "bar_size": args.bar_size,
                "d_model": args.d_model,
                "n_features": n_features,
                "lr": args.lr,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
            },
        )

    # ---- Training loop -------------------------------------------------------
    checkpoint_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else None
    if checkpoint_dir:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    best_loss = float("inf")
    patience_counter = 0

    for epoch in range(args.epochs):
        train_loss, train_vol_rmse = train_epoch(model, train_loader, optimizer, criterion, device)
        test_loss, test_vol_rmse = eval_epoch(model, test_loader, criterion, device)
        scheduler.step()
        logger.info(
            f"Epoch {epoch + 1}/{args.epochs} — "
            f"train: {train_loss:.6f} (vol_rmse={train_vol_rmse:.6f}), "
            f"test: {test_loss:.6f} (vol_rmse={test_vol_rmse:.6f})"
        )

        if use_wandb:
            wandb.log({
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "train_vol_rmse": train_vol_rmse,
                "test_loss": test_loss,
                "test_vol_rmse": test_vol_rmse,
            })

        if test_loss < best_loss:
            best_loss = test_loss
            patience_counter = 0
            if checkpoint_dir:
                filename = (
                    f"VariancePredictor"
                    f"_w{args.window_size}"
                    f"_t{args.target_size}"
                    f"_s{args.stride}"
                    f"_bar{args.bar_size}"
                    f"_m{n_metals}t{n_tenors}"
                    f"_{args.loss}"
                    f"_{run_timestamp}_best.pt"
                )
                save_path = checkpoint_dir / filename
                torch.save(
                    {
                        "epoch": epoch + 1,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "best_loss": best_loss,
                        "config": {
                            "epochs": args.epochs,
                            "lr": args.lr,
                            "batch_size": args.batch_size,
                            "weight_decay": args.weight_decay,
                        },
                        "model_params": {
                            "model": "VariancePredictor",
                            "n_metals": n_metals,
                            "n_tenors": n_tenors,
                            "n_assets": n_assets,
                            "window_size": args.window_size,
                            "target_size": args.target_size,
                            "stride": args.stride,
                            "bar_size": args.bar_size,
                            "d_model": args.d_model,
                            "n_features": n_features,
                            "loss": args.loss,
                            "train_start": args.train_start,
                            "train_end": args.train_end,
                            "test_start": args.test_start,
                            "test_end": args.test_end,
                        },
                    },
                    save_path,
                )
                logger.info(f"Saved best checkpoint: {save_path}")
        else:
            patience_counter += 1

        if args.patience > 0 and patience_counter >= args.patience:
            logger.info(f"Early stopping at epoch {epoch + 1}")
            break

    logger.info(f"Training complete. Best test loss: {best_loss:.6f}")
    if use_wandb:
        wandb.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train VariancePredictor")

    # Data args (mirror train.py)
    parser.add_argument("--arrow_path", type=str, default=DEFAULT_ARROW_PATH)
    parser.add_argument("--bar_size", type=str, default=DEFAULT_BAR_SIZE_TRAIN)
    parser.add_argument("--train_start", type=str, default=TRAIN_START)
    parser.add_argument("--train_end", type=str, default=TRAIN_END)
    parser.add_argument("--test_start", type=str, default=TRAIN_TEST_START)
    parser.add_argument("--test_end", type=str, default=TRAIN_TEST_END)
    parser.add_argument("--cache_dir", type=str, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--no_cache", action="store_true", default=False)

    # Model args
    parser.add_argument("--n_metals", type=int, default=DEFAULT_N_METALS)
    parser.add_argument("--n_tenors", type=int, default=DEFAULT_N_TENORS)
    parser.add_argument("--n_levels", type=int, default=10,
                        help="Number of order book levels (1=L1 only, 10=full book). "
                             "n_features = 3 + 4*(n_levels-1).")
    parser.add_argument("--window_size", type=int, default=DEFAULT_WINDOW_SIZE)
    parser.add_argument("--target_size", type=int, default=DEFAULT_TARGET_HORIZON)
    parser.add_argument("--stride", type=int, default=DEFAULT_STRIDE)
    parser.add_argument("--d_model", type=int, default=8)

    # Loss
    parser.add_argument("--loss", type=str, default=None,
                        choices=["QLike", "LogMSE", "VolRMSE", "VolMAE", "LogHuber"])
    parser.add_argument("--losses", type=str, nargs="+", default=["QLike", "LogHuber"],
                        metavar="LOSS_NAME",
                        help="Multi-loss mode: space-separated names (QLike LogMSE VolRMSE VolMAE). "
                             "Takes precedence over --loss.")
    parser.add_argument("--loss_weights", type=float, nargs="+", default=[1.0, 0.3],
                        metavar="W",
                        help="Weights for each loss in --losses (same order). Defaults to 1.0 each.")

    # Training
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE_TRAIN)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=30,
                        help="Early stopping patience (0 = disabled)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)

    # Checkpoint / logging
    parser.add_argument("--checkpoint_dir", type=str, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--checkpoint_path", type=str, default=None,
                        help="Path to existing checkpoint to resume from")
    parser.add_argument("--wandb", action="store_true", default=True)

    args = parser.parse_args()
    main(args)
