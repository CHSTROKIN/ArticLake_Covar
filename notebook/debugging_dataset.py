"""
debugging_dataset.py

Runs all diagnostic tests from debug_dataset.ipynb and saves every plot to
debug_output/ with descriptive filenames.

Usage (from the notebook/ directory):
    # Run ALL experiments (defaults to True for all)
    python debugging_dataset.py 
    
    # Disable specific experiments using explicitly named arguments
    python debugging_dataset.py --exp-liquidity-scan false --exp-market-analysis false
    
    # Override the dates to test another period
    python debugging_dataset.py --start-date "2023-01-01" --end-date "2023-02-01"
"""

import os
import sys
import logging
import random
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless rendering — no display required
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from tqdm import tqdm

# ── project root on sys.path ────────────────────────────────────────────────
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# notebook dir on path so market_analysis can be imported
notebook_dir = os.path.dirname(os.path.abspath(__file__))
if notebook_dir not in sys.path:
    sys.path.insert(0, notebook_dir)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

from artic_lake.data.cache_manager import CacheManager
from artic_lake.data import ArrowDataFetcher, DataProcessor, create_time_split_dataloaders
from artic_lake.data.constants import FEATURE_RETURN_SCALE, FEATURE_SIZE_SCALE
from artic_lake.config.constants import (
    DEFAULT_ARROW_PATH,
    DEFAULT_BAR_SIZE_BACKTEST,
    BACKTEST_TRAIN_START,
    BACKTEST_TRAIN_END,
    BACKTEST_TEST_START,
    BACKTEST_TEST_END,
    DEFAULT_N_LEVEL,
    DEFAULT_N_TENORS,
    DEFAULT_WINDOW_SIZE,
    DEFAULT_STRIDE,
    DEFAULT_BATCH_SIZE_BACKTEST,
    DEFAULT_SEED,
    DEFAULT_N_SPLITS,
    DEFAULT_TARGET_HORIZON,
    DEFAULT_OUTPUT_DIR,
)
from market_analysis import (
    build_ohlcv_bars,
    plot_bar_chart,
    plot_macd_analysis,
    plot_volatility_analysis,
    plot_rolling_correlation,
    plot_correlation_heatmap,
    plot_volatility_summary,
)

# ── paths ────────────────────────────────────────────────────────────────────
ARROW_PATH = os.path.join("..", DEFAULT_ARROW_PATH)
OUT_DIR = Path(DEFAULT_OUTPUT_DIR) / "debug_output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SYMBOL_MAP_LOCAL = {
    "AH": "Aluminum (Al)",
    "CA": "Copper (Cu)",
    "NI": "Nickel (Ni)",
    "PB": "Lead (Pb)",
    "ZS": "Zinc (Zn)",
}


# ─────────────────────────────────────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────────────────────────────────────

def set_seed(seed: int = DEFAULT_SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def normalize_features(x: torch.Tensor) -> torch.Tensor:
    # Normalization is now applied inside DataProcessor.process_data; nothing to do here.
    return x

def _save(fig, name: str):
    path = OUT_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved: %s", path)

def str2bool(v):
    """Utility to convert string representations of boolean to actual bool types for argparse."""
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected (true/false).')


# ─────────────────────────────────────────────────────────────────────────────
# Test 1 – Data Verification
# ─────────────────────────────────────────────────────────────────────────────

def verify_and_visualize_data(dataloader, asset_names):
    logger.info("[Exp: Data Verification] Running...")
    X_batch, Y_batch = None, None
    for xs, ys, *_ in dataloader:
        X_batch, Y_batch = xs, ys
        break

    if X_batch is None:
        logger.warning("Data Verification SKIPPED: DataLoader is empty.")
        return

    max_val    = torch.max(X_batch).item()
    min_val    = torch.min(X_batch).item()
    max_coords = np.unravel_index(torch.argmax(X_batch).item(), X_batch.shape)
    min_coords = np.unravel_index(torch.argmin(X_batch).item(), X_batch.shape)
    max_asset  = asset_names[max_coords[2]] if asset_names else f"asset_{max_coords[2]}"
    min_asset  = asset_names[min_coords[2]] if asset_names else f"asset_{min_coords[2]}"
    print(f"max: {max_val}  ({max_asset}),  min: {min_val}  ({min_asset})")

    X_batch = normalize_features(X_batch)
    X_np    = X_batch.numpy()
    Y_np    = Y_batch.numpy()
    batch_size, window_size, n_assets = X_np.shape[:3]

    print("=== DATA VERIFICATION ===")
    print(f"X shape : {X_np.shape}")
    print(f"Y shape : {Y_np.shape}")
    print(f"NaNs in X: {np.isnan(X_np).sum()}")
    print(f"NaNs in Y: {np.isnan(Y_np).sum()}")

    X_returns  = X_np[..., 0] if X_np.ndim == 4 else X_np
    zero_ratio = np.mean(X_returns == 0)
    print(f"Zero ratio in X returns: {zero_ratio:.2%}")

    is_identity = sum(
        1 for i in range(batch_size)
        if np.allclose(Y_np[i] - np.eye(n_assets), 0, atol=1e-5)
    )
    print(f"Identity matrices in Y: {is_identity / batch_size:.2%}")
    if is_identity / batch_size > 0.1:
        print("WARNING: High fraction of identity matrices in Y.")

    sample_idx = 0
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(22, 14))
    sns.heatmap(X_returns[sample_idx].T, cmap="RdBu", center=0, ax=ax1,
                cbar_kws={"label": "Log Return"})
    ax1.set_title(f"X: Past {window_size} Ticks Log Returns")
    ax1.set_xlabel("Time Step")
    ax1.set_ylabel("Asset Index")
    if asset_names:
        ax1.set_yticks(np.arange(n_assets) + 0.5)
        ax1.set_yticklabels(asset_names, rotation=0)

    sns.heatmap(Y_np[sample_idx], cmap="coolwarm", center=0, vmin=-1, vmax=1,
                annot=True, fmt=".2f", ax=ax2, square=True)
    ax2.set_title("Y: Target HY Correlation Matrix")
    if asset_names:
        ax2.set_xticks(np.arange(n_assets) + 1.0)
        ax2.set_xticklabels(asset_names, rotation=45, ha="right")
        ax2.set_yticks(np.arange(n_assets) + 1.0)
        ax2.set_yticklabels(asset_names, rotation=0)
    plt.tight_layout()
    _save(fig, "01_verify_data_sample.png")


# ─────────────────────────────────────────────────────────────────────────────
# Test 2 – All Features Visualization
# ─────────────────────────────────────────────────────────────────────────────

def verify_and_visualize_all_features(dataloader, asset_names):
    logger.info("[Exp: Features Visualization] Running...")
    X_batch, Y_batch = None, None
    for X, Y, *_ in dataloader:
        X_batch, Y_batch = X, Y
        break

    if X_batch is None:
        logger.warning("Features Visualization SKIPPED: DataLoader is empty.")
        return

    X_batch = normalize_features(X_batch)
    X_np    = X_batch.numpy()
    Y_np    = Y_batch.numpy()

    if X_np.ndim != 4:
        logger.warning("Features Visualization SKIPPED: expected 4-D tensor, got %s", X_np.shape)
        return

    batch_size, window_size, n_assets, n_features = X_np.shape
    sample_idx = next(
        (i for i in range(batch_size)
         if not np.allclose(Y_np[i] - np.eye(n_assets), 0, atol=1e-5)),
        0,
    )
    print(f"Visualising sample {sample_idx}  (n_features={n_features})")

    fig, axes = plt.subplots(2, 2, figsize=(22, 14))

    sns.heatmap(X_np[sample_idx, :, :, 0].T, cmap="RdBu", center=0, ax=axes[0, 0])
    axes[0, 0].set_title("X Feature 0: Past Log Returns")
    axes[0, 0].set_ylabel("Asset")
    axes[0, 0].set_yticks(np.arange(n_assets) + 0.5)
    axes[0, 0].set_yticklabels(asset_names, rotation=0)

    sns.heatmap(X_np[sample_idx, :, :, 1].T, cmap="Blues", ax=axes[0, 1])
    axes[0, 1].set_title("X Feature 1: Past Log Bid Size")
    axes[0, 1].set_yticks(np.arange(n_assets) + 0.5)
    axes[0, 1].set_yticklabels(asset_names, rotation=0)

    sns.heatmap(X_np[sample_idx, :, :, 2].T, cmap="Reds", ax=axes[1, 0])
    axes[1, 0].set_title("X Feature 2: Past Log Offer Size")
    axes[1, 0].set_yticks(np.arange(n_assets) + 0.5)
    axes[1, 0].set_yticklabels(asset_names, rotation=0)

    sns.heatmap(Y_np[sample_idx], cmap="coolwarm", center=0, vmin=-1, vmax=1,
                annot=True, fmt=".2f", ax=axes[1, 1], square=True)
    axes[1, 1].set_title("Y: Target FUTURE HY Correlation Matrix")
    axes[1, 1].set_xticks(np.arange(n_assets) + 0.5)
    axes[1, 1].set_xticklabels(asset_names, rotation=45, ha="right")
    axes[1, 1].set_yticks(np.arange(n_assets) + 0.5)
    axes[1, 1].set_yticklabels(asset_names, rotation=0)

    plt.tight_layout()
    _save(fig, "02_verify_all_features_sample.png")


# ─────────────────────────────────────────────────────────────────────────────
# Test 19 – Per-Level Features Heatmap
# ─────────────────────────────────────────────────────────────────────────────

def verify_and_visualize_level_features(dataloader, asset_names):
    logger.info("[Exp: Level Features Visualization] Running...")
    X_batch, Y_batch = None, None
    for X, Y, *_ in dataloader:
        X_batch, Y_batch = X, Y
        break

    if X_batch is None:
        logger.warning("Level Features Visualization SKIPPED: DataLoader is empty.")
        return

    X_np = X_batch.numpy()
    Y_np = Y_batch.numpy()

    if X_np.ndim != 4:
        logger.warning("Level Features Visualization SKIPPED: expected 4-D tensor, got %s", X_np.shape)
        return

    batch_size, window_size, n_assets, n_features = X_np.shape

    # n_feat = 3 + 4*(n_levels-1)  →  n_levels = (n_features - 3) // 4 + 1
    n_extra_levels = (n_features - 3) // 4
    n_levels = 1 + n_extra_levels

    sample_idx = next(
        (i for i in range(batch_size)
         if not np.allclose(Y_np[i] - np.eye(n_assets), 0, atol=1e-5)),
        0,
    )
    print(f"Visualising sample {sample_idx}  (n_features={n_features}, n_levels={n_levels})")

    # ── Level 1 (base): returns / bid size / offer size / Y ──────────────────
    fig, axes = plt.subplots(2, 2, figsize=(22, 14))
    fig.suptitle("Level 1 (Base): Returns · Bid Size · Offer Size", fontsize=13)

    sns.heatmap(X_np[sample_idx, :, :, 0].T, cmap="RdBu", center=0, ax=axes[0, 0])
    axes[0, 0].set_title("Feature 0: Mid-Price Returns")
    axes[0, 0].set_ylabel("Asset")
    axes[0, 0].set_yticks(np.arange(n_assets) + 0.5)
    axes[0, 0].set_yticklabels(asset_names, rotation=0)

    sns.heatmap(X_np[sample_idx, :, :, 1].T, cmap="Blues", ax=axes[0, 1])
    axes[0, 1].set_title("Feature 1: Best Bid Size")
    axes[0, 1].set_yticks(np.arange(n_assets) + 0.5)
    axes[0, 1].set_yticklabels(asset_names, rotation=0)

    sns.heatmap(X_np[sample_idx, :, :, 2].T, cmap="Reds", ax=axes[1, 0])
    axes[1, 0].set_title("Feature 2: Best Offer Size")
    axes[1, 0].set_yticks(np.arange(n_assets) + 0.5)
    axes[1, 0].set_yticklabels(asset_names, rotation=0)

    sns.heatmap(Y_np[sample_idx], cmap="coolwarm", center=0, vmin=-1, vmax=1,
                annot=True, fmt=".2f", ax=axes[1, 1], square=True)
    axes[1, 1].set_title("Y: Target HY Correlation Matrix")
    axes[1, 1].set_xticks(np.arange(n_assets) + 0.5)
    axes[1, 1].set_xticklabels(asset_names, rotation=45, ha="right")
    axes[1, 1].set_yticks(np.arange(n_assets) + 0.5)
    axes[1, 1].set_yticklabels(asset_names, rotation=0)

    plt.tight_layout()
    _save(fig, "19_level_01_features.png")

    # ── Additional levels k = 2 … n_levels ───────────────────────────────────
    for k in range(2, n_levels + 1):
        base_feat     = 3 + 4 * (k - 2)
        f_bid_depth   = base_feat + 0
        f_offer_depth = base_feat + 1
        f_bid_size    = base_feat + 2
        f_offer_size  = base_feat + 3

        if f_offer_size >= n_features:
            logger.warning("Level %d: expected feature index %d but n_features=%d; stopping.", k, f_offer_size, n_features)
            break

        fig, axes = plt.subplots(2, 2, figsize=(22, 14))
        fig.suptitle(f"Level {k}: Bid Depth · Offer Depth · Bid Size · Offer Size", fontsize=13)

        sns.heatmap(X_np[sample_idx, :, :, f_bid_depth].T, cmap="Blues", ax=axes[0, 0])
        axes[0, 0].set_title(f"Feature {f_bid_depth}: Bid Depth (Level {k})")
        axes[0, 0].set_ylabel("Asset")
        axes[0, 0].set_yticks(np.arange(n_assets) + 0.5)
        axes[0, 0].set_yticklabels(asset_names, rotation=0)

        sns.heatmap(X_np[sample_idx, :, :, f_offer_depth].T, cmap="Reds", ax=axes[0, 1])
        axes[0, 1].set_title(f"Feature {f_offer_depth}: Offer Depth (Level {k})")
        axes[0, 1].set_yticks(np.arange(n_assets) + 0.5)
        axes[0, 1].set_yticklabels(asset_names, rotation=0)

        sns.heatmap(X_np[sample_idx, :, :, f_bid_size].T, cmap="Greens", ax=axes[1, 0])
        axes[1, 0].set_title(f"Feature {f_bid_size}: Bid Size (Level {k})")
        axes[1, 0].set_yticks(np.arange(n_assets) + 0.5)
        axes[1, 0].set_yticklabels(asset_names, rotation=0)

        sns.heatmap(X_np[sample_idx, :, :, f_offer_size].T, cmap="Oranges", ax=axes[1, 1])
        axes[1, 1].set_title(f"Feature {f_offer_size}: Offer Size (Level {k})")
        axes[1, 1].set_yticks(np.arange(n_assets) + 0.5)
        axes[1, 1].set_yticklabels(asset_names, rotation=0)

        plt.tight_layout()
        _save(fig, f"19_level_{k:02d}_features.png")


# ─────────────────────────────────────────────────────────────────────────────
# Test 3 – Matrix Diagnostics
# ─────────────────────────────────────────────────────────────────────────────

def analyze_matrix_activity(hy_matrices, threshold: float = 0.15):
    if hy_matrices is None or len(hy_matrices) == 0:
        return

    n_assets = hy_matrices.shape[1]
    mask     = ~np.eye(n_assets, dtype=bool)
    max_activities = np.array([
        np.max(np.abs(mat[mask])) if np.any(mask) else 0
        for mat in hy_matrices
    ])

    active_count   = int(np.sum(max_activities > threshold))
    total_count    = len(max_activities)
    active_ratio   = active_count / total_count
    inactive_ratio = 1 - active_ratio

    logger.info("Activity: %d/%d (%.2f%%) windows active (max corr > %.2f)",
                active_count, total_count, active_ratio * 100, threshold)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    axes[0].pie([active_ratio, inactive_ratio],
                labels=["Active (Strong Corr)", "Inactive (Identity-like)"],
                autopct="%1.1f%%", colors=["#ff9999", "#66b3ff"], startangle=90)
    axes[0].set_title(f"Active vs Inactive Windows\n(Threshold: Max Corr > {threshold})")

    sns.histplot(max_activities, bins=50, ax=axes[1], color="purple", kde=True)
    axes[1].axvline(threshold, color="red", linestyle="--", label=f"Threshold ({threshold})")
    axes[1].set_title("Distribution of Max Off-Diagonal Correlation")
    axes[1].set_xlabel("Max Absolute Correlation")
    axes[1].legend()

    axes[2].plot(max_activities, color="teal", alpha=0.7, linewidth=1)
    axes[2].axhline(threshold, color="red", linestyle="--", label="Threshold")
    axes[2].set_title("Maximum Correlation Over Time")
    axes[2].set_xlabel("Time Step")
    axes[2].set_ylabel("Max Correlation")
    axes[2].legend()

    plt.tight_layout()
    _save(fig, "03a_matrix_activity_analysis.png")

def analyze_target_matrices(dataloader, asset_names=None, max_batches: int = 100):
    logger.info("[Exp: Matrix Diagnostics] Running...")
    Y_list = []
    for batch in tqdm(dataloader, desc="Collecting Y matrices"):
        Y_list.append(batch[1].numpy())
        if len(Y_list) >= max_batches:
            break

    if not Y_list:
        logger.warning("Matrix Diagnostics SKIPPED: DataLoader is empty.")
        return

    Y_all = np.concatenate(Y_list, axis=0)
    n_samples, n_assets, _ = Y_all.shape
    analyze_matrix_activity(Y_all)
    print(f"Collected {n_samples} target matrices  ({n_assets}×{n_assets})")

    Y_T         = np.transpose(Y_all, (0, 2, 1))
    sym_errors  = np.max(np.abs(Y_all - Y_T), axis=(1, 2))
    diagonals   = np.diagonal(Y_all, axis1=1, axis2=2)
    diag_errors = np.max(np.abs(diagonals - 1.0), axis=1)
    out_of_bounds = int(np.sum((Y_all > 1.01) | (Y_all < -1.01)))

    Y_sym        = (Y_all + Y_T) / 2.0
    evals, _     = np.linalg.eigh(Y_sym)
    lambda_min   = evals[:, 0]
    lambda_max   = evals[:, -1]
    tol          = 1e-5
    psd_ratio    = float(np.mean(lambda_min >= -tol))
    pd_ratio     = float(np.mean(lambda_min >  tol))
    cond_numbers = np.where(lambda_min > tol, lambda_max / lambda_min, np.inf)
    valid_cond   = cond_numbers[cond_numbers != np.inf]

    print("=== Target Y Diagnostics ===")
    print(f"Max symmetry error  : {np.max(sym_errors):.2e}")
    print(f"Max diagonal error  : {np.max(diag_errors):.2e}")
    print(f"Out-of-bounds values: {out_of_bounds}")
    print(f"PSD ratio           : {psd_ratio:.2%}")
    print(f"PD  ratio           : {pd_ratio:.2%}")
    print(f"Global λ_min        : {float(np.min(lambda_min)):.4f}")
    if len(valid_cond) > 0:
        print(f"Mean condition number (PD): {float(np.mean(valid_cond)):.2f}")
        print(f"Max  condition number (PD): {float(np.max(valid_cond)):.2f}")
        print(f"Ill-conditioned (>1000)   : {float(np.mean(valid_cond > 1000)):.2%}")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    sns.histplot(lambda_min, bins=50, ax=axes[0], color="skyblue", kde=True)
    axes[0].axvline(0, color="red", linestyle="--", label="Zero")
    axes[0].set_title(r"Distribution of $\lambda_{min}$")
    axes[0].set_xlabel("Minimum Eigenvalue")
    axes[0].legend()

    if len(valid_cond) > 0:
        sns.histplot(np.log10(valid_cond), bins=50, ax=axes[1], color="salmon", kde=True)
        axes[1].set_title("Condition Number Distribution (PD only)")
        axes[1].set_xlabel(r"$\log_{10}(\kappa)$")
    else:
        axes[1].text(0.5, 0.5, "No PD matrices", ha="center", va="center")
        axes[1].set_title("Condition Number")

    mask_upper = np.triu(np.ones((n_assets, n_assets)), k=1).astype(bool)
    off_diags  = Y_all[:, mask_upper].flatten()
    sns.histplot(off_diags, bins=50, ax=axes[2], color="lightgreen", kde=True)
    axes[2].set_title("Off-diagonal Elements Distribution")
    axes[2].set_xlabel("Correlation Value")

    plt.tight_layout()
    _save(fig, "03b_target_matrix_diagnostics.png")


# ─────────────────────────────────────────────────────────────────────────────
# Test 4 – Feature Inspection
# ─────────────────────────────────────────────────────────────────────────────

def inspect_features(dataloader, asset_names):
    logger.info("[Exp: Feature Inspection] Running...")
    for batch in dataloader:
        X_np = batch[0].numpy()
        print(f"X shape : {X_np.shape}")
        print(f"X dtype : {X_np.dtype}")

        returns = X_np[0, :, :, 0]
        print("\n=== Feature 0 (returns) ===")
        print(f"min: {returns.min():.6e}  max: {returns.max():.6e}")
        print(f"mean: {returns.mean():.6e}  std: {returns.std():.6e}")
        print(f"non-zero: {np.count_nonzero(returns)}/{returns.size}")
        print(f"NaN:      {int(np.isnan(returns).sum())}")

        bid = X_np[0, :, :, 1]
        print(f"\n=== Feature 1 (bid size) ===")
        print(f"min: {bid.min():.4f}  max: {bid.max():.4f}  mean: {bid.mean():.4f}")

        print("\n=== Returns sparsity per asset ===")
        for i, asset in enumerate(asset_names):
            nz  = np.count_nonzero(returns[:, i])
            pct = 100.0 * nz / returns.shape[0]
            print(f"  {asset:<36}: {nz:6d}/{returns.shape[0]} non-zero ({pct:.2f}%)")

        p99 = np.percentile(np.abs(returns), 99)
        fig, ax = plt.subplots(figsize=(14, 6))
        sns.heatmap(returns.T, cmap="RdBu", center=0, vmin=-p99, vmax=p99, ax=ax)
        ax.set_title("Feature 0: Log Returns Heatmap (clipped at P99)")
        ax.set_xlabel("Time Step")
        ax.set_ylabel("Asset")
        if asset_names:
            ax.set_yticks(np.arange(len(asset_names)) + 0.5)
            ax.set_yticklabels(asset_names, rotation=0)
        plt.tight_layout()
        _save(fig, "04_feature_inspection_returns_heatmap.png")
        break


# ─────────────────────────────────────────────────────────────────────────────
# Test 5 – Returns and Prices
# ─────────────────────────────────────────────────────────────────────────────

def plot_returns_and_prices(
    fetcher,
    processor,
    available_assets: list,
    start_date: str,
    end_date:   str,
    starting_price: float = 100.0,
):
    logger.info("[Exp: Returns and Prices] Running for %s → %s", start_date, end_date)
    price_frames = []
    for raw_chunk in fetcher.iter_raw_data(start_date=start_date, end_date=end_date):
        price_df, _ = processor._raw_to_bars_and_ticks(raw_chunk, available_assets)
        if not price_df.empty:
            price_frames.append(price_df)

    if not price_frames:
        logger.warning("Returns and Prices SKIPPED: no data for %s – %s", start_date, end_date)
        return

    combined   = pd.concat(price_frames)
    combined   = combined[~combined.index.duplicated(keep="last")].sort_index()
    filled     = processor.clean_data(combined, available_assets)
    log_ret_df = processor.compute_price_diffs(filled)

    if isinstance(log_ret_df.columns, pd.MultiIndex):
        all_returns = log_ret_df["mid_price"][available_assets]
    else:
        all_returns = log_ret_df[available_assets]

    n_bars          = len(all_returns)
    t               = np.arange(n_bars)
    outright_assets = [a for a in available_assets if "-" not in a]
    spread_assets   = [a for a in available_assets if "-"     in a]

    def _plot_group(assets, is_spread):
        if not assets:
            return
        rets = all_returns[assets].values
        if is_spread:
            prices   = starting_price + np.cumsum(rets, axis=0)
            ylabel_r = "Arithmetic % Change"
            ylabel_p = "Spread Level"
            title_r  = f"Spread Arithmetic Returns  [{start_date}  →  {end_date}]  ({n_bars} bars)"
            title_p  = f"Reconstructed Spread Level  (base = {starting_price})"
            fname    = "05b_returns_spreads.png"
        else:
            prices   = starting_price * np.exp(np.cumsum(rets, axis=0))
            ylabel_r = "Log Return"
            ylabel_p = "Price"
            title_r  = f"Outright Log Returns  [{start_date}  →  {end_date}]  ({n_bars} bars)"
            title_p  = f"Reconstructed Mid Price  (start = {starting_price})"
            fname    = "05a_returns_outrights.png"

        fig, axes = plt.subplots(2, 1, figsize=(18, 10), sharex=True)
        for j, asset in enumerate(assets):
            axes[0].plot(t, rets[:, j], label=asset, linewidth=0.7, alpha=0.85)
        axes[0].axhline(0, color="black", linewidth=0.6, linestyle="--")
        axes[0].set_title(title_r)
        axes[0].set_ylabel(ylabel_r)
        axes[0].legend(loc="upper right", fontsize=7, ncol=3)
        axes[0].grid(True, alpha=0.25)

        for j, asset in enumerate(assets):
            axes[1].plot(t, prices[:, j], label=asset, linewidth=0.7, alpha=0.85)
        axes[1].set_title(title_p)
        axes[1].set_xlabel("Bar Index")
        axes[1].set_ylabel(ylabel_p)
        axes[1].legend(loc="upper right", fontsize=7, ncol=3)
        axes[1].grid(True, alpha=0.25)

        plt.tight_layout()
        _save(fig, fname)

    _plot_group(outright_assets, is_spread=False)
    _plot_group(spread_assets,   is_spread=True)


# ─────────────────────────────────────────────────────────────────────────────
# Test 6 – Returns with Time Mapping
# ─────────────────────────────────────────────────────────────────────────────

def plot_returns_and_prices_with_time(
    fetcher,
    processor,
    available_assets,
    start_date: str,
    end_date:   str,
    starting_price: float = 100.0,
):
    logger.info("[Exp: Returns with Time] Running for %s → %s", start_date, end_date)
    price_frames = []
    for raw_chunk in fetcher.iter_raw_data(start_date=start_date, end_date=end_date):
        price_df, _ = processor._raw_to_bars_and_ticks(raw_chunk, available_assets)
        if not price_df.empty:
            price_frames.append(price_df)

    if not price_frames:
        logger.warning("Returns with Time SKIPPED: no data for %s – %s", start_date, end_date)
        return

    combined = pd.concat(price_frames)
    combined = combined[~combined.index.duplicated(keep="last")].sort_index()
    filled     = processor.clean_data(combined, available_assets)
    log_ret_df = processor.compute_price_diffs(filled)

    if isinstance(log_ret_df.columns, pd.MultiIndex):
        all_returns = log_ret_df["mid_price"][available_assets]
    else:
        all_returns = log_ret_df[available_assets]

    times           = all_returns.index
    outright_assets = [a for a in available_assets if "-" not in a]
    spread_assets   = [a for a in available_assets if "-"     in a]

    def _plot_group(assets, is_spread):
        if not assets:
            return
        rets = all_returns[assets]
        if is_spread:
            prices   = starting_price + rets.cumsum()
            ylabel_r = "Arithmetic % Change"
            ylabel_p = "Spread Level"
            title_r  = f"Spread Arithmetic Returns  [{start_date}  →  {end_date}]"
            title_p  = f"Reconstructed Spread Level  (base = {starting_price})"
            fname    = "06b_returns_spreads_time.png"
        else:
            prices   = starting_price * np.exp(rets.cumsum())
            ylabel_r = "Log Return"
            ylabel_p = "Price (relative)"
            title_r  = f"Outright Log Returns  [{start_date}  →  {end_date}]"
            title_p  = f"Reconstructed Mid Price  (start = {starting_price})"
            fname    = "06a_returns_outrights_time.png"

        fig, axes = plt.subplots(2, 1, figsize=(18, 10), sharex=True)
        for asset in assets:
            axes[0].plot(times, rets[asset], label=asset, linewidth=0.7, alpha=0.85)
        axes[0].axhline(0, color="black", linewidth=0.6, linestyle="--")
        axes[0].set_title(title_r)
        axes[0].set_ylabel(ylabel_r)
        axes[0].legend(loc="upper right", fontsize=7, ncol=3)
        axes[0].grid(True, alpha=0.25)
        axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))

        for asset in assets:
            axes[1].plot(times, prices[asset], label=asset, linewidth=0.7, alpha=0.85)
        axes[1].set_title(title_p)
        axes[1].set_xlabel("Time")
        axes[1].set_ylabel(ylabel_p)
        axes[1].legend(loc="upper right", fontsize=7, ncol=3)
        axes[1].grid(True, alpha=0.25)
        axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))

        fig.autofmt_xdate(rotation=30)
        plt.tight_layout()
        _save(fig, fname)

    _plot_group(outright_assets, is_spread=False)
    _plot_group(spread_assets,   is_spread=True)


# ─────────────────────────────────────────────────────────────────────────────
# Test 7 – Mid Price (Outrights vs Spreads)
# ─────────────────────────────────────────────────────────────────────────────

def plot_mid_price(
    start_date:     str,
    end_date:       str,
    assets                = None,
    bar_size:       str   = DEFAULT_BAR_SIZE_BACKTEST,
    fill_method:    str   = "ffill",
    starting_price: float = 100.0,
    arrow_path:     str   = ARROW_PATH,
    max_tenors:     int   = DEFAULT_N_TENORS,
):
    logger.info("[Exp: Mid Price Diagnostics] Running for %s → %s", start_date, end_date)
    _fetcher   = ArrowDataFetcher(data_path=arrow_path, max_tenors=max_tenors)
    _processor = DataProcessor(bar_size=bar_size, fill_method=fill_method,
                               window_size=1, stride=1, target_horizon=1)

    all_assets = _fetcher.peek_curated_assets()
    selected = [a for a in (assets or all_assets) if a in all_assets]
    if not selected:
        logger.warning("Mid Price Diagnostics SKIPPED: no valid assets.")
        return

    outright_assets = [a for a in selected if "-" not in a]
    spread_assets   = [a for a in selected if "-"     in a]

    price_frames = []
    for raw_chunk in _fetcher.iter_raw_data(start_date=start_date, end_date=end_date):
        price_df, _ = _processor._raw_to_bars_and_ticks(raw_chunk, selected)
        if price_df.empty:
            continue
        price_frames.append(price_df)

    if not price_frames:
        logger.warning("Mid Price Diagnostics SKIPPED: no bar data.")
        return

    combined = pd.concat(price_frames)
    combined = combined[~combined.index.duplicated(keep="last")].sort_index()
    filled   = _processor.clean_data(combined, selected)
    ret_df   = _processor.compute_price_diffs(filled)

    returns = (ret_df["mid_price"][selected]
               if isinstance(ret_df.columns, pd.MultiIndex)
               else ret_df[selected])
    times   = returns.index

    prices = pd.DataFrame(index=times, columns=selected, dtype=float)
    for asset in outright_assets:
        prices[asset] = starting_price * np.exp(returns[asset].cumsum())
    for asset in spread_assets:
        prices[asset] = starting_price + returns[asset].cumsum()

    span_hours = (times[-1] - times[0]).total_seconds() / 3600 if len(times) > 1 else 1
    fmt = "%H:%M:%S" if span_hours < 4 else "%m-%d %H:%M" if span_hours < 48 else "%Y-%m-%d"

    def _plot_group(assets, is_spread):
        if not assets:
            return
        n       = len(assets)
        colours = plt.cm.tab20.colors if n <= 20 else None
        rets    = returns[assets]
        if is_spread:
            prc      = starting_price + rets.cumsum()
            ylabel_r = "Arithmetic % Change"
            ylabel_p = f"Spread Level  (base = {starting_price})"
            fname    = "07b_mid_price_spreads.png"
            kind_tag = "Spreads"
        else:
            prc      = starting_price * np.exp(rets.cumsum())
            ylabel_r = "Log Return"
            ylabel_p = f"Reconstructed Price  (start = {starting_price})"
            fname    = "07a_mid_price_outrights.png"
            kind_tag = "Outrights"

        fig, axes = plt.subplots(2, 1, figsize=(18, 10), sharex=True)
        fig.suptitle(
            f"Bar size: {bar_size}   |   {start_date}  →  {end_date}"
            f"   |   {len(combined)} bars   |   {n} {kind_tag}",
            fontsize=11,
        )
        for i, asset in enumerate(assets):
            kw = dict(label=asset, linewidth=0.7, alpha=0.85)
            if colours:
                kw["color"] = colours[i % len(colours)]
            axes[0].plot(times, rets[asset], **kw)
        axes[0].axhline(0, color="black", linewidth=0.6, linestyle="--")
        axes[0].set_ylabel(ylabel_r)
        axes[0].legend(loc="upper right", fontsize=7, ncol=max(1, n // 6))
        axes[0].grid(True, alpha=0.25)

        for i, asset in enumerate(assets):
            kw = dict(label=asset, linewidth=0.8, alpha=0.85)
            if colours:
                kw["color"] = colours[i % len(colours)]
            axes[1].plot(times, prc[asset], **kw)
        axes[1].set_ylabel(ylabel_p)
        axes[1].set_xlabel("Time")
        axes[1].legend(loc="upper right", fontsize=7, ncol=max(1, n // 6))
        axes[1].grid(True, alpha=0.25)

        for ax in axes:
            ax.xaxis.set_major_formatter(mdates.DateFormatter(fmt))
        fig.autofmt_xdate(rotation=30)
        plt.tight_layout()
        _save(fig, fname)

    _plot_group(outright_assets, is_spread=False)
    _plot_group(spread_assets,   is_spread=True)


# ─────────────────────────────────────────────────────────────────────────────
# Test 8 – Price Data Diagnosis
# ─────────────────────────────────────────────────────────────────────────────

def diagnose_price_data(
    start_date:              str,
    end_date:                str,
    assets                         = None,
    bar_size:                str   = DEFAULT_BAR_SIZE_BACKTEST,
    outright_spike_thresh:   float = 0.05,
    spread_spike_thresh:     float = 0.10,
    arrow_path:              str   = ARROW_PATH,
    max_tenors:              int   = DEFAULT_N_TENORS,
):
    logger.info("[Exp: Price Data Diagnosis] Running for %s → %s", start_date, end_date)
    _fetcher   = ArrowDataFetcher(data_path=arrow_path, max_tenors=max_tenors)
    _processor = DataProcessor(bar_size=bar_size, fill_method="ffill",
                               window_size=1, stride=1, target_horizon=1)
    selected = assets or _fetcher.peek_curated_assets()

    frames = []
    for raw_chunk in _fetcher.iter_raw_data(start_date=start_date, end_date=end_date):
        pdf, _ = _processor._raw_to_bars_and_ticks(raw_chunk, selected)
        if pdf.empty:
            continue
        frames.append(pdf)

    if not frames:
        logger.warning("Price Data Diagnosis SKIPPED: no data.")
        return

    combined = pd.concat(frames)
    combined = combined[~combined.index.duplicated(keep="last")].sort_index()
    filled   = _processor.clean_data(combined, selected)

    mid     = (filled["mid_price"][selected]
               if isinstance(filled.columns, pd.MultiIndex)
               else filled[selected])
    ret_df  = _processor.compute_price_diffs(filled)
    returns = (ret_df["mid_price"][selected]
               if isinstance(ret_df.columns, pd.MultiIndex)
               else ret_df[selected])
    time_gaps = mid.index.to_series().diff().dt.total_seconds().fillna(0)

    print("=" * 75 + "\nRAW MID-PRICE STATISTICS\n" + "=" * 75)
    print(f"{'Asset':<36} {'type':>6} {'min':>10} {'median':>10} {'max':>10} {'% NaN':>8}")
    print("-" * 75)
    for asset in selected:
        col  = mid[asset]
        kind = " [S]" if "-" in asset else " [O]"
        pct  = col.isna().mean() * 100
        print(f"{asset:<36} {kind:>6} {col.min():>10.2f} {col.median():>10.2f}"
              f" {col.max():>10.2f} {pct:>7.1f}%")

    outright_assets_sel = [a for a in selected if "-" not in a]
    spread_assets_sel   = [a for a in selected if "-"     in a]

    def _print_spikes(assets, thresh, kind_label):
        if not assets:
            return
        print(f"\n{'='*75}\nRETURN SPIKES  |ret| > {thresh}  [{kind_label}]\n{'='*75}")
        for asset in assets:
            is_spread = "-" in asset
            spikes    = returns[asset][returns[asset].abs() > thresh]
            if spikes.empty:
                print(f"  {asset:<36}  — no spikes")
                continue
            print(f"\n  {asset}  ({len(spikes)} spikes)")
            for ts, r in spikes.items():
                loc      = mid.index.get_loc(ts)
                p_after  = mid[asset].iloc[loc]
                p_before = mid[asset].iloc[loc - 1] if loc > 0 else float("nan")
                gap      = time_gaps.iloc[loc]
                marker   = " ← HUGE GAP" if gap > 3600 else ""
                print(f"  {str(ts):<24} {r:>10.4f}  {p_before:>14.2f}"
                      f"  {p_after:>14.2f}  {gap:>10.0f}s{marker}")

    _print_spikes(outright_assets_sel, outright_spike_thresh, "Outrights — Log Return")
    _print_spikes(spread_assets_sel,   spread_spike_thresh,   "Spreads — Arithmetic % Change")

    print(f"\n{'='*75}\nTIME GAP DISTRIBUTION (seconds)\n{'='*75}")
    for pct in [50, 90, 95, 99, 100]:
        print(f"  p{pct:>3}: {np.percentile(time_gaps[1:], pct):>8.0f}s")
    large_gaps = time_gaps[time_gaps > 3600]
    print(f"  Gaps > 1h: {len(large_gaps)}")

    def _plot_group(assets, thresh, is_spread):
        if not assets:
            return
        colours  = plt.cm.tab10.colors
        kind_tag = "Spreads — Arithmetic % Change" if is_spread else "Outrights — Log Return"
        fname    = "08b_price_diagnosis_spreads.png" if is_spread else "08a_price_diagnosis_outrights.png"

        fig, axes = plt.subplots(3, 1, figsize=(18, 12), sharex=True)
        for i, asset in enumerate(assets):
            c = colours[i % 10]
            axes[0].plot(mid.index,     mid[asset],     label=asset, lw=0.7, alpha=0.9, color=c)
            axes[1].plot(returns.index, returns[asset], label=asset, lw=0.6, alpha=0.8, color=c)
        axes[2].plot(time_gaps.index, time_gaps / 60, lw=0.5, alpha=0.5, color="grey")

        axes[0].set_title(f"Actual Mid-Price — {kind_tag}")
        axes[0].set_ylabel("Mid Price")
        axes[0].legend(fontsize=7, ncol=3)
        axes[0].grid(True, alpha=0.2)

        axes[1].axhline(0,       color="black", lw=0.6, ls="--")
        axes[1].axhline( thresh, color="red",   lw=0.8, ls=":", label=f"±{thresh}")
        axes[1].axhline(-thresh, color="red",   lw=0.8, ls=":")
        ylabel_r = "Arithmetic % Change" if is_spread else "Log Return"
        axes[1].set_title(f"Returns ({ylabel_r})")
        axes[1].set_ylabel(ylabel_r)
        axes[1].legend(fontsize=7)
        axes[1].grid(True, alpha=0.2)

        axes[2].set_title("Time Gap Between Consecutive Bars (minutes)")
        axes[2].set_ylabel("Gap (min)")
        axes[2].set_xlabel("Time")
        axes[2].grid(True, alpha=0.2)

        fig.autofmt_xdate(rotation=30)
        plt.tight_layout()
        _save(fig, fname)

    _plot_group(outright_assets_sel, outright_spike_thresh, is_spread=False)
    _plot_group(spread_assets_sel,   spread_spike_thresh,   is_spread=True)


# ─────────────────────────────────────────────────────────────────────────────
# Test 9 – Liquidity Scan
# ─────────────────────────────────────────────────────────────────────────────

def analyze_liquidity(
    start_date: str,
    end_date:   str,
    arrow_path: str = ARROW_PATH,
):
    logger.info("[Exp: Liquidity Scan] Running for %s → %s", start_date, end_date)
    print(f"Scanning raw data {start_date} → {end_date} ...")

    _fetcher = ArrowDataFetcher(data_path=arrow_path, max_tenors=10)
    stats: dict = {}

    for raw_chunk in _fetcher.iter_raw_data(start_date=start_date, end_date=end_date):
        if raw_chunk.empty:
            continue
        mask = raw_chunk["symbol"].isin(SYMBOL_MAP_LOCAL)
        df   = raw_chunk[mask].copy()
        if df.empty:
            continue
        df["asset_name"] = [
            SYMBOL_MAP_LOCAL[s] + "_" + str(c)
            for s, c in zip(df["symbol"], df["contract"])
        ]
        chunk_stats = df.groupby("asset_name").agg(
            tick_count     = ("time", "count"),
            total_bid_size = ("bestBidSize", "sum"),
            total_ask_size = ("bestOfferSize", "sum"),
            unique_seconds = ("time", lambda x: x.dt.floor("1s").nunique()),
        )
        for asset, row in chunk_stats.iterrows():
            if asset not in stats:
                stats[asset] = dict(tick_count=0, total_bid_size=0,
                                    total_ask_size=0, unique_seconds=0)
            for k in stats[asset]:
                stats[asset][k] += row[k]

    if not stats:
        logger.warning("Liquidity Scan SKIPPED: no matching data found.")
        return

    res_df = pd.DataFrame.from_dict(stats, orient="index")
    res_df["is_spread"]      = res_df.index.str.contains("-")
    res_df["avg_quote_size"] = (
        (res_df["total_bid_size"] + res_df["total_ask_size"])
        / (res_df["tick_count"] * 2)
    )
    res_df = res_df.sort_values("tick_count", ascending=False)

    print("\n" + "=" * 50 + "\nTop 15 assets by tick count\n" + "=" * 50)
    print(res_df[["is_spread", "tick_count", "unique_seconds", "avg_quote_size"]]
          .head(15).to_string(float_format="%.2f"))

    print("\n" + "=" * 50 + "\nSpread vs Outright macro comparison\n" + "=" * 50)
    summary = res_df.groupby("is_spread").agg(
        asset_count         = ("tick_count", "count"),
        total_ticks         = ("tick_count", "sum"),
        avg_ticks_per_asset = ("tick_count", "mean"),
    )
    summary.index = summary.index.map({True: "Spread (has '-')", False: "Outright (no '-')"})
    print(summary.to_string(float_format="%.0f"))


# ─────────────────────────────────────────────────────────────────────────────
# Test 10 – Liquidity Timeline Heatmap
# ─────────────────────────────────────────────────────────────────────────────

def analyze_liquidity_timeline(
    start_date:        str,
    end_date:          str,
    arrow_path:        str = ARROW_PATH,
    freq:              str = "1h",
    min_ticks_per_bin: int = 10,
):
    logger.info("[Exp: Liquidity Timeline] Running for %s → %s (freq=%s)",
                start_date, end_date, freq)
    print(f"Scanning liquidity timeline {start_date} → {end_date}  (freq={freq}) ...")

    _fetcher    = ArrowDataFetcher(data_path=arrow_path, max_tenors=10)
    binned_data = []

    for raw_chunk in _fetcher.iter_raw_data(start_date=start_date, end_date=end_date):
        if raw_chunk.empty:
            continue
        mask = raw_chunk["symbol"].isin(SYMBOL_MAP_LOCAL)
        df   = raw_chunk[mask].copy()
        if df.empty:
            continue
        df["asset_name"] = [
            SYMBOL_MAP_LOCAL[s] + "_" + str(c)
            for s, c in zip(df["symbol"], df["contract"])
        ]
        df["time_bin"]   = df["time"].dt.floor(freq)
        chunk_binned     = (df.groupby(["asset_name", "time_bin"])
                             .size()
                             .reset_index(name="tick_count"))
        binned_data.append(chunk_binned)

    if not binned_data:
        logger.warning("Liquidity Timeline SKIPPED: no data found.")
        return

    full_df = (pd.concat(binned_data)
               .groupby(["asset_name", "time_bin"])["tick_count"]
               .sum()
               .reset_index())
    outright_df = full_df[~full_df["asset_name"].str.contains("-")].copy()

    if outright_df.empty:
        logger.warning("Liquidity Timeline: no outright contracts found.")
        return

    active_periods = outright_df[outright_df["tick_count"] >= min_ticks_per_bin]
    print("\n" + "=" * 70 + "\nOutright contract active windows\n" + "=" * 70)
    if active_periods.empty:
        print(f"No contract meets {min_ticks_per_bin} ticks per {freq}.")
    else:
        for asset, group in active_periods.groupby("asset_name"):
            print(f"  {asset:<20}  {group['time_bin'].min()}  →  {group['time_bin'].max()}"
                  f"  ({group['tick_count'].sum()} ticks)")

    pivot_df = (outright_df
                .pivot(index="asset_name", columns="time_bin", values="tick_count")
                .fillna(0))
    pivot_df = pivot_df[pivot_df.sum(axis=1) > min_ticks_per_bin]

    if pivot_df.empty:
        logger.warning("Liquidity Timeline: pivot is empty after filtering.")
        return

    fig, ax = plt.subplots(figsize=(15, max(4, len(pivot_df) * 0.5)))
    cax = ax.pcolormesh(pivot_df.columns, pivot_df.index,
                        np.log1p(pivot_df.values), cmap="YlOrRd", shading="auto")
    ax.set_title(f"Liquidity Heatmap — Outright Contracts (Log Scale, freq={freq})", fontsize=14)
    ax.set_xlabel("Time")
    ax.set_ylabel("Asset Name")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    fig.autofmt_xdate(rotation=45)
    fig.colorbar(cax, ax=ax, label="Log(Tick Count + 1)")
    plt.tight_layout()
    _save(fig, "10_liquidity_timeline_heatmap.png")


# ─────────────────────────────────────────────────────────────────────────────
# Test 17 – X Return Value Distributions
# ─────────────────────────────────────────────────────────────────────────────

def plot_x_return_distributions(
    dataloader,
    asset_names: list,
    max_batches: int = 50,
):
    try:
        from scipy.stats import norm, gaussian_kde
        from scipy.stats import kurtosis as scipy_kurt, skew as scipy_skew
        has_scipy = True
    except ImportError:
        logger.warning("scipy not found; KDE and fitted normal will be skipped.")
        has_scipy = False

    from matplotlib.gridspec import GridSpec

    logger.info("[Exp: X Return Distributions] Running (max_batches=%d) ...", max_batches)

    raw: dict = {a: [] for a in asset_names}
    collected = 0
    for batch in dataloader:
        X_np = batch[0].numpy()
        rets = X_np[..., 0] if X_np.ndim == 4 else X_np
        for i, asset in enumerate(asset_names):
            raw[asset].append(rets[:, :, i].ravel())
        collected += 1
        if collected >= max_batches:
            break

    if collected == 0:
        logger.warning("X Return Distributions SKIPPED: DataLoader is empty.")
        return

    arrays = {a: np.concatenate(raw[a]) for a in asset_names}

    outright_assets = [a for a in asset_names if "-" not in a]
    spread_assets   = [a for a in asset_names if "-"     in a]

    n_o = max(len(outright_assets), 1)
    n_s = max(len(spread_assets),   1)
    o_colors = plt.cm.Blues(np.linspace(0.5, 0.85, n_o))
    s_colors = plt.cm.Oranges(np.linspace(0.5, 0.85, n_s))
    color_map = {a: o_colors[i] for i, a in enumerate(outright_assets)}
    color_map.update({a: s_colors[i] for i, a in enumerate(spread_assets)})

    n_assets    = len(asset_names)
    n_cols      = 4
    n_rows_grid = (n_assets + n_cols - 1) // n_cols
    MAX_KDE_PTS = 100_000
    rng = np.random.default_rng(42)

    fig = plt.figure(figsize=(5 * n_cols, 4 * n_rows_grid + 4))
    gs  = GridSpec(n_rows_grid + 1, n_cols, figure=fig, hspace=0.6, wspace=0.4)

    for idx, asset in enumerate(asset_names):
        row, col  = divmod(idx, n_cols)
        ax        = fig.add_subplot(gs[row, col])
        vals      = arrays[asset]
        is_spread = "-" in asset
        color     = color_map[asset]
        xlabel    = "Arith. % Change" if is_spread else "Log Return"

        p1, p99  = np.percentile(vals, 1), np.percentile(vals, 99)
        display  = vals[(vals >= p1) & (vals <= p99)]

        ax.hist(display, bins=80, density=True, alpha=0.35, color=color)

        if has_scipy and len(display) > 10 and np.std(display) > 1e-12:
            kde_in = display if len(display) <= MAX_KDE_PTS else rng.choice(display, MAX_KDE_PTS, replace=False)
            kde    = gaussian_kde(kde_in)
            x_g    = np.linspace(p1, p99, 300)
            ax.plot(x_g, kde(x_g), color=color, linewidth=1.5, label="KDE")
            mu, sigma = np.mean(vals), np.std(vals)
            ax.plot(x_g, norm.pdf(x_g, mu, sigma), "k--", linewidth=0.9, alpha=0.6, label="N(μ,σ)")
            stats_txt = (f"μ={mu:.2e}\nσ={sigma:.2e}\n"
                         f"skew={float(scipy_skew(vals)):.2f}\n"
                         f"kurt={float(scipy_kurt(vals)):.1f}")
            ax.text(0.97, 0.97, stats_txt, transform=ax.transAxes,
                    fontsize=6.5, va="top", ha="right",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.75))

        ax.axvline(0, color="grey", linewidth=0.7, linestyle=":")
        ax.set_title(f"{asset}  {'[S]' if is_spread else '[O]'}", fontsize=8, pad=3)
        ax.set_xlabel(xlabel, fontsize=7)
        ax.set_ylabel("Density", fontsize=7)
        ax.tick_params(labelsize=6)
        ax.grid(True, alpha=0.2)
        ax.set_facecolor("#eef4ff" if not is_spread else "#fff5ee")

    for idx in range(n_assets, n_rows_grid * n_cols):
        row, col = divmod(idx, n_cols)
        fig.add_subplot(gs[row, col]).set_visible(False)

    # ── Summary KDE overlay ───────────────────────────────────────────────────
    ax_sum = fig.add_subplot(gs[n_rows_grid, :])
    for i, asset in enumerate(outright_assets):
        vals = arrays[asset]
        p1, p99 = np.percentile(vals, 1), np.percentile(vals, 99)
        disp = vals[(vals >= p1) & (vals <= p99)]
        if has_scipy and len(disp) > 10 and np.std(disp) > 1e-12:
            kde_in = disp if len(disp) <= MAX_KDE_PTS else rng.choice(disp, MAX_KDE_PTS, replace=False)
            x_g = np.linspace(p1, p99, 300)
            ax_sum.plot(x_g, gaussian_kde(kde_in)(x_g), color=o_colors[i],
                        linewidth=1.2, label=asset, alpha=0.85)
    for i, asset in enumerate(spread_assets):
        vals = arrays[asset]
        p1, p99 = np.percentile(vals, 1), np.percentile(vals, 99)
        disp = vals[(vals >= p1) & (vals <= p99)]
        if has_scipy and len(disp) > 10 and np.std(disp) > 1e-12:
            kde_in = disp if len(disp) <= MAX_KDE_PTS else rng.choice(disp, MAX_KDE_PTS, replace=False)
            x_g = np.linspace(p1, p99, 300)
            ax_sum.plot(x_g, gaussian_kde(kde_in)(x_g), color=s_colors[i],
                        linewidth=1.2, linestyle="--", label=f"{asset} [S]", alpha=0.85)

    ax_sum.axvline(0, color="grey", linewidth=0.8, linestyle=":")
    ax_sum.set_xlabel("Return Value  ([O] Log Return  |  [S] Arith. % Change)", fontsize=8)
    ax_sum.set_ylabel("Density", fontsize=8)
    ax_sum.set_title(
        "Summary — All Asset KDE Overlay  "
        "(Blue solid: Outrights [O]  |  Orange dashed: Spreads [S])", fontsize=9
    )
    ax_sum.legend(fontsize=6, ncol=4, loc="upper right")
    ax_sum.grid(True, alpha=0.25)

    n_total = sum(len(v) for v in arrays.values())
    fig.suptitle(
        f"X Feature 0: Return Value Distributions  "
        f"({collected} batches · {n_total:,} total values)",
        fontsize=11, fontweight="bold"
    )
    plt.tight_layout()
    _save(fig, "17_x_return_distributions.png")


# ─────────────────────────────────────────────────────────────────────────────
# Test 18 – Feature Value Distributions
# ─────────────────────────────────────────────────────────────────────────────

def plot_feature_distributions(
    dataloader,
    asset_names: list,
    max_batches: int = 50,
):
    try:
        from scipy.stats import norm, gaussian_kde
        from scipy.stats import kurtosis as scipy_kurt, skew as scipy_skew
        has_scipy = True
    except ImportError:
        logger.warning("scipy not found; KDE and fitted normal will be skipped.")
        has_scipy = False

    from matplotlib.gridspec import GridSpec

    logger.info("[Exp: Feature Distributions] Running (max_batches=%d) ...", max_batches)

    FEATURE_META = [
        {"name": "Feature 0: Mid-Price BPS Returns", "xlabel": "BPS Return (×10000 pct)", "cmap": "Blues"},
        {"name": "Feature 1: Best Bid Size",          "xlabel": f"Bid Size (÷{FEATURE_SIZE_SCALE:.0f})",    "cmap": "Greens"},
        {"name": "Feature 2: Best Offer Size",        "xlabel": f"Offer Size (÷{FEATURE_SIZE_SCALE:.0f})",  "cmap": "Oranges"},
    ]
    n_features = len(FEATURE_META)

    raw: list = [{a: [] for a in asset_names} for _ in range(n_features)]
    collected = 0
    for batch in dataloader:
        X_np = batch[0].numpy()
        if X_np.ndim != 4:
            logger.warning("Feature Distributions SKIPPED: expected 4-D tensor, got %s", X_np.shape)
            return
        for f in range(n_features):
            for i, asset in enumerate(asset_names):
                raw[f][asset].append(X_np[:, :, i, f].ravel())
        collected += 1
        if collected >= max_batches:
            break

    if collected == 0:
        logger.warning("Feature Distributions SKIPPED: DataLoader is empty.")
        return

    arrays: list = [{a: np.concatenate(raw[f][a]) for a in asset_names} for f in range(n_features)]
    n_assets  = len(asset_names)
    n_cols    = n_assets
    MAX_KDE_PTS = 100_000
    rng = np.random.default_rng(42)

    for feat_idx, meta in enumerate(FEATURE_META):
        cmap   = plt.get_cmap(meta["cmap"])
        colors = cmap(np.linspace(0.45, 0.85, n_assets))

        fig = plt.figure(figsize=(4.5 * n_cols, 9))
        gs  = GridSpec(2, n_cols, figure=fig, hspace=0.55, wspace=0.35)

        n_total = sum(len(arrays[feat_idx][a]) for a in asset_names)

        for col, asset in enumerate(asset_names):
            ax   = fig.add_subplot(gs[0, col])
            vals = arrays[feat_idx][asset]
            color = colors[col]

            p1, p99 = np.percentile(vals, 1), np.percentile(vals, 99)
            display = vals[(vals >= p1) & (vals <= p99)]

            ax.hist(display, bins=80, density=True, alpha=0.35, color=color)

            if has_scipy and len(display) > 10 and np.std(display) > 1e-12:
                kde_in = display if len(display) <= MAX_KDE_PTS else rng.choice(display, MAX_KDE_PTS, replace=False)
                kde    = gaussian_kde(kde_in)
                x_g    = np.linspace(p1, p99, 300)
                ax.plot(x_g, kde(x_g), color=color, linewidth=1.5, label="KDE")
                mu, sigma = np.mean(vals), np.std(vals)
                ax.plot(x_g, norm.pdf(x_g, mu, sigma), "k--", linewidth=0.9, alpha=0.6, label="N(μ,σ)")
                stats_txt = (f"μ={mu:.2e}\nσ={sigma:.2e}\n"
                             f"skew={float(scipy_skew(vals)):.2f}\n"
                             f"kurt={float(scipy_kurt(vals)):.1f}")
                ax.text(0.97, 0.97, stats_txt, transform=ax.transAxes,
                        fontsize=6.5, va="top", ha="right",
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.75))

            if feat_idx == 0:
                ax.axvline(0, color="grey", linewidth=0.7, linestyle=":")
            ax.set_title(asset, fontsize=8, pad=3)
            ax.set_xlabel(meta["xlabel"], fontsize=7)
            ax.set_ylabel("Density", fontsize=7)
            ax.tick_params(labelsize=6)
            ax.grid(True, alpha=0.2)

        ax_sum = fig.add_subplot(gs[1, :])
        for col, asset in enumerate(asset_names):
            vals = arrays[feat_idx][asset]
            p1, p99 = np.percentile(vals, 1), np.percentile(vals, 99)
            display = vals[(vals >= p1) & (vals <= p99)]
            if has_scipy and len(display) > 10 and np.std(display) > 1e-12:
                kde_in = display if len(display) <= MAX_KDE_PTS else rng.choice(display, MAX_KDE_PTS, replace=False)
                x_g = np.linspace(p1, p99, 300)
                ax_sum.plot(x_g, gaussian_kde(kde_in)(x_g), color=colors[col],
                            linewidth=1.2, label=asset, alpha=0.85)
        if feat_idx == 0:
            ax_sum.axvline(0, color="grey", linewidth=0.8, linestyle=":")
        ax_sum.set_xlabel(meta["xlabel"], fontsize=8)
        ax_sum.set_ylabel("Density", fontsize=8)
        ax_sum.set_title("Summary — All Asset KDE Overlay", fontsize=9)
        ax_sum.legend(fontsize=7, ncol=n_assets, loc="upper right")
        ax_sum.grid(True, alpha=0.25)

        fig.suptitle(
            f"X {meta['name']}: Value Distributions  "
            f"({collected} batches · {n_total:,} total values)",
            fontsize=11, fontweight="bold"
        )
        plt.tight_layout()
        _save(fig, f"18_{feat_idx}_feature_dist.png")


# ─────────────────────────────────────────────────────────────────────────────
# Tests 11-16 – Market Analysis Charts
# ─────────────────────────────────────────────────────────────────────────────

def run_market_analysis(
    fetcher,
    available_assets,
    start_date:  str,
    end_date:    str,
    bar_size:    str = DEFAULT_BAR_SIZE_BACKTEST,
    window_size: int = DEFAULT_WINDOW_SIZE,
):
    logger.info("[Exp: Market Analysis] Running for %s → %s", start_date, end_date)

    bars_dict: dict = {}
    for asset in available_assets:
        logger.info("Building %s bars for %s ...", bar_size, asset)
        bars = build_ohlcv_bars(fetcher, asset, start_date, end_date, bar_size)
        bars_dict[asset] = bars
        logger.info("  → %d bars", len(bars))

    for asset, bars in bars_dict.items():
        plot_bar_chart(bars, asset, OUT_DIR, bar_size=bar_size)
        plot_macd_analysis(bars, asset, OUT_DIR, bar_size=bar_size)

    plot_volatility_analysis(bars_dict, OUT_DIR, rv_window=window_size)
    plot_rolling_correlation(bars_dict, OUT_DIR, window=window_size * 3)
    plot_correlation_heatmap(bars_dict, OUT_DIR)
    plot_volatility_summary(bars_dict, OUT_DIR)

    logger.info("Market analysis charts saved to %s/", OUT_DIR)


# ─────────────────────────────────────────────────────────────────────────────
# Main Execution
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Dataset Debugging & Diagnostic Toolkit. Run targeted experiments.",
        formatter_class=argparse.RawTextHelpFormatter
    )

    # ── Time period configuration
    parser.add_argument("--start-date", type=str, default="2025-07-01",
                        help=f"Test period start date. Defaults to {BACKTEST_TEST_START}.")
    parser.add_argument("--end-date", type=str, default="2025-08-10",
                        help=f"Test period end date. Defaults to {BACKTEST_TEST_END}.")
    parser.add_argument("--n-levels", type=int, default=DEFAULT_N_LEVEL,
                        help="Number of order book levels. n_features = 3 + 4*(n_levels-1).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed setting.")
    parser.add_argument("--force-refresh", action="store_true", default=True,
                        help="Force rebuild of the asset discovery cache and file index (ignores existing .cache/ files).")

    # ── Explicit experiment toggles
    parser.add_argument("--exp-data-verification", type=str2bool, default=False,
                        help="[Experiment 1] Verify data shape, check NaNs, and visualize basic return heatmaps.")
    parser.add_argument("--exp-features-viz", type=str2bool, default=False,
                        help="[Experiment 2] Visualize all inputs: returns, bid size, offer size, and target matrix.")
    parser.add_argument("--exp-matrix-diagnostics", type=str2bool, default=False,
                        help="[Experiment 3] Analyze activity, symmetry, PSD ratio, and condition numbers of Y matrices.")
    parser.add_argument("--exp-feature-inspection", type=str2bool, default=False,
                        help="[Experiment 4] Inspect sparsity and min/max ranges of features, plus heatmap.")
    parser.add_argument("--exp-returns-prices", type=str2bool, default=False,
                        help="[Experiment 5] Plot log returns / percentage returns and reconstructed prices for the full date range.")
    parser.add_argument("--exp-returns-time", type=str2bool, default=False,
                        help="[Experiment 6] Plot returns and prices mapping correctly to timestamps.")
    parser.add_argument("--exp-mid-price", type=str2bool, default=False,
                        help="[Experiment 7] Plot mid-prices distinguishing outrights vs spreads.")
    parser.add_argument("--exp-price-diagnosis", type=str2bool, default=False,
                        help="[Experiment 8] Diagnose price anomalies: spikes, gaps, and missing data stats.")
    parser.add_argument("--exp-liquidity-scan", type=str2bool, default=False,
                        help="[Experiment 9] Output console report on top assets by tick count and spread vs outright.")
    parser.add_argument("--exp-liquidity-timeline", type=str2bool, default=False,
                        help="[Experiment 10] Generate a heatmap of active trading windows for outright contracts.")
    parser.add_argument("--exp-market-analysis", type=str2bool, default=False,
                        help="[Experiment 11-16] Generate standard market analysis charts (MACD, Volatility, Correlation).")
    parser.add_argument("--exp-x-distributions", type=str2bool, default=False,
                        help="[Experiment 17] Plot per-asset return value distributions (histogram + KDE + fitted normal).")
    parser.add_argument("--exp-feature-distributions", type=str2bool, default=False,
                        help="[Experiment 18] Per-asset histogram+KDE for all 3 X features (log returns, bid size, offer size).")
    parser.add_argument("--exp-level-features-viz", type=str2bool, default=True,
                        help="[Experiment 19] Per-level heatmaps (bid depth, offer depth, bid size, offer size) matching Exp 2 format.")

    args = parser.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Device: %s  |  Output directory: %s", device, OUT_DIR.resolve())
    logger.info("Unified Testing Period: %s to %s", args.start_date, args.end_date)

    # ── data setup ──────────────────────────────────────────────────────────
    fetcher = ArrowDataFetcher(data_path=ARROW_PATH, max_tenors=DEFAULT_N_TENORS)
    if args.force_refresh:
        logger.info("--force-refresh: rebuilding file index and asset discovery cache.")
        fetcher._build_file_index(force_refresh=True)
    processor = DataProcessor(
        bar_size=DEFAULT_BAR_SIZE_BACKTEST,
        window_size=DEFAULT_WINDOW_SIZE,
        stride=DEFAULT_STRIDE,
        target_horizon=DEFAULT_TARGET_HORIZON,
        n_levels=args.n_levels,
    )
    cache_manager = CacheManager(cache_enabled=False)
    outright_assets = fetcher.peek_curated_assets()
    mixed_assets = fetcher.peek_mixed_assets()
    available_assets = outright_assets
    logger.info("Curated assets (%d): %s", len(available_assets), available_assets)

    # DataLoader initialized with the unified test timeframe from args
    train_loader, val_loader, test_loader = create_time_split_dataloaders(
        fetcher=fetcher,
        processor=processor,
        cache_manager=cache_manager,
        mixed_assets=mixed_assets,
        outright_assets=outright_assets,
        train_start=BACKTEST_TRAIN_START,
        train_end=BACKTEST_TRAIN_END,
        test_start=args.start_date,
        test_end=args.end_date,
        n_splits=DEFAULT_N_SPLITS,
        fold_idx=-1,
        batch_size=DEFAULT_BATCH_SIZE_BACKTEST,
    )

    # ── Run Enabled Experiments ──────────────────────────────────────────────

    if args.exp_data_verification:
        verify_and_visualize_data(test_loader, available_assets)

    if args.exp_features_viz:
        verify_and_visualize_all_features(test_loader, available_assets)

    if args.exp_matrix_diagnostics:
        analyze_target_matrices(test_loader, available_assets)

    if args.exp_feature_inspection:
        inspect_features(test_loader, available_assets)

    if args.exp_returns_prices:
        plot_returns_and_prices(fetcher, processor, available_assets,
                                start_date=args.start_date, end_date=args.end_date)

    if args.exp_returns_time:
        plot_returns_and_prices_with_time(fetcher, processor, available_assets, start_date=args.start_date, end_date=args.end_date)

    if args.exp_mid_price:
        plot_mid_price(start_date=args.start_date, end_date=args.end_date)

    if args.exp_price_diagnosis:
        diagnose_price_data(
            start_date=args.start_date, 
            end_date=args.end_date, 
            assets=available_assets
        )

    if args.exp_liquidity_scan:
        analyze_liquidity(start_date=args.start_date, end_date=args.end_date)

    if args.exp_liquidity_timeline:
        analyze_liquidity_timeline(start_date=args.start_date, end_date=args.end_date)

    if args.exp_market_analysis:
        run_market_analysis(fetcher, available_assets, start_date=args.start_date, end_date=args.end_date)

    if args.exp_x_distributions:
        plot_x_return_distributions(test_loader, available_assets)

    if args.exp_feature_distributions:
        plot_feature_distributions(test_loader, available_assets)

    if args.exp_level_features_viz:
        verify_and_visualize_level_features(test_loader, available_assets)

    logger.info("All selected diagnostic tests complete. Check %s/ for plots.", OUT_DIR.resolve())


if __name__ == "__main__":
    main()