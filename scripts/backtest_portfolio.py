"""Backtest script for Markowitz Minimum Variance Portfolio evaluation."""

import argparse
import logging
import random
import numpy as np
import pandas as pd
import torch
import sys
import os
import matplotlib.dates as mdates
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data import (
    ArrowDataFetcher,
    DataProcessor,
    create_time_split_dataloaders,
)
from src.data.processor import HayashiYoshidaEstimator
from src.models import (
    SimpleNN,
    TimeSeriesTransformer,
    GraphTransformer,
    EWMABaseline,
    DCCGARCHBaseline,
)
from config.constants import (
    DEFAULT_ASSETS,
    DEFAULT_ARROW_PATH,
    DEFAULT_BAR_SIZE_BACKTEST,
    BACKTEST_TRAIN_START,
    BACKTEST_TRAIN_END,
    BACKTEST_TEST_START,
    BACKTEST_TEST_END,
    DEFAULT_MODEL,
    DEFAULT_N_METALS,
    DEFAULT_N_TENORS,
    DEFAULT_WINDOW_SIZE,
    DEFAULT_STRIDE,
    DEFAULT_BATCH_SIZE_BACKTEST,
    DEFAULT_SEED,
    DEFAULT_N_SPLITS,
    DEFAULT_K_MINUTES,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_portfolio_variance(weights: np.ndarray, cov_matrix: np.ndarray) -> float:
    return float(weights.T @ cov_matrix @ weights)


def compute_portfolio_return(weights: np.ndarray, mean_returns: np.ndarray) -> float:
    return float(weights.T @ mean_returns)


def get_min_variance_weights(cov_matrix: np.ndarray) -> np.ndarray:
    """Computes the weights for the Global Minimum Variance Portfolio."""
    n = cov_matrix.shape[0]
    if np.any(np.isnan(cov_matrix)) or np.any(np.isinf(cov_matrix)):
        return np.ones(n) / n

    ridge_penalty = (np.trace(cov_matrix) / n) * 1e-4
    try:
        inv_cov = np.linalg.pinv(cov_matrix + np.eye(n) * max(ridge_penalty, 1e-12))
        ones = np.ones(n)
        weights = inv_cov @ ones
        w_sum = ones.T @ inv_cov @ ones
        if w_sum == 0 or np.isnan(w_sum):
            return np.ones(n) / n
        return weights / w_sum
    except np.linalg.LinAlgError:
        return np.ones(n) / n


def get_equal_weights(n: int) -> np.ndarray:
    """Computes equal weights wrapper."""
    return np.ones(n) / n


def generate_k_min_bar_charts(df, targets, k_min=5, output_dir="data_metals/asset_picture"):
    """Generate K-minute OHLC bar charts for each asset from resampled price data."""
    import matplotlib.pyplot as plt
    logger.info(f"Generating {k_min} minute Bar Charts...")
    os.makedirs(output_dir, exist_ok=True)
    
    for target in targets:
        if target not in df.columns:
            continue
            
        mid_price = df[target].dropna()
        if mid_price.empty:
            continue
        
        # Resample to K-minute OHLC
        ohlc = mid_price.resample(f'{k_min}T').ohlc().dropna()
        if ohlc.empty:
            continue
            
        fig, ax = plt.subplots(figsize=(10, 6))
        colors = ['green' if close >= open else 'red' for open, close in zip(ohlc['open'], ohlc['close'])]
        
        ax.vlines(ohlc.index, ohlc['low'], ohlc['high'], color=colors, linewidth=1)
        ax.vlines(ohlc.index, ohlc['open'], ohlc['close'], color=colors, linewidth=4)
        
        ax.set_title(f"Bar Chart ({k_min}m) | {target}")
        ax.set_ylabel("Mid Price")
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M'))
        fig.autofmt_xdate()
        
        safe_name = target.replace(" - ", "_").replace(" ", "_")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"BarChart_{safe_name}_{k_min}m.png"))
        plt.close(fig)
    
    logger.info(f"Bar charts saved to {output_dir}")


def calculate_figure_size(num_assets, font_scale=1.0, is_combined=True):
    """Automatically calculate suitable figure dimensions based on number of assets."""
    if is_combined:
        # Combined plots need to be wider to accommodate two subplots
        base_width = max(24, num_assets * 1.5 * font_scale)
        base_height = max(18, num_assets * 1.0 * font_scale)
    else:
        # Single heatmap
        base_width = max(14, num_assets * 0.8 * font_scale)
        base_height = max(12, num_assets * 0.7 * font_scale)
    return (base_width, base_height)

def calculate_font_sizes(num_assets, font_scale=1.0):
    """Automatically calculate font sizes based on number of assets."""
    tick_fontsize = max(6, 12 - num_assets // 10) * font_scale
    title_fontsize = max(10, 14 - num_assets // 20) * font_scale
    label_fontsize = max(8, 12 - num_assets // 15) * font_scale
    return tick_fontsize, title_fontsize, label_fontsize

def select_indices_to_plot(hy_matrices, args):
    """Select time indices to plot based on the heatmap_mode."""
    n = len(hy_matrices)
    if n == 0:
        return []
        
    if args.heatmap_mode == 'all':
        logger.info(f"Generating all {n} paired heatmaps")
        return list(range(n))
        
    elif args.heatmap_mode == 'active_window':
        activities = []
        for hy in hy_matrices:
            # Exclude diagonal elements for activity calculation
            mask = ~np.eye(hy.shape[0], dtype=bool)
            off_diag = np.abs(hy[mask])
            if len(off_diag) > 0:
                activity = np.sum(off_diag) + np.max(off_diag)
            else:
                activity = 0.0
            activities.append(activity)
            
        most_active_idx = np.argmax(activities)
        k = args.active_window_k
        start_idx = max(0, most_active_idx - k)
        end_idx = min(n, most_active_idx + k + 1)
        
        selected = list(range(start_idx, end_idx))
        logger.info(f"Selected {len(selected)} time windows around most active index {most_active_idx} (k={k})")
        return selected
        
    return []

def generate_paired_heatmaps(hy_matrices, cov_matrices, timestamps, 
                             asset_names, output_dir, args):
    """
    Generate paired heatmaps of HY correlation matrix and predicted covariance matrix.
    
    Args:
    - hy_matrices: List of HY correlation matrices (ground truth)
    - cov_matrices: List of predicted covariance matrices (prediction)
    - timestamps: List of corresponding timestamps
    - asset_names: List of asset names
    - output_dir: Output directory
    - args: Command line arguments
    """
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    if not hy_matrices or not cov_matrices:
        logger.warning("No HY matrices or covariance matrices available for paired heatmaps.")
        return []
    
    if len(hy_matrices) != len(cov_matrices):
        logger.warning(f"Mismatch in matrix counts: HY={len(hy_matrices)}, Cov={len(cov_matrices)}")
        return []
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Calculate automatically adjusted figure sizes and fonts
    num_assets = len(asset_names)
    fig_width, fig_height = calculate_figure_size(num_assets, args.heatmap_font_scale, is_combined=True)
    tick_fontsize, title_fontsize, label_fontsize = calculate_font_sizes(num_assets, args.heatmap_font_scale)
    
    # Determine whether to show annotations
    show_annot = True if num_assets <= 15 else False
    
    # Select indices to plot
    indices_to_plot = select_indices_to_plot(hy_matrices, args)
    
    image_paths = []
    
    for idx in indices_to_plot:
        hy_matrix = hy_matrices[idx]
        cov_matrix = cov_matrices[idx]
        timestamp = timestamps[idx]
        
        # Create a combined plot (2x1 subplots)
        fig, axes = plt.subplots(2, 1, figsize=(fig_width, fig_height))
        
        # Top subplot: HY correlation matrix (ground truth)
        ax1 = axes[0]
        sns.heatmap(
            hy_matrix,
            annot=show_annot,
            fmt=".2f",
            cmap='coolwarm',
            vmin=-1,
            vmax=1,
            center=0,
            square=True,
            cbar_kws={'label': 'Correlation', 'shrink': 0.8, 'location': 'right'},
            ax=ax1
        )
        
        time_str = timestamp.strftime('%Y-%m-%d %H:%M:%S') if hasattr(timestamp, 'strftime') else str(timestamp)
        ax1.set_title(f"HY Correlation Matrix (Ground Truth)\nTime: {time_str}", 
                     fontsize=title_fontsize, fontweight='bold')
        
        # Set axis labels
        ax1.set_xticks(np.arange(num_assets) + 0.5)
        ax1.set_xticklabels(asset_names, rotation=45, ha='center', fontsize=tick_fontsize)
        ax1.set_yticks(np.arange(num_assets) + 0.5)
        ax1.set_yticklabels(asset_names, rotation=0, fontsize=tick_fontsize)
        
        # Bottom subplot: Model predicted correlation matrix (prediction)
        ax2 = axes[1]
        
        sns.heatmap(
            cov_matrix,
            annot=show_annot,
            fmt=".2f",
            cmap='coolwarm',
            vmin=-1,
            vmax=1,
            center=0,
            square=True,
            cbar_kws={'label': 'Correlation', 'shrink': 0.8, 'location': 'right'},
            ax=ax2
        )
        
        ax2.set_title(f"Model Predicted Correlation Matrix\nTime: {time_str}", 
                     fontsize=title_fontsize, fontweight='bold')
        
        ax2.set_xticks(np.arange(num_assets) + 0.5)
        ax2.set_xticklabels(asset_names, rotation=45, ha='center', fontsize=tick_fontsize)
        ax2.set_yticks(np.arange(num_assets) + 0.5)
        ax2.set_yticklabels(asset_names, rotation=0, fontsize=tick_fontsize)
        
        # Adjust layout
        plt.tight_layout(h_pad=3.0)
        
        # Save image
        if hasattr(timestamp, 'strftime'):
            safe_time = timestamp.strftime('%Y%m%d_%H%M%S')
        else:
            safe_time = f"step_{idx:04d}"
        
        img_path = os.path.join(output_dir, f"paired_heatmap_{safe_time}.png")
        plt.savefig(img_path, dpi=150, bbox_inches='tight')
        image_paths.append(img_path)
        plt.close(fig)
    
    logger.info(f"Generated {len(image_paths)} paired heatmaps in {output_dir}")
    return image_paths




def plot_error_metrics(metrics, out_dir, args):
    import matplotlib.pyplot as plt
    model_frob_errs = np.array(metrics["model"]["frob_err"])
    if len(model_frob_errs) == 0:
        logger.warning("No test samples available. Skipping error plots.")
        return

    best_idx = np.argmin(model_frob_errs)
    worst_idx = np.argmax(model_frob_errs)

    print(f"\nBest Model Covariance Prediction at step {best_idx} (Frob Err: {model_frob_errs[best_idx]:.6f})")
    print(f"Worst Model Covariance Prediction at step {worst_idx} (Frob Err: {model_frob_errs[worst_idx]:.6f})")

    if args.plot_errors:
        fig_err, axes_err = plt.subplots(2, 1, figsize=(12, 10))
        colors_err = {"model": "blue", "ewma": "orange"}
        for strat in ["model", "ewma"]:
            axes_err[0].plot(metrics[strat]["frob_err"], label=strat, color=colors_err[strat], alpha=0.8)
            axes_err[1].plot(metrics[strat]["rmse_err"], label=strat, color=colors_err[strat], alpha=0.8)

        axes_err[0].set_title("Covariance Prediction Frobenius Error Over Time")
        axes_err[0].set_ylabel("Frobenius Norm")
        axes_err[0].set_xlabel("Test Steps")
        axes_err[0].legend()
        axes_err[0].grid(True, alpha=0.3)

        axes_err[1].set_title("Covariance Prediction Off-Diagonal RMSE Over Time")
        axes_err[1].set_ylabel("RMSE")
        axes_err[1].set_xlabel("Test Steps")
        axes_err[1].legend()
        axes_err[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plot_err_path = out_dir / "covariance_errors.png"
        plt.savefig(plot_err_path)
        logger.info(f"Saved covariance errors plot to {plot_err_path}")
        plt.close(fig_err)

def plot_returns_and_variance(metrics, out_dir, args, n_test_samples):
    import matplotlib.pyplot as plt
    if not args.plot_returns:
        return
    if n_test_samples <= 0:
        logger.warning("Skipping returns and portfolio plots - no data available.")
        return

    fig, axes = plt.subplots(2, 1, figsize=(12, 10))
    colors = {
        "ground_truth": "green",
        "model": "blue",
        "ewma": "orange",
        "equal_weight": "red",
    }

    for strategy in metrics.keys():
        cum_rets = np.cumsum(metrics[strategy]["rets"])
        axes[0].plot(cum_rets, label=strategy, color=colors[strategy])

    axes[0].set_title("Cumulative Portfolio Log Returns Out-of-Sample")
    axes[0].set_ylabel("Cumulative Return")
    axes[0].set_xlabel("Test Steps")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    for strategy in metrics.keys():
        vars_array = metrics[strategy]["vars"]
        axes[1].plot(vars_array, label=strategy, color=colors[strategy], alpha=0.7)

    axes[1].set_title("Portfolio Variance (Risk) Out-of-Sample")
    axes[1].set_ylabel("Variance")
    axes[1].set_xlabel("Test Steps")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = out_dir / "backtest_results.png"
    plt.savefig(plot_path)
    logger.info(f"Saved backtest plots to {plot_path}")
    plt.close(fig)

def plot_portfolio_weights(metrics, out_dir, args, n_test_samples, available_assets, n_assets):
    import matplotlib.pyplot as plt
    if not args.plot_weights:
        return
    if n_test_samples <= 0:
        logger.warning("Skipping portfolio weights plots - no data available.")
        return

    for strategy in metrics.keys():
        weights_array = np.array(metrics[strategy]["weights"])
        fig_w, ax_w = plt.subplots(1, 1, figsize=(14, 8))

        for asset_idx in range(n_assets):
            ax_w.plot(
                weights_array[:, asset_idx],
                label=available_assets[asset_idx],
                alpha=0.8,
                linewidth=1.5,
            )

        ax_w.set_title(f"Portfolio Weights Over Time: {strategy}", fontsize=14, fontweight="bold")
        ax_w.set_ylabel("Weight", fontsize=12)
        ax_w.set_xlabel("Test Steps", fontsize=12)
        ax_w.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=9, framealpha=0.9)
        ax_w.grid(True, alpha=0.3)
        ax_w.set_xlim(0, len(weights_array))
        ax_w.axhline(y=0, color="black", linestyle="-", linewidth=0.5, alpha=0.3)

        plt.tight_layout()
        fig_w.subplots_adjust(right=0.75)

        safe_strategy_name = strategy.replace(" ", "_").replace("/", "_")
        plot_weights_path = out_dir / f"portfolio_weights_{safe_strategy_name}.png"
        plt.savefig(plot_weights_path, dpi=100, bbox_inches="tight")
        logger.info(f"Saved portfolio weights plot for '{strategy}' to {plot_weights_path}")
        plt.close(fig_w)

def plot_extra_analytics(metrics, out_dir, args, n_test_samples):
    import matplotlib.pyplot as plt
    import pandas as pd
    if not args.plot_analytics:
        return
    if n_test_samples <= 0:
        logger.warning("Skipping extra analytics plots - no data available.")
        return

    fig_extra, axes_extra = plt.subplots(3, 1, figsize=(12, 16))
    colors = {
        "ground_truth": "green",
        "model": "blue",
        "ewma": "orange",
        "equal_weight": "red",
    }

    # a) Risk-Return Scatter
    for strategy in metrics.keys():
        mean_var = np.mean(metrics[strategy]["vars"])
        mean_ret = np.mean(metrics[strategy]["rets"])
        axes_extra[0].scatter(mean_var, mean_ret, label=strategy, color=colors.get(strategy, "black"), s=100)
        axes_extra[0].text(mean_var, mean_ret * 1.05, f" {strategy}", fontsize=10, verticalalignment="bottom")

    axes_extra[0].set_title("Risk-Return Trade-off")
    axes_extra[0].set_xlabel("Mean Variance (Risk)")
    axes_extra[0].set_ylabel("Mean Return")
    axes_extra[0].grid(True, alpha=0.3)

    # b) Drawdowns
    for strategy in metrics.keys():
        cum_rets = np.cumsum(metrics[strategy]["rets"])
        wealth = np.exp(cum_rets)
        peak = np.maximum.accumulate(wealth)
        drawdown = (wealth - peak) / peak
        axes_extra[1].plot(drawdown, label=strategy, color=colors.get(strategy, "black"), alpha=0.7)

    axes_extra[1].set_title("Portfolio Drawdowns Over Time")
    axes_extra[1].set_ylabel("Drawdown")
    axes_extra[1].set_xlabel("Test Steps")
    axes_extra[1].legend()
    axes_extra[1].grid(True, alpha=0.3)

    # c) Rolling Sharpe Ratio
    rolling_window = min(50, len(metrics["model"]["rets"]) // 2 + 1)
    if rolling_window > 2:
        for strategy in metrics.keys():
            rets = np.array(metrics[strategy]["rets"])
            rolling_rets = pd.Series(rets).rolling(window=rolling_window).mean()
            rolling_std = pd.Series(rets).rolling(window=rolling_window).std()
            rolling_sharpe = np.zeros_like(rolling_rets)
            valid = rolling_std > 1e-8
            rolling_sharpe[valid] = rolling_rets[valid] / rolling_std[valid]
            axes_extra[2].plot(rolling_sharpe, label=strategy, color=colors.get(strategy, "black"), alpha=0.7)

        axes_extra[2].set_title(f"Rolling Sharpe Ratio ({rolling_window} steps)")
        axes_extra[2].set_ylabel("Sharpe Ratio")
        axes_extra[2].set_xlabel("Test Steps")
        axes_extra[2].legend()
        axes_extra[2].grid(True, alpha=0.3)
    else:
        axes_extra[2].text(0.5, 0.5, "Not enough data for rolling Sharpe", ha="center", va="center")

    plt.tight_layout()
    plot_extra_path = out_dir / "extra_analytics.png"
    plt.savefig(plot_extra_path)
    logger.info(f"Saved extra analytics plots to {plot_extra_path}")
    plt.close(fig_extra)



def prepare_and_plot_paired_heatmaps(metrics, out_dir, args, n_test_samples, available_assets, has_raw_prices, raw_prices_test, filled_prices_test):
    # Prepare data for paired heatmaps
    if not has_raw_prices or raw_prices_test is None:
        return
        
    # Generate paired heatmaps if requested
    if args.plot_paired_heatmaps and n_test_samples > 0:
        logger.info("Preparing data for paired heatmaps...")
        
        predicted_corrs = metrics["model"]["predicted_corrs"]
        hy_matrices = []
        timestamps = []
        
        for sample_idx in range(min(n_test_samples, len(predicted_corrs))):
            start_idx = sample_idx * args.stride
            end_idx = start_idx + args.window_size
            
            if end_idx <= len(filled_prices_test):
                target_start_time = filled_prices_test.index[start_idx]
                target_end_time = filled_prices_test.index[end_idx - 1]
                
                target_raw = raw_prices_test.loc[target_start_time:target_end_time]
                
                if len(target_raw) >= 2:
                    try:
                        hy_corr = HayashiYoshidaEstimator.compute_correlation(target_raw[available_assets])
                        if not np.any(np.isnan(hy_corr)) and not np.any(np.isinf(hy_corr)):
                            hy_matrices.append(hy_corr)
                            timestamps.append(target_end_time)
                    except Exception as e:
                        logger.warning(f"Failed to compute HY correlation for sample {sample_idx}: {e}")
        
        min_count = min(len(hy_matrices), len(predicted_corrs))
        if min_count > 0:
            hy_matrices = hy_matrices[:min_count]
            predicted_corrs = predicted_corrs[:min_count]
            timestamps = timestamps[:min_count]
            
            logger.info(f"Prepared {min_count} time-aligned HY and correlation matrices for paired heatmaps")
            
            paired_heatmap_dir = out_dir / "paired_heatmaps"
            generate_paired_heatmaps(
                hy_matrices=hy_matrices,
                cov_matrices=predicted_corrs,
                timestamps=timestamps,
                asset_names=available_assets,
                output_dir=str(paired_heatmap_dir),
                args=args
            )
        else:
            logger.warning("No time-aligned HY and correlation matrices available for paired heatmaps")


def main(args):
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    # Data fetching — use ArrowDataFetcher for schema discovery
    logger.info("Initializing ArrowDataFetcher...")
    fetcher = ArrowDataFetcher(
        data_path=args.arrow_path, bar_size=args.bar_size, max_tenors=args.n_tenors
    )

    processor = DataProcessor(window_size=args.window_size, stride=args.stride)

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
    logger.info(f"Using {n_assets} assets for backtest: {available_assets}")

    # Use create_time_split_dataloaders for proper data loading
    logger.info("Creating time-split dataloaders...")
    train_loader, val_loader, test_loader = create_time_split_dataloaders(
        fetcher=fetcher,
        processor=processor,
        available_assets=available_assets,
        train_start=args.train_start,
        train_end=args.train_end,
        test_start=args.test_start,
        test_end=args.test_end,
        n_splits=1,  # No K-fold for backtest
        fold_idx=-1,
        batch_size=1,  # Process one sample at a time for backtest
        cache_dir=None,
        cache_enabled=False,
    )

    # Load existing model weights first to infer dimensions
    if not args.checkpoint_path or not Path(args.checkpoint_path).exists():
        raise FileNotFoundError(
            f"Checkpoint path '{args.checkpoint_path}' does not exist or was not provided. "
            "A pretrained model is required to run backtests."
        )

    logger.info(f"Loading {args.model} weights from {args.checkpoint_path}...")
    checkpoint = torch.load(args.checkpoint_path, map_location=device)
    state_dict = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint

    # Define Model
    n_metals = args.n_metals
    n_tenors = args.n_tenors
    if n_metals * n_tenors != n_assets:
        n_metals = n_assets
        n_tenors = 1

    if args.model == "GraphTransformer":
        # Infer n_features from checkpoint to ensure compatibility
        n_features = 3
        if "time_encoder.weight_ih_l0" in state_dict:
            n_features = state_dict["time_encoder.weight_ih_l0"].shape[1]

        model = GraphTransformer(
            n_metals=n_metals,
            n_tenors=n_tenors,
            window_size=args.window_size,
            d_model=32,
            n_head=4,
            n_features=n_features,
            device=device,
        )
    elif args.model == "Transformer":
        model = TimeSeriesTransformer(
            n_assets=n_assets,
            window_size=args.window_size,
            d_model=32,
            n_head=4,
            device=device,
        )
    else:
        model = SimpleNN(
            n_assets=n_assets,
            window_size=args.window_size,
            hidden_dim=128,
            encoder_dim=64,
            device=device,
        )

    # Now load state dict into initialized model
    model.load_state_dict(state_dict)
    model.to(device)
    logger.info("Model weights loaded successfully.")

    # Initialize EWMA Baseline
    ewma_baseline = EWMABaseline()

    # Initialize and fit DCC-GARCH Baseline on training returns
    logger.info("Fitting DCC-GARCH baseline on training returns...")
    dcc_baseline = DCCGARCHBaseline()
    train_returns = []
    for batch_x, _ in train_loader:
        train_returns.append(batch_x.numpy())
    if train_returns:
        # train_returns_np = np.concatenate(train_returns, axis=0).reshape(-1, n_assets)
        # dcc_baseline.fit(train_returns_np)
        logger.info(f"DCC-GARCH baseline fitted: {dcc_baseline}")
    else:
        logger.warning("No training returns available. DCC-GARCH will use default parameters.")

    # Also fetch raw prices for the test period for HY covariance computation
    logger.info("Fetching raw test prices for HY covariance computation...")
    test_chunks_price = []
    test_chunks_tick = []
    for price_df, tick_df in fetcher.iter_merged_prices(start_date=args.test_start, end_date=args.test_end):
        test_chunks_price.append(price_df)
        test_chunks_tick.append(tick_df)

    if test_chunks_price:
        test_prices_raw = pd.concat(test_chunks_price)
        test_prices_raw = test_prices_raw[~test_prices_raw.index.duplicated(keep="last")].sort_index()
        
        raw_prices_test = pd.concat(test_chunks_tick)
        raw_prices_test = raw_prices_test[~raw_prices_test.index.duplicated(keep="last")].sort_index()
        
        filled_prices_test = processor.prepare_data(test_prices_raw, available_assets)
        clean_returns_test = processor.compute_log_returns(filled_prices_test)
        has_raw_prices = True
        logger.info(f"Loaded {len(raw_prices_test)} raw price observations for test period.")
    else:
        has_raw_prices = False
        logger.warning("No raw test prices available. Will use DataLoader Y as ground truth.")

    # Tracking Backtest Metrics
    metrics = {
        "ground_truth": {"vars": [], "rets": [], "weights": []},
        "model": {
            "vars": [],
            "rets": [],
            "weights": [],
            "frob_err": [],
            "rmse_err": [],
            "predicted_covs": [],
            "predicted_corrs": [],
        },
        "ewma": {
            "vars": [],
            "rets": [],
            "weights": [],
            "frob_err": [],
            "rmse_err": [],
            "predicted_covs": [],
            "predicted_corrs": [],
        },
        # "dcc_garch": {
        #     "vars": [],
        #     "rets": [],
        #     "weights": [],
        #     "frob_err": [],
        #     "rmse_err": [],
        #     "predicted_covs": [],
        # },
        "equal_weight": {"vars": [], "rets": [], "weights": []},
    }
    true_covs_history = []

    model.eval()
    logger.info("Starting Backtest over Test Set...")

    # Helper functions for error computation
    def get_frob_err(pred_c, true_c):
        return np.linalg.norm(pred_c - true_c, ord="fro")

    def get_rmse_err(pred_c, true_c):
        n_assets_c = pred_c.shape[0]
        mask = ~np.eye(n_assets_c, dtype=bool)
        return np.sqrt(np.mean((pred_c[mask] - true_c[mask]) ** 2))

    # Iterate over test samples using DataLoader
    sample_idx = 0
    for batch_x, batch_y in test_loader:
        # batch_x: (1, window_size, n_assets) or (1, window_size, n_assets, n_features)
        # batch_y: (1, n_assets, n_assets) target correlation
        x_window = batch_x[0].numpy()  # (window_size, n_assets) or (window_size, n_assets, n_features)
        true_corr = batch_y[0].numpy()  # (n_assets, n_assets)

        # 1. Historical volatility from input window (use only price returns)
        price_returns = x_window[..., 0] if x_window.ndim == 3 else x_window
        hist_vol = np.std(price_returns, axis=0)
        hist_vol = np.clip(hist_vol, 1e-8, None)

        # 2. Compute true covariance
        if has_raw_prices:
            # Use HY covariance from raw prices for the corresponding time period
            # The DataLoader samples are aligned with the raw prices
            start_idx = sample_idx * args.stride
            end_idx = start_idx + args.window_size
            if end_idx <= len(filled_prices_test):
                target_start_time = filled_prices_test.index[start_idx]
                target_end_time = filled_prices_test.index[end_idx - 1]
                target_raw = raw_prices_test.loc[target_start_time:target_end_time]
                target_clean = clean_returns_test.iloc[start_idx:end_idx]
                true_cov = HayashiYoshidaEstimator.compute_covariance(target_raw)
                if isinstance(target_clean.columns, pd.MultiIndex):
                    if "mid_price" in target_clean.columns.levels[0]:
                        true_mean_ret = target_clean["mid_price"].mean().values
                    else:
                        true_mean_ret = target_clean.mean().values
                else:
                    true_mean_ret = target_clean.mean().values
            else:
                # Fallback to constructed covariance
                D = np.diag(hist_vol)
                true_cov = D @ true_corr @ D
                true_mean_ret = price_returns.mean(axis=0)
        else:
            # Fallback: construct covariance from DataLoader Y and hist_vol
            D = np.diag(hist_vol)
            true_cov = D @ true_corr @ D
            true_mean_ret = price_returns.mean(axis=0)

        # 3. Model Predictions (Correlation)
        x_tensor = torch.tensor(x_window[np.newaxis, ...], dtype=torch.float32).to(device)
        
        # Ensure dimension compatibility
        if args.model == "GraphTransformer" and x_tensor.dim() == 4:
            # Slice features down to model-expected size if dataloader provided more
            if x_tensor.shape[-1] > model.n_features:
                x_tensor_model = x_tensor[..., :model.n_features]
            else:
                x_tensor_model = x_tensor
        elif x_tensor.dim() == 4:
            # other models (Transformer, SimpleNN) expect 3D inputs (batch, window, n_assets)
            x_tensor_model = x_tensor[..., 0]
        else:
            x_tensor_model = x_tensor
            
        with torch.no_grad():
            pred_corr = model(x_tensor_model).cpu().numpy()[0]

        ewma_corr = ewma_baseline.predict(x_tensor).cpu().numpy()[0]
        # dcc_corr = dcc_baseline.predict(x_tensor).cpu().numpy()[0]

        # 4. Construct Predicted Covariances
        D = np.diag(hist_vol)
        pred_cov = D @ pred_corr @ D
        ewma_cov = D @ ewma_corr @ D
        # dcc_cov = D @ dcc_corr @ D

        true_covs_history.append(true_cov)

        metrics["model"]["frob_err"].append(get_frob_err(pred_cov, true_cov))
        metrics["model"]["rmse_err"].append(get_rmse_err(pred_cov, true_cov))
        metrics["model"]["predicted_covs"].append(pred_cov)
        metrics["model"]["predicted_corrs"].append(pred_corr)

        metrics["ewma"]["frob_err"].append(get_frob_err(ewma_cov, true_cov))
        metrics["ewma"]["rmse_err"].append(get_rmse_err(ewma_cov, true_cov))
        metrics["ewma"]["predicted_covs"].append(ewma_cov)
        metrics["ewma"]["predicted_corrs"].append(ewma_corr)

        # metrics["dcc_garch"]["frob_err"].append(-1)
        # metrics["dcc_garch"]["rmse_err"].append(-1)
        # metrics["dcc_garch"]["predicted_covs"].append(-1)

        # 5. Get Portfolio Allocations
        w_true = get_min_variance_weights(true_cov)
        w_model = get_min_variance_weights(pred_cov)
        w_ewma = get_min_variance_weights(ewma_cov)
        # w_dcc = get_min_variance_weights(dcc_cov)
        w_eq = get_equal_weights(n_assets)

        # 6. Evaluate Realizations using true_cov and true_mean_ret
        vars_res = {
            "ground_truth": compute_portfolio_variance(w_true, true_cov),
            "model": compute_portfolio_variance(w_model, true_cov),
            "ewma": compute_portfolio_variance(w_ewma, true_cov),
            # "dcc_garch": compute_portfolio_variance(w_dcc, true_cov),
            "equal_weight": compute_portfolio_variance(w_eq, true_cov),
        }
        rets_res = {
            "ground_truth": compute_portfolio_return(w_true, true_mean_ret),
            "model": compute_portfolio_return(w_model, true_mean_ret),
            "ewma": compute_portfolio_return(w_ewma, true_mean_ret),
            # "dcc_garch": compute_portfolio_return(w_dcc, true_mean_ret),
            "equal_weight": compute_portfolio_return(w_eq, true_mean_ret),
        }

        for k in metrics.keys():
            metrics[k]["vars"].append(vars_res[k])
            metrics[k]["rets"].append(rets_res[k])

        metrics["ground_truth"]["weights"].append(w_true)
        metrics["model"]["weights"].append(w_model)
        metrics["ewma"]["weights"].append(w_ewma)
        # metrics["dcc_garch"]["weights"].append(w_dcc)
        metrics["equal_weight"]["weights"].append(w_eq)

        sample_idx += 1

    n_test_samples = sample_idx
    logger.info(f"Processed {n_test_samples} test samples.")

    # Print Results
    print("\n" + "=" * 80)
    print("BACKTEST RESULTS (Test Set Average Metrics)")
    print("=" * 80)
    print(
        f"{'Strategy':<15} | {'Mean Var (Risk)':<20} | {'Mean Return':<20} | {'Avg Frob Err':<12} | {'Avg RMSE Err':<12}"
    )
    print("-" * 88)

    for strategy in metrics.keys():
        mean_var = np.mean(metrics[strategy]["vars"])
        mean_ret = np.mean(metrics[strategy]["rets"])
        frob_str = (
            f"{np.mean(metrics[strategy]['frob_err']):.6f}"
            if "frob_err" in metrics[strategy]
            else "N/A"
        )
        rmse_str = (
            f"{np.mean(metrics[strategy]['rmse_err']):.6f}"
            if "rmse_err" in metrics[strategy]
            else "N/A"
        )
        print(
            f"{strategy:<15} | {mean_var:<20.15f} | {mean_ret:<20.15f} | {frob_str:<12} | {rmse_str:<12}"
        )

    print("=" * 80)
    print("Conclusion: A lower Mean Variance means the correlation matrix")
    print("successfully guided the portfolio to spread out risk optimally.")

        # -------------------------------------------------------------
    # Plotting
    # -------------------------------------------------------------
    out_dir = Path("data_metals")
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.plot_bar_charts and test_chunks_tick:
        generate_k_min_bar_charts(
            test_prices_raw, 
            available_assets, 
            k_min=args.k_minutes, 
            output_dir=str(out_dir / "asset_picture")
        )

    plot_error_metrics(metrics, out_dir, args)
    plot_returns_and_variance(metrics, out_dir, args, n_test_samples)
    plot_portfolio_weights(metrics, out_dir, args, n_test_samples, available_assets, n_assets)
    plot_extra_analytics(metrics, out_dir, args, n_test_samples)
    prepare_and_plot_paired_heatmaps(metrics, out_dir, args, n_test_samples, available_assets, has_raw_prices, raw_prices_test if has_raw_prices else None, filled_prices_test)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--assets",
        type=str,
        nargs="+",
        default=DEFAULT_ASSETS,
    )
    parser.add_argument("--arrow_path", type=str, default=DEFAULT_ARROW_PATH)
    parser.add_argument("--bar_size", type=str, default=DEFAULT_BAR_SIZE_BACKTEST)
    parser.add_argument("--train_start", type=str, default=BACKTEST_TRAIN_START)
    parser.add_argument("--train_end", type=str, default=BACKTEST_TRAIN_END)
    parser.add_argument("--test_start", type=str, default=BACKTEST_TEST_START)
    parser.add_argument("--test_end", type=str, default=BACKTEST_TEST_END)
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        choices=["Transformer", "GraphTransformer", "SimpleNN"],
    )
    parser.add_argument("--n_metals", type=int, default=DEFAULT_N_METALS)
    parser.add_argument("--n_tenors", type=int, default=DEFAULT_N_TENORS)
    parser.add_argument("--window_size", type=int, default=DEFAULT_WINDOW_SIZE)
    parser.add_argument("--stride", type=int, default=DEFAULT_STRIDE)
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE_BACKTEST)
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default="/rds/general/user/hq122/home/ArticLake_Covar/model_weights/GraphTransformer_20260411_114031_best_model.pt",
        help="Required path to the pre-trained model checkpoint.",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--n_splits", type=int, default=DEFAULT_N_SPLITS, help="Number of K-fold splits within the train window"
    )
    parser.add_argument(
        "--fold_idx",
        type=int,
        default=-1,
        help="Which fold to use as validation (-1 = last / most recent)",
    )
    parser.add_argument("--k_minutes", type=int, default=DEFAULT_K_MINUTES)
    parser.add_argument(
        "--heatmap_stride_minutes",
        type=int,
        default=1,
        help="Stride in minutes for HY correlation heatmap sliding window",
    )
    # Plot control arguments
    parser.add_argument(
        "--plot_bar_charts",
        action="store_true",
        default=True,
        help="Generate K-minute bar charts for assets",
    )
    parser.add_argument(
        "--plot_errors",
        action="store_true",
        default=True,
        help="Generate error plots for covariance predictions",
    )
    parser.add_argument(
        "--plot_returns",
        action="store_true",
        default=True,
        help="Generate returns and portfolio plots",
    )
    parser.add_argument(
        "--plot_weights",
        action="store_true",
        default=True,
        help="Generate portfolio weights plots",
    )
    parser.add_argument(
        "--plot_analytics",
        action="store_true",
        default=True,
        help="Generate extra analytics plots (risk-return, drawdowns, Sharpe)",
    )

    parser.add_argument(
        "--plot_paired_heatmaps",
        action="store_true",
        default=True,
        help="Generate paired heatmaps (HY correlation vs predicted covariance)",
    )
    parser.add_argument(
        "--heatmap_mode",
        type=str,
        default="active_window",
        choices=["all", "active_window"],
        help="Mode for paired heatmaps: 'all' or 'active_window'",
    )
    parser.add_argument(
        "--active_window_k",
        type=int,
        default=5,
        help="Number of steps before and after most active window to show",
    )
    parser.add_argument(
        "--heatmap_font_scale",
        type=float,
        default=1.0,
        help="Font scale factor for heatmap text (adjusts based on number of assets)",
    )
    args = parser.parse_args()
    main(args)
