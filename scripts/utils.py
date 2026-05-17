"""Utilities for Markowitz Minimum Variance Portfolio evaluation."""

import random
import numpy as np
import torch
import sys
import os
import matplotlib.dates as mdates
from pathlib import Path
import logging
from scipy.optimize import minimize

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_portfolio_variance(weights: np.ndarray, cov_matrix: np.ndarray) -> float:
    return float(weights.T @ cov_matrix @ weights)


def compute_portfolio_return(weights: np.ndarray, mean_returns: np.ndarray) -> float:
    return float(weights.T @ mean_returns)


# def get_min_variance_weights(cov_matrix: np.ndarray) -> np.ndarray:
#     """Computes the weights for the Global Minimum Variance Portfolio.

#     Uses the analytical solution w = Σ⁻¹1 / (1ᵀΣ⁻¹1) with pinv for
#     numerical stability. If the resulting weights are extreme (>5x
#     leverage on any asset), falls back to a ridge-regularised solution.
#     """
#     n = cov_matrix.shape[0]
#     if np.any(np.isnan(cov_matrix)) or np.any(np.isinf(cov_matrix)):
#         return np.ones(n) / n

#     def _solve(mat: np.ndarray) -> np.ndarray:
#         inv = np.linalg.pinv(mat)
#         ones = np.ones(n)
#         w = inv @ ones
#         w_sum = ones.T @ inv @ ones
#         if w_sum == 0 or np.isnan(w_sum):
#             return np.ones(n) / n
#         return w / w_sum

#     try:
#         weights = _solve(cov_matrix)
#     except np.linalg.LinAlgError:
#         return np.ones(n) / n

#     # Post-hoc guard: if weights are extreme, fall back to ridge
#     if np.max(np.abs(weights)) > 5.0:
#         ridge = (np.trace(cov_matrix) / n) * 1e-4
#         try:
#             weights = _solve(cov_matrix + np.eye(n) * max(ridge, 1e-12))
#         except np.linalg.LinAlgError:
#             return np.ones(n) / n

#     return weights
def get_min_variance_weights(
    cov_matrix: np.ndarray,
    vol_threshold: float = 1e-5,
    mode: str = "long_only",
    max_leverage: float = 10.0,
) -> np.ndarray:
    """Global minimum variance weights with selectable constraint mode.

    Modes:
        long_only   – bounds [0, 1], sum = 1 (default, long-only GMV)
        short_only  – bounds [-1, 0], sum = -1 (fully short GMV)
        long_short  – bounds [-max_leverage, max_leverage], sum = 1,
                      gross exposure ≤ max_leverage
        unlimited   – analytical solution w ∝ Σ⁻¹1, no bounds
    """
    n = cov_matrix.shape[0]
    weights = np.zeros(n)

    variances = np.diag(cov_matrix)
    live_assets = variances > vol_threshold

    if not np.any(live_assets):
        return np.ones(n) / n

    sub_cov = cov_matrix[np.ix_(live_assets, live_assets)]
    m = sub_cov.shape[0]

    if mode == "unlimited":
        ones = np.ones(m)
        try:
            inv_cov = np.linalg.pinv(sub_cov)
            w_raw = inv_cov @ ones
            denom = ones @ w_raw
            sub_weights = w_raw / denom if abs(denom) > 1e-12 else ones / m
        except np.linalg.LinAlgError:
            sub_weights = ones / m

    elif mode == "short_only":
        x0 = -np.ones(m) / m
        result = minimize(
            fun=lambda w: w @ sub_cov @ w,
            x0=x0,
            method='SLSQP',
            bounds=[(-1.0, 0.0)] * m,
            constraints={'type': 'eq', 'fun': lambda w: w.sum() + 1},
            options={'ftol': 1e-12, 'maxiter': 1000},
        )
        sub_weights = np.minimum(result.x, 0) if result.success else x0

    elif mode == "long_short":
        x0 = np.ones(m) / m
        result = minimize(
            fun=lambda w: w @ sub_cov @ w,
            x0=x0,
            method='SLSQP',
            bounds=[(-max_leverage, max_leverage)] * m,
            constraints=[
                {'type': 'eq',  'fun': lambda w: w.sum() - 1},
                {'type': 'ineq', 'fun': lambda w: max_leverage - np.sum(np.abs(w))},
            ],
            options={'ftol': 1e-12, 'maxiter': 1000},
        )
        sub_weights = result.x if result.success else x0

    else:  # long_only (default)
        x0 = np.ones(m) / m
        result = minimize(
            fun=lambda w: w @ sub_cov @ w,
            x0=x0,
            method='SLSQP',
            bounds=[(0.0, 1.0)] * m,
            constraints={'type': 'eq', 'fun': lambda w: w.sum() - 1},
            options={'ftol': 1e-12, 'maxiter': 1000},
        )
        sub_weights = np.maximum(result.x, 0) if result.success else x0

    weights[live_assets] = sub_weights
    return weights

def get_equal_weights(n: int) -> np.ndarray:
    """Computes equal weights wrapper."""
    return np.ones(n) / n


def generate_price_line_charts(df, targets, output_dir="data_metals/asset_picture"):
    """Generate mid-price line charts for each asset."""
    import matplotlib.pyplot as plt
    logger.info("Generating mid-price line charts...")
    os.makedirs(output_dir, exist_ok=True)

    for target in targets:
        if target not in df.columns:
            logger.warning(f"generate_price_line_charts: target '{target}' NOT found in df.columns, skipping.")
            continue

        mid_price = df[target].dropna()
        if mid_price.empty:
            logger.warning(f"generate_price_line_charts: no data for '{target}' after dropna, skipping.")
            continue

        logger.info(f"  {target}: {len(mid_price)} points, price range [{mid_price.min():.4g}, {mid_price.max():.4g}]")

        fig, ax = plt.subplots(figsize=(14, 6))
        ax.plot(mid_price.index, mid_price.values, linewidth=0.8, color='steelblue')

        ax.set_title(f"Mid Price | {target}", fontsize=12, fontweight='bold')
        ax.set_ylabel("Mid Price")
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M'))
        ax.grid(True, alpha=0.3, linestyle='--')
        fig.autofmt_xdate()

        safe_name = target.replace(" - ", "_").replace(" ", "_")
        plt.tight_layout()
        save_path = os.path.join(output_dir, f"MidPrice_{safe_name}.png")
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
        plt.close(fig)
        logger.info(f"  Saved: {save_path}")

    logger.info(f"Mid-price charts saved to {output_dir}")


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

    num_assets = len(asset_names)
    # Side-by-side layout (1 row, 2 cols): swap width/height from calculate_figure_size
    # so each subplot is roughly square rather than wide-and-flat.
    raw_w, raw_h = calculate_figure_size(num_assets, args.heatmap_font_scale, is_combined=True)
    fig_width, fig_height = raw_w, raw_h
    tick_fontsize, title_fontsize, label_fontsize = calculate_font_sizes(num_assets, args.heatmap_font_scale)
    show_annot = num_assets <= 15

    indices_to_plot = select_indices_to_plot(hy_matrices, args)
    image_paths = []

    for idx in indices_to_plot:
        hy_matrix = hy_matrices[idx]
        cov_matrix = cov_matrices[idx]
        timestamp = timestamps[idx]

        fig, axes = plt.subplots(1, 2, figsize=(fig_width, fig_height))

        ax1 = axes[0]
        sns.heatmap(
            hy_matrix, annot=show_annot, fmt=".2f", cmap='coolwarm',
            vmin=-1, vmax=1, center=0, square=True,
            cbar_kws={'label': 'Correlation', 'shrink': 0.8},
            ax=ax1,
        )
        time_str = timestamp.strftime('%Y-%m-%d %H:%M:%S') if hasattr(timestamp, 'strftime') else str(timestamp)
        ax1.set_title(f"HY Correlation (Ground Truth)\nTime: {time_str}",
                      fontsize=title_fontsize, fontweight='bold')
        ax1.set_xticks(np.arange(num_assets) + 0.5)
        ax1.set_xticklabels(asset_names, rotation=45, ha='right', fontsize=tick_fontsize)
        ax1.set_yticks(np.arange(num_assets) + 0.5)
        ax1.set_yticklabels(asset_names, rotation=0, fontsize=tick_fontsize)

        ax2 = axes[1]
        sns.heatmap(
            cov_matrix, annot=show_annot, fmt=".2f", cmap='coolwarm',
            vmin=-1, vmax=1, center=0, square=True,
            cbar_kws={'label': 'Correlation', 'shrink': 0.8},
            ax=ax2,
        )
        ax2.set_title(f"Model Predicted Correlation\nTime: {time_str}",
                      fontsize=title_fontsize, fontweight='bold')
        ax2.set_xticks(np.arange(num_assets) + 0.5)
        ax2.set_xticklabels(asset_names, rotation=45, ha='right', fontsize=tick_fontsize)
        ax2.set_yticks(np.arange(num_assets) + 0.5)
        ax2.set_yticklabels(asset_names, rotation=0, fontsize=tick_fontsize)

        plt.tight_layout(w_pad=3.0)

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


def generate_gif_from_images(image_paths, output_path, fps=2, loop=0):
    """Stitch a list of PNG paths into an animated GIF using Pillow."""
    from PIL import Image

    if not image_paths:
        logger.warning("No images provided for GIF generation.")
        return

    frames = [Image.open(p).convert("RGBA") for p in image_paths]
    duration_ms = int(1000 / fps)
    frames[0].save(
        output_path,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=loop,
        optimize=True,
    )
    logger.info(f"GIF saved to {output_path} ({len(frames)} frames, {fps} fps)")


def plot_error_metrics(metrics, active_models, out_dir, args):
    import matplotlib.pyplot as plt
    
    if not active_models:
        logger.warning("No active models provided. Skipping error plots.")
        return

    # Use the first active model to print console stats
    primary_model = active_models[0]
    model_frob_errs = np.array(metrics[primary_model].get("frob_err", []))
    
    if len(model_frob_errs) > 0:
        best_idx = np.argmin(model_frob_errs)
        worst_idx = np.argmax(model_frob_errs)
        print(f"\nBest {primary_model} Covariance Prediction at step {best_idx} (Frob Err: {model_frob_errs[best_idx]:.6f})")
        print(f"Worst {primary_model} Covariance Prediction at step {worst_idx} (Frob Err: {model_frob_errs[worst_idx]:.6f})")

    if args.plot_errors:
        fig_err, axes_err = plt.subplots(2, 1, figsize=(12, 10))
        
        for strat in active_models:
            if strat in metrics and "frob_err" in metrics[strat] and len(metrics[strat]["frob_err"]) > 0:
                axes_err[0].plot(metrics[strat]["frob_err"], label=strat, alpha=0.8)
                axes_err[1].plot(metrics[strat]["rmse_err"], label=strat, alpha=0.8)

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


def _make_strategy_colors(strategies):
    """Return a dict mapping strategy name → color using tab10 palette."""
    import matplotlib.pyplot as plt
    fixed = {"ground_truth": "green", "equal_weight": "red"}
    dynamic = [s for s in strategies if s not in fixed]
    cmap = plt.get_cmap("tab10")
    color_map = {**fixed}
    for i, s in enumerate(dynamic):
        color_map[s] = cmap(i % 10)
    return color_map


def plot_returns_and_variance(metrics, active_models, out_dir, args, n_test_samples):
    import matplotlib.pyplot as plt
    if not args.plot_returns:
        return
    if n_test_samples <= 0:
        logger.warning("Skipping returns and portfolio plots - no data available.")
        return

    all_strategies = ["ground_truth"] + active_models + ["equal_weight"]
    valid_strategies = [k for k in all_strategies
                        if k in metrics and isinstance(metrics[k], dict)
                        and "rets" in metrics[k] and len(metrics[k]["rets"]) > 0]
    colors = _make_strategy_colors(valid_strategies)

    fig, axes = plt.subplots(2, 1, figsize=(12, 10))

    for strategy in valid_strategies:
        rets = np.array(metrics[strategy]["rets"])
        cum_rets = np.cumprod(1 + rets) - 1
        axes[0].plot(cum_rets, label=strategy, color=colors[strategy])

    axes[0].set_title("Cumulative Portfolio Returns Out-of-Sample")
    axes[0].set_ylabel("Cumulative Return")
    axes[0].set_xlabel("Test Steps")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    for strategy in valid_strategies:
        axes[1].plot(metrics[strategy]["vars"], label=strategy,
                     color=colors[strategy], alpha=0.7)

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


def plot_portfolio_weights(metrics, active_models, out_dir, args, n_test_samples, available_assets, n_assets):
    import matplotlib.pyplot as plt
    if not args.plot_weights:
        return
    if n_test_samples <= 0:
        logger.warning("Skipping portfolio weights plots - no data available.")
        return

    all_strategies = ["ground_truth"] + active_models + ["equal_weight"]
    valid_strategies = [k for k in all_strategies
                        if k in metrics and isinstance(metrics[k], dict) and "weights" in metrics[k] and len(metrics[k]["weights"]) > 0]

    for strategy in valid_strategies:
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


def plot_extra_analytics(metrics, active_models, out_dir, args, n_test_samples):
    import matplotlib.pyplot as plt
    import pandas as pd
    if not args.plot_analytics:
        return
    if n_test_samples <= 0:
        logger.warning("Skipping extra analytics plots - no data available.")
        return

    all_strategies = ["ground_truth"] + active_models + ["equal_weight"]
    valid_strategies = [k for k in all_strategies
                        if k in metrics and isinstance(metrics[k], dict)
                        and "rets" in metrics[k] and len(metrics[k]["rets"]) > 0]
    if not valid_strategies:
        logger.warning("No valid strategies with return data; skipping extra analytics.")
        return

    colors = _make_strategy_colors(valid_strategies)

    fig_extra, axes_extra = plt.subplots(3, 1, figsize=(12, 16))

    # Panel 1: Risk-Return scatter
    for strategy in valid_strategies:
        mean_var = np.mean(metrics[strategy]["vars"])
        mean_ret = np.mean(metrics[strategy]["rets"])
        axes_extra[0].scatter(mean_var, mean_ret, label=strategy,
                              color=colors[strategy], s=100)
        axes_extra[0].text(mean_var, mean_ret * 1.05, f" {strategy}",
                           fontsize=10, verticalalignment="bottom")
    axes_extra[0].set_title("Risk-Return Trade-off")
    axes_extra[0].set_xlabel("Mean Variance (Risk)")
    axes_extra[0].set_ylabel("Mean Return")
    axes_extra[0].grid(True, alpha=0.3)

    # Panel 2: Drawdowns
    for strategy in valid_strategies:
        rets = np.array(metrics[strategy]["rets"])
        wealth = np.cumprod(1 + rets)
        peak = np.maximum.accumulate(wealth)
        drawdown = (wealth - peak) / peak
        axes_extra[1].plot(drawdown, label=strategy, color=colors[strategy], alpha=0.7)
    axes_extra[1].set_title("Portfolio Drawdowns Over Time")
    axes_extra[1].set_ylabel("Drawdown")
    axes_extra[1].set_xlabel("Test Steps")
    axes_extra[1].legend()
    axes_extra[1].grid(True, alpha=0.3)

    # Panel 3: Rolling Sharpe — use any valid strategy to derive window size
    n_rets = len(metrics[valid_strategies[0]]["rets"])
    rolling_window = min(50, n_rets // 2 + 1)
    if rolling_window > 2:
        for strategy in valid_strategies:
            rets = np.array(metrics[strategy]["rets"])
            rolling_rets = pd.Series(rets).rolling(window=rolling_window).mean().values
            rolling_std = pd.Series(rets).rolling(window=rolling_window).std().values
            rolling_sharpe = np.where(rolling_std > 1e-8, rolling_rets / rolling_std, np.nan)
            axes_extra[2].plot(rolling_sharpe, label=strategy, color=colors[strategy], alpha=0.7)
        axes_extra[2].set_title(f"Rolling Sharpe Ratio ({rolling_window} steps)")
        axes_extra[2].set_ylabel("Sharpe Ratio")
        axes_extra[2].set_xlabel("Test Steps")
        axes_extra[2].legend()
        axes_extra[2].grid(True, alpha=0.3)
    else:
        axes_extra[2].text(0.5, 0.5, "Not enough data for rolling Sharpe",
                           ha="center", va="center", transform=axes_extra[2].transAxes)

    plt.tight_layout()
    plot_extra_path = out_dir / "extra_analytics.png"
    plt.savefig(plot_extra_path)
    logger.info(f"Saved extra analytics plots to {plot_extra_path}")
    plt.close(fig_extra)


def analyze_matrix_activity(hy_matrices, out_dir, threshold=0.15):
    """
    Analyze how many of the Ground Truth HY correlation matrices are "active".
    """
    import logging
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns
    import os
    logger = logging.getLogger(__name__)

    if not hy_matrices:
        logger.warning("No matrices provided for activity analysis.")
        return

    n_assets = hy_matrices[0].shape[0]
    mask = ~np.eye(n_assets, dtype=bool)

    max_activities = []
    for mat in hy_matrices:
        off_diag = np.abs(mat[mask])
        if len(off_diag) > 0:
            max_activities.append(np.max(off_diag))
        else:
            max_activities.append(0)

    max_activities = np.array(max_activities)

    is_active = max_activities > threshold
    active_count = np.sum(is_active)
    total_count = len(max_activities)

    active_ratio = active_count / total_count
    inactive_ratio = 1 - active_ratio

    logger.info(f"Activity Analysis: {active_count}/{total_count} ({active_ratio*100:.2f}%) windows are active (> {threshold} max corr).")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].pie([active_ratio, inactive_ratio],
                labels=['Active (Strong Corr)', 'Inactive (Identity-like)'],
                autopct='%1.1f%%', colors=['#ff9999', '#66b3ff'], startangle=90)
    axes[0].set_title(f"Active vs Inactive Windows\n(Threshold: Max Corr > {threshold})")

    sns.histplot(max_activities, bins=50, ax=axes[1], color='purple', kde=True)
    axes[1].axvline(threshold, color='red', linestyle='--', label=f'Threshold ({threshold})')
    axes[1].set_title("Distribution of Max Off-Diagonal Correlation")
    axes[1].set_xlabel("Max Absolute Correlation")
    axes[1].set_ylabel("Frequency")
    axes[1].legend()

    axes[2].plot(max_activities, color='teal', alpha=0.7, linewidth=1)
    axes[2].axhline(threshold, color='red', linestyle='--', label='Threshold')
    axes[2].set_title("Maximum Correlation Over Time (Test Steps)")
    axes[2].set_xlabel("Time Step")
    axes[2].set_ylabel("Max Correlation")
    axes[2].legend()

    plt.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    save_path = os.path.join(out_dir, "matrix_activity_analysis.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved activity analysis plot to {save_path}")


def diagnose_prediction_dynamics(predicted_corrs):
    """
    Check if the predicted correlation matrices are changing over time.
    """
    import numpy as np
    import logging

    logger = logging.getLogger(__name__)

    if len(predicted_corrs) < 2:
        logger.warning("Not enough predicted matrices to analyze dynamics.")
        return

    preds = np.array(predicted_corrs)
    T, N, _ = preds.shape

    std_over_time = np.std(preds, axis=0)
    mean_std = np.mean(std_over_time)
    max_std = np.max(std_over_time)

    step_diffs = []
    for i in range(1, T):
        diff = np.linalg.norm(preds[i] - preds[i-1], ord='fro')
        step_diffs.append(diff)

    mean_step_diff = np.mean(step_diffs)
    max_step_diff = np.max(step_diffs)

    print("\n" + "="*60)
    print("DIAGNOSTIC: PREDICTION DYNAMICS ANALYSIS")
    print("="*60)
    print(f"Number of predicted matrices:      {T}")
    print(f"Mean element-wise STD over time:   {mean_std:.8f}")
    print(f"Max element-wise STD over time:    {max_std:.8f}")
    print(f"Mean step-to-step Frobenius diff:  {mean_step_diff:.8f}")
    print(f"Max step-to-step Frobenius diff:   {max_step_diff:.8f}")
    print("-" * 60)

    if mean_std < 1e-4:
        print("VERDICT: MODE COLLAPSE DETECTED.")
        print("The outputs are virtually static. The model has learned to output ")
        print("the training set's unconditional mean instead of dynamic relations.")
    else:
        print("VERDICT: PREDICTIONS ARE DYNAMIC.")
        print("The matrices are changing. If they look identical in heatmaps, ")
        print("it is likely a visual scaling issue (vmin/vmax too wide).")
    print("="*60 + "\n")