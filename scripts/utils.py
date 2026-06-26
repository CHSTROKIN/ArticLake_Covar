"""Utilities for Markowitz Minimum Variance Portfolio evaluation."""

import random
import numpy as np
import torch
import sys
import os
import matplotlib.dates as mdates
from pathlib import Path
import logging
import cvxpy as cp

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

    Solved as a convex QP via CVXPY (Clarabel). The covariance is symmetrised
    and ridge-regularised before being wrapped in cp.psd_wrap so the solver
    treats it as exactly PSD even when numerical noise pushes it slightly
    indefinite.

    Modes:
        long_only   – bounds [0, 1], sum = 1
        short_only  – bounds [-1, 0], sum = -1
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
        weights[live_assets] = sub_weights
        return weights

    sub_cov_sym = 0.5 * (sub_cov + sub_cov.T)
    ridge = max(np.trace(sub_cov_sym) / m, 1e-12) * 1e-10
    sub_cov_sym = sub_cov_sym + np.eye(m) * ridge
    Sigma = cp.psd_wrap(sub_cov_sym)

    w = cp.Variable(m)
    objective = cp.Minimize(cp.quad_form(w, Sigma))

    if mode == "short_only":
        constraints = [w >= -1.0, w <= 0.0, cp.sum(w) == -1.0]
        fallback = -np.ones(m) / m
        post = lambda x: np.minimum(x, 0.0)
    elif mode == "long_short":
        constraints = [
            w >= -max_leverage,
            w <= max_leverage,
            cp.sum(w) == 1.0,
            cp.norm1(w) <= max_leverage,
        ]
        fallback = np.ones(m) / m
        post = lambda x: x
    else:  # long_only (default)
        constraints = [w >= 0.0, w <= 1.0, cp.sum(w) == 1.0]
        fallback = np.ones(m) / m
        post = lambda x: np.maximum(x, 0.0)

    try:
        cp.Problem(objective, constraints).solve(solver=cp.CLARABEL)
        sub_weights = post(w.value) if w.value is not None else fallback
    except (cp.error.SolverError, cp.error.DCPError):
        sub_weights = fallback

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

        colors, styles = _make_strategy_styles(active_models)
        for strat in active_models:
            if strat in metrics and "frob_err" in metrics[strat] and len(metrics[strat]["frob_err"]) > 0:
                axes_err[0].plot(metrics[strat]["frob_err"], label=strat, alpha=0.8,
                                 color=colors[strat], linestyle=styles[strat])
                axes_err[1].plot(metrics[strat]["rmse_err"], label=strat, alpha=0.8,
                                 color=colors[strat], linestyle=styles[strat])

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


def _distinct_palette(n):
    """Return n visually distinct RGBA colors.

    Combines tab20 + tab20b + tab20c (60 strong, well-separated colors). If more
    than 60 are needed, falls back to evenly-spaced samples of nipy_spectral so
    the colors stay maximally spread for the actual count.
    """
    import matplotlib.pyplot as plt
    base = []
    for name in ("tab20", "tab20b", "tab20c"):
        cmap = plt.get_cmap(name)
        base.extend(cmap(i) for i in range(cmap.N))
    if n > len(base):
        spec = plt.get_cmap("nipy_spectral")
        return [spec(i / max(n - 1, 1)) for i in range(n)]
    return base[:n]


def _make_strategy_styles(strategies):
    """Return (color_map, style_map) for clearly distinguishable lines.

    Each dynamic strategy gets a distinct color from a 60-color palette plus a
    rotating linestyle, so even strategies whose colors land close together
    remain separable by their dash pattern. ground_truth/equal_weight keep
    their conventional green/red solid lines.
    """
    fixed_colors = {"ground_truth": "green", "equal_weight": "red"}
    fixed_styles = {"ground_truth": "-", "equal_weight": "-"}
    dynamic = [s for s in strategies if s not in fixed_colors]
    palette = _distinct_palette(len(dynamic))
    linestyles = ["-", "--", "-.", ":"]
    color_map = {**fixed_colors}
    style_map = {**fixed_styles}
    for i, s in enumerate(dynamic):
        color_map[s] = palette[i]
        style_map[s] = linestyles[i % len(linestyles)]
    return color_map, style_map


def _make_strategy_colors(strategies):
    """Backward-compatible wrapper returning only the color map."""
    return _make_strategy_styles(strategies)[0]


def plot_returns_and_variance(metrics, active_models, out_dir, args, n_test_samples, timestamps=None):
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
    colors, styles = _make_strategy_styles(valid_strategies)

    fig, axes = plt.subplots(2, 1, figsize=(12, 10))

    use_dates = timestamps is not None and len(timestamps) > 0

    for strategy in valid_strategies:
        rets = np.array(metrics[strategy]["rets"])
        # rets are per-step portfolio returns in bps; accumulate additively so
        # the curve stays in bps (geometric cumprod would treat 5 bps as +500%).
        cum_rets = np.cumsum(rets)
        x = timestamps if use_dates else range(len(cum_rets))
        axes[0].plot(x, cum_rets, label=strategy, color=colors[strategy],
                     linestyle=styles[strategy])

    axes[0].set_title("Cumulative Portfolio P&L Out-of-Sample")
    axes[0].set_ylabel("Cumulative Return (bps)")
    axes[0].set_xlabel("Date" if use_dates else "Test Steps")
    axes[0].grid(True, alpha=0.3)

    for strategy in valid_strategies:
        x = timestamps if use_dates else range(len(metrics[strategy]["vars"]))
        axes[1].plot(x, metrics[strategy]["vars"], label=strategy,
                     color=colors[strategy], linestyle=styles[strategy], alpha=0.7)

    axes[1].set_title("Portfolio Variance (Risk) Out-of-Sample")
    axes[1].set_ylabel("Variance (bps²)")
    axes[1].set_xlabel("Date" if use_dates else "Test Steps")
    axes[1].grid(True, alpha=0.3)

    if use_dates:
        for ax in axes:
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
        fig.autofmt_xdate()

    # Pin both legends to the same explicit, out-of-axes location so the two
    # panels stay visually consistent. The default loc="best" let matplotlib
    # choose independently per axis, dropping the P&L legend into the middle of
    # the curves while the variance legend sat in a clean corner.
    for ax in axes:
        ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8,
                  framealpha=0.9)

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

    colors, styles = _make_strategy_styles(valid_strategies)
    _markers = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">"]

    fig_extra, axes_extra = plt.subplots(3, 1, figsize=(12, 16))

    # Panel 1: Risk-Return scatter
    # Strategies cluster tightly in (risk, return) space, so no inline text is
    # drawn on the plot — each strategy is a single dot with a distinct
    # color+marker and is identified solely via the legend on the right.
    for i, strategy in enumerate(valid_strategies):
        mean_var = np.mean(metrics[strategy]["vars"])
        mean_ret = np.mean(metrics[strategy]["rets"])
        axes_extra[0].scatter(mean_var, mean_ret, label=strategy,
                              color=colors[strategy], marker=_markers[i % len(_markers)], s=100)

    axes_extra[0].set_title("Risk-Return Trade-off")
    axes_extra[0].set_xlabel("Mean Variance (Risk, bps²)")
    axes_extra[0].set_ylabel("Mean Return (bps)")
    axes_extra[0].grid(True, alpha=0.3)
    axes_extra[0].legend(loc="center left", bbox_to_anchor=(1.01, 0.5),
                         fontsize=8, framealpha=0.9)

    # Panel 2: Drawdowns
    # rets are per-step bps returns; build an additive bps equity curve and
    # measure drawdown as bps below the running peak. (Geometric cumprod would
    # explode since 5 bps is stored as 5.0, not 0.0005; a relative drawdown is
    # also ill-defined once the equity curve crosses zero.)
    for strategy in valid_strategies:
        rets = np.array(metrics[strategy]["rets"])
        equity = np.cumsum(rets)
        peak = np.maximum.accumulate(equity)
        drawdown = equity - peak
        axes_extra[1].plot(drawdown, label=strategy, color=colors[strategy],
                           linestyle=styles[strategy], alpha=0.7)
    axes_extra[1].set_title("Portfolio Drawdowns Over Time")
    axes_extra[1].set_ylabel("Drawdown (bps)")
    axes_extra[1].set_xlabel("Test Steps")
    axes_extra[1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5),
                         fontsize=8, framealpha=0.9)
    axes_extra[1].grid(True, alpha=0.3)

    # Panel 3: Rolling per-step Sharpe ratio = rolling mean(ret) / rolling std(ret).
    #
    # The window is a fixed `sharpe_window` (default 50), NOT the old adaptive
    # min(50, n_rets//2+1) magic value. Unlike the cumulative drawdown panel
    # (defined from step 0), a rolling statistic needs a warm-up; requiring a
    # full 50-point window would blank out the first 49 steps and leave this
    # panel misaligned with the panels above. We instead use an expanding
    # warm-up via `min_periods`: early steps use however many points are
    # available (>= min_periods) and the estimate converges to the true
    # `sharpe_window`-step value once enough data accrues. This is why drawdown
    # spans every step while a *windowed* Sharpe legitimately starts a few
    # steps in.
    n_rets = len(metrics[valid_strategies[0]]["rets"])
    sharpe_window = int(getattr(args, "sharpe_window", 50))
    sharpe_window = max(2, min(sharpe_window, n_rets))
    # Don't trust a Sharpe built from a tiny sample: require a sensible floor of
    # observations (~window/5, at least 5) before drawing the first point.
    min_periods = max(5, sharpe_window // 5)
    min_periods = min(min_periods, sharpe_window)

    if n_rets >= min_periods:
        steps = np.arange(n_rets)
        for strategy in valid_strategies:
            rets = pd.Series(np.asarray(metrics[strategy]["rets"], dtype=float))
            roll = rets.rolling(window=sharpe_window, min_periods=min_periods)
            roll_mean = roll.mean()
            roll_std = roll.std()
            rolling_sharpe = (roll_mean / roll_std).where(roll_std > 1e-8).to_numpy()
            axes_extra[2].plot(steps, rolling_sharpe, label=strategy, color=colors[strategy],
                               linestyle=styles[strategy], alpha=0.7)
        axes_extra[2].set_title(
            f"Rolling Sharpe Ratio (per step, window={sharpe_window}, "
            f"warm-up min_periods={min_periods})"
        )
        axes_extra[2].set_ylabel("Sharpe Ratio (per step)")
        axes_extra[2].set_xlabel("Test Steps")
        # Pin x-limits to the full test range so this panel aligns with the
        # drawdown panel above instead of starting wherever the window warms up.
        axes_extra[2].set_xlim(0, max(1, n_rets - 1))
        axes_extra[2].legend(loc="center left", bbox_to_anchor=(1.01, 0.5),
                             fontsize=8, framealpha=0.9)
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


def plot_variance_diagnostics(vp, vt, available_assets, out_dir, args, timestamps=None):
    """Diagnostic plots for VariancePredictor quality.

    Produces three files in out_dir:
        variance_timeseries.png   — per-asset true vs pred vol time series grid
        variance_scatter.png      — log-log scatter true vs pred, colored by asset
        variance_bias_analysis.png — relative error over time, per-asset RMSE bar,
                                     log(pred/true) histogram
    """
    import matplotlib.pyplot as plt
    import math

    if not getattr(args, "plot_variance_diagnostics", True):
        return
    if vp is None or vt is None or len(vp) == 0:
        logger.warning("plot_variance_diagnostics: no vol prediction data, skipping.")
        return

    n_assets = len(available_assets)
    per_asset_rmse = np.sqrt(np.nanmean((vp - vt) ** 2, axis=0))

    use_dates = timestamps is not None and len(timestamps) == len(vt)

    # ── File 1: variance_timeseries.png ──────────────────────────────────────
    n_cols = math.ceil(math.sqrt(n_assets))
    n_rows = math.ceil(n_assets / n_cols)
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(n_cols * 4, min(n_rows * 2.5, 60)),
        squeeze=False,
    )
    x = timestamps if use_dates else range(len(vt))
    for j in range(n_assets):
        row, col = divmod(j, n_cols)
        ax = axes[row][col]
        ax.plot(x, vt[:, j], color="steelblue", linewidth=0.8, label="true")
        ax.plot(x, vp[:, j], color="darkorange", linewidth=0.8, label="pred")
        ax.set_title(f"{available_assets[j]}\nRMSE={per_asset_rmse[j]:.3e}", fontsize=7, pad=2)
        ax.tick_params(labelsize=6)
        ax.grid(True, alpha=0.3, linestyle="--")
        if use_dates:
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    for j in range(n_assets, n_rows * n_cols):
        row, col = divmod(j, n_cols)
        axes[row][col].set_visible(False)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", fontsize=8, framealpha=0.9)
    fig.suptitle("Variance Predictor: True vs Predicted Vol Over Time", fontsize=10, y=1.005)
    if use_dates:
        fig.autofmt_xdate()
    plt.tight_layout()
    plt.savefig(out_dir / "variance_timeseries.png", dpi=100, bbox_inches="tight")
    plt.close(fig)

    # ── File 2: variance_scatter.png ─────────────────────────────────────────
    cmap = plt.get_cmap("tab20")
    fig, ax = plt.subplots(figsize=(8, 7))
    for j in range(n_assets):
        xj, yj = vt[:, j], vp[:, j]
        mask = np.isfinite(xj) & np.isfinite(yj) & (xj > 0) & (yj > 0)
        if mask.sum() < 2:
            continue
        color = cmap(j % 20)
        ss_res = np.sum((yj[mask] - xj[mask]) ** 2)
        ss_tot = np.sum((xj[mask] - xj[mask].mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 1e-20 else float("nan")
        ax.scatter(xj[mask], yj[mask], s=4, alpha=0.4, color=color,
                   label=f"{available_assets[j]} R²={r2:.2f}")
    all_vals = np.concatenate([vt.ravel(), vp.ravel()])
    finite_pos = all_vals[np.isfinite(all_vals) & (all_vals > 0)]
    if len(finite_pos):
        lo, hi = finite_pos.min(), finite_pos.max()
        ax.plot([lo, hi], [lo, hi], "r-", linewidth=1.5, label="y=x (perfect)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("True Vol (realized)", fontsize=9)
    ax.set_ylabel("Predicted Vol", fontsize=9)
    ax.grid(True, alpha=0.3, which="both", linestyle="--")
    mask_all = np.isfinite(vt) & np.isfinite(vp) & (vt > 0) & (vp > 0)
    if mask_all.sum() >= 2:
        ss_res = np.sum((vp[mask_all] - vt[mask_all]) ** 2)
        ss_tot = np.sum((vt[mask_all] - vt[mask_all].mean()) ** 2)
        overall_r2 = 1 - ss_res / ss_tot if ss_tot > 1e-20 else float("nan")
        mean_log_ratio = np.mean(np.log(vp[mask_all] / vt[mask_all]))
        ax.annotate(
            f"Overall R²={overall_r2:.3f}\nMean log(pred/true)={mean_log_ratio:+.3f}",
            xy=(0.04, 0.96), xycoords="axes fraction", fontsize=8, va="top",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8),
        )
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=6,
              framealpha=0.9, markerscale=2, ncol=max(1, n_assets // 20))
    ax.set_title("Variance Predictor: Scatter (True vs Predicted)", fontsize=10)
    plt.tight_layout()
    plt.savefig(out_dir / "variance_scatter.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    # ── File 3: variance_bias_analysis.png ───────────────────────────────────
    fig, axes = plt.subplots(3, 1, figsize=(12, 13))
    mask_t = (vt > 0) & np.isfinite(vt) & np.isfinite(vp)
    rel_err = np.where(mask_t, (vp - vt) / vt, np.nan)
    mean_rel = np.nanmean(rel_err, axis=1)
    std_rel = np.nanstd(rel_err, axis=1)
    steps = timestamps if (use_dates and len(timestamps) == len(mean_rel)) else np.arange(len(mean_rel))
    axes[0].plot(steps, mean_rel, color="steelblue", linewidth=1.0, label="Mean rel error")
    axes[0].fill_between(steps, mean_rel - std_rel, mean_rel + std_rel,
                         alpha=0.25, color="steelblue", label="±1 std")
    axes[0].axhline(0, color="red", linewidth=0.8, linestyle="--")
    axes[0].set_title("Relative Error Over Time: (pred - true) / true", fontsize=10)
    axes[0].set_xlabel("Date" if use_dates else "Test Step")
    axes[0].set_ylabel("Relative Error")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3, linestyle="--")
    if use_dates and len(timestamps) == len(mean_rel):
        axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
        fig.autofmt_xdate()

    sort_idx = np.argsort(per_asset_rmse)[::-1]
    sorted_names = [available_assets[i] for i in sort_idx]
    sorted_rmse = per_asset_rmse[sort_idx]
    bar_width = max(0.3, min(0.8, 20 / max(len(available_assets), 1)))
    axes[1].bar(np.arange(len(sorted_rmse)), sorted_rmse, width=bar_width,
                color="steelblue", alpha=0.8)
    axes[1].set_xticks(np.arange(len(sorted_names)))
    axes[1].set_xticklabels(sorted_names, rotation=45, ha="right",
                             fontsize=max(5, 9 - len(sorted_names) // 8))
    axes[1].set_title("Per-Asset Vol RMSE (sorted descending)", fontsize=10)
    axes[1].set_ylabel("RMSE")
    axes[1].grid(True, alpha=0.3, axis="y", linestyle="--")

    mask_pos = (vt > 0) & (vp > 0) & np.isfinite(vt) & np.isfinite(vp)
    log_ratio = np.log(vp[mask_pos] / vt[mask_pos]).ravel()
    if len(log_ratio) > 0:
        axes[2].hist(log_ratio, bins=60, color="mediumseagreen", alpha=0.8, edgecolor="none")
        axes[2].axvline(0, color="red", linewidth=1.2, linestyle="--", label="Unbiased (0)")
        axes[2].axvline(log_ratio.mean(), color="navy", linewidth=1.2,
                        label=f"Mean={log_ratio.mean():+.3f}")
        axes[2].set_title(
            "Distribution of log(pred/true)  [0=unbiased, +ve=over-prediction]", fontsize=10
        )
        axes[2].set_xlabel("log(pred vol / true vol)")
        axes[2].set_ylabel("Count")
        axes[2].legend(fontsize=8)
        axes[2].grid(True, alpha=0.3, linestyle="--")
    else:
        axes[2].text(0.5, 0.5, "No valid (pred, true) pairs for log-ratio",
                     ha="center", va="center", transform=axes[2].transAxes)

    fig.suptitle("Variance Predictor Bias Analysis", fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_dir / "variance_bias_analysis.png", dpi=100, bbox_inches="tight")
    plt.close(fig)

    logger.info(
        f"Saved variance diagnostics → {out_dir}/variance_timeseries.png, "
        "variance_scatter.png, variance_bias_analysis.png"
    )


def plot_variance_diagnostics_all_modes(all_preds: dict, vt: np.ndarray, available_assets: list, out_dir, args):
    """Combined diagnostic plots comparing multiple vol prediction modes on the same axes.

    Args:
        all_preds : {mode_name: np.ndarray (N, n_assets)} — predictions per mode
        vt        : np.ndarray (N, n_assets) — shared ground-truth vol
        available_assets: list of asset name strings
        out_dir   : Path or str — output directory
        args      : argparse namespace (reads plot_variance_diagnostics flag)

    Produces three files in out_dir:
        variance_timeseries_all.png   — per-asset grid, true + all mode preds overlaid
        variance_scatter_all.png      — log-log scatter, one cloud per mode
        variance_bias_all.png         — relative-error time series, grouped RMSE bars,
                                        overlaid log(pred/true) histograms
    """
    import matplotlib.pyplot as plt
    import math

    if not getattr(args, "plot_variance_diagnostics", True):
        return
    if not all_preds or vt is None or len(vt) == 0:
        logger.warning("plot_variance_diagnostics_all_modes: no data, skipping.")
        return

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    modes = list(all_preds.keys())
    n_assets = len(available_assets)

    # Fixed color palette per mode — consistent across all three plots
    _palette = {
        "oracle":                   ("green",     "o"),
        "historical":               ("gray",      "s"),
        "variance_predictor":       ("darkorange", "^"),
        "joint_variance_predictor": ("mediumpurple", "D"),
    }
    def _style(mode):
        return _palette.get(mode, ("steelblue", "x"))

    # ── Plot 1: timeseries grid ───────────────────────────────────────────────
    n_cols = math.ceil(math.sqrt(n_assets))
    n_rows = math.ceil(n_assets / n_cols)
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(n_cols * 4, min(n_rows * 2.8, 70)),
        squeeze=False,
    )
    for j in range(n_assets):
        row, col = divmod(j, n_cols)
        ax = axes[row][col]
        ax.plot(vt[:, j], color="steelblue", linewidth=1.0, label="true", zorder=3)
        rmse_parts = []
        for mode in modes:
            vp = all_preds[mode]
            color, _ = _style(mode)
            rmse_j = np.sqrt(np.nanmean((vp[:, j] - vt[:, j]) ** 2))
            ax.plot(vp[:, j], color=color, linewidth=0.7, alpha=0.85, label=mode)
            rmse_parts.append(f"{mode}={rmse_j:.2e}")
        ax.set_title(f"{available_assets[j]}", fontsize=7, pad=2)
        ax.set_xlabel("\n".join(rmse_parts), fontsize=5.5)
        ax.tick_params(labelsize=6)
        ax.grid(True, alpha=0.3, linestyle="--")
    for j in range(n_assets, n_rows * n_cols):
        row, col = divmod(j, n_cols)
        axes[row][col].set_visible(False)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", fontsize=8, framealpha=0.9)
    fig.suptitle("True vs Predicted Vol — all modes", fontsize=11, y=1.002)
    plt.tight_layout()
    plt.savefig(out_dir / "variance_timeseries_all.png", dpi=100, bbox_inches="tight")
    plt.close(fig)

    # ── Plot 2: scatter (log-log), one cloud per mode ─────────────────────────
    fig, ax = plt.subplots(figsize=(8, 7))
    all_vals = [vt]
    for mode in modes:
        vp = all_preds[mode]
        color, marker = _style(mode)
        mask = np.isfinite(vt) & np.isfinite(vp) & (vt > 0) & (vp > 0)
        if mask.sum() < 2:
            continue
        ss_res = np.sum((vp[mask] - vt[mask]) ** 2)
        ss_tot = np.sum((vt[mask] - vt[mask].mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 1e-20 else float("nan")
        ax.scatter(vt[mask], vp[mask], s=3, alpha=0.35, color=color, marker=marker,
                   label=f"{mode}  R²={r2:.3f}")
        all_vals.append(vp)
    finite_pos = np.concatenate([v.ravel() for v in all_vals])
    finite_pos = finite_pos[np.isfinite(finite_pos) & (finite_pos > 0)]
    if len(finite_pos):
        lo, hi = finite_pos.min(), finite_pos.max()
        ax.plot([lo, hi], [lo, hi], "r-", linewidth=1.5, label="y=x (perfect)", zorder=5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("True Vol (realized)", fontsize=9)
    ax.set_ylabel("Predicted Vol", fontsize=9)
    ax.set_title("Scatter: True vs Predicted Vol — all modes", fontsize=10)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9, markerscale=2)
    ax.grid(True, alpha=0.3, which="both", linestyle="--")
    plt.tight_layout()
    plt.savefig(out_dir / "variance_scatter_all.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    # ── Plot 3: bias analysis ─────────────────────────────────────────────────
    fig, axes = plt.subplots(3, 1, figsize=(13, 14))

    # Panel A: mean relative error over time per mode
    for mode in modes:
        vp = all_preds[mode]
        color, _ = _style(mode)
        mask_t = (vt > 0) & np.isfinite(vt) & np.isfinite(vp)
        rel_err = np.where(mask_t, (vp - vt) / vt, np.nan)
        mean_rel = np.nanmean(rel_err, axis=1)
        axes[0].plot(mean_rel, color=color, linewidth=1.0, alpha=0.85, label=mode)
    axes[0].axhline(0, color="red", linewidth=0.8, linestyle="--")
    axes[0].set_title("Mean Relative Error Over Time: (pred − true) / true", fontsize=10)
    axes[0].set_xlabel("Test Step")
    axes[0].set_ylabel("Relative Error")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3, linestyle="--")

    # Panel B: grouped per-asset RMSE bar chart
    x = np.arange(n_assets)
    bar_w = 0.8 / max(len(modes), 1)
    for k, mode in enumerate(modes):
        vp = all_preds[mode]
        rmse_per_asset = np.sqrt(np.nanmean((vp - vt) ** 2, axis=0))
        color, _ = _style(mode)
        offset = (k - len(modes) / 2 + 0.5) * bar_w
        axes[1].bar(x + offset, rmse_per_asset, width=bar_w, color=color,
                    alpha=0.8, label=mode)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(
        available_assets, rotation=45, ha="right",
        fontsize=max(5, 9 - n_assets // 8),
    )
    axes[1].set_title("Per-Asset Vol RMSE by Mode", fontsize=10)
    axes[1].set_ylabel("RMSE")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3, axis="y", linestyle="--")

    # Panel C: overlaid log(pred/true) histograms
    for mode in modes:
        vp = all_preds[mode]
        color, _ = _style(mode)
        mask_pos = (vt > 0) & (vp > 0) & np.isfinite(vt) & np.isfinite(vp)
        log_ratio = np.log(vp[mask_pos] / vt[mask_pos]).ravel()
        if len(log_ratio) == 0:
            continue
        axes[2].hist(log_ratio, bins=60, color=color, alpha=0.45, edgecolor="none",
                     label=f"{mode}  mean={log_ratio.mean():+.3f}")
    axes[2].axvline(0, color="red", linewidth=1.2, linestyle="--", label="Unbiased (0)")
    axes[2].set_title("log(pred / true) Distribution  [0 = unbiased, +ve = over-prediction]", fontsize=10)
    axes[2].set_xlabel("log(pred vol / true vol)")
    axes[2].set_ylabel("Count")
    axes[2].legend(fontsize=8)
    axes[2].grid(True, alpha=0.3, linestyle="--")

    fig.suptitle("Variance Predictor Bias Analysis — all modes", fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_dir / "variance_bias_all.png", dpi=100, bbox_inches="tight")
    plt.close(fig)

    logger.info(
        f"Saved combined variance diagnostics → {out_dir}/variance_timeseries_all.png, "
        "variance_scatter_all.png, variance_bias_all.png"
    )