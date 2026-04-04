"""Backtest script for Markowitz Minimum Variance Portfolio evaluation."""

import argparse
import logging
import random
import numpy as np
import pandas as pd
import torch
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data import (
    MetalDataFetcher,
    DataProcessor,
    create_dataloaders,
    ArrowDataFetcher,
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
from src.training import Trainer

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


def main(args):
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    # Data fetching — stream and concatenate resampled bars
    logger.info("Streaming and concatenating resampled bars from Arrow files...")
    fetcher = ArrowDataFetcher(
        data_path=args.arrow_path, bar_size=args.bar_size, max_tenors=args.n_tenors
    )

    processor = DataProcessor(window_size=args.window_size, stride=args.stride)

    # ------------------ Train Data Fetching (For baselines) ------------------
    logger.info(f"Fetching train data from {args.train_start} to {args.train_end}...")
    train_chunks = []
    for chunk in fetcher.iter_merged_prices(start_date=args.train_start, end_date=args.train_end):
        train_chunks.append(chunk)

    if not train_chunks:
        raise ValueError("No train data produced from streaming.")

    train_prices = pd.concat(train_chunks)
    train_prices = train_prices[~train_prices.index.duplicated(keep="last")].sort_index()

    available_assets = [col for col in args.assets if col in train_prices.columns]
    if not available_assets:
        for asset in args.assets:
            matched_cols = [c for c in train_prices.columns if c.startswith(f"{asset}_")]
            available_assets.extend(matched_cols)
    if not available_assets:
        available_assets = list(train_prices.columns)

    n_assets = len(available_assets)
    logger.info(f"Using {n_assets} assets for backtest.")

    filled_prices_train, _ = processor.prepare_data(train_prices, available_assets)

    # ------------------ Test Data Fetching (For evaluation) ------------------
    logger.info(f"Fetching test data from {args.test_start} to {args.test_end}...")
    test_chunks = []
    for chunk in fetcher.iter_merged_prices(start_date=args.test_start, end_date=args.test_end):
        test_chunks.append(chunk)

    if not test_chunks:
        raise ValueError("No test data produced from streaming.")

    test_prices = pd.concat(test_chunks)
    test_prices = test_prices[~test_prices.index.duplicated(keep="last")].sort_index()

    filled_prices_test, raw_prices_test = processor.prepare_data(test_prices, available_assets)
    X_test, Y_test = processor.create_samples(filled_prices_test, raw_prices_test, available_assets)
    logger.info(f"Generated {len(X_test)} evaluation samples for the test set.")

    # Define Model
    n_metals = args.n_metals
    n_tenors = args.n_tenors
    if n_metals * n_tenors != n_assets:
        n_metals = n_assets
        n_tenors = 1

    if args.model == "GraphTransformer":
        model = GraphTransformer(
            n_metals=n_metals,
            n_tenors=n_tenors,
            window_size=args.window_size,
            d_model=32,
            n_head=4,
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

    # Load existing model weight
    if not args.checkpoint_path or not Path(args.checkpoint_path).exists():
        raise FileNotFoundError(
            f"Checkpoint path '{args.checkpoint_path}' does not exist or was not provided. A pretrained model is required to run backtests."
        )

    logger.info(f"Loading {args.model} weights from {args.checkpoint_path}...")
    checkpoint = torch.load(args.checkpoint_path, map_location=device)
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)
    model.to(device)
    logger.info("Model weights loaded successfully.")

    # Initialize EWMA Baseline
    ewma_baseline = EWMABaseline()

    # Initialize and fit DCC-GARCH Baseline on training returns
    dcc_baseline = DCCGARCHBaseline()
    clean_returns_train = processor.compute_log_returns(filled_prices_train)
    train_returns_np = clean_returns_train.values
    dcc_baseline.fit(train_returns_np)
    logger.info(f"DCC-GARCH baseline fitted: {dcc_baseline}")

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
        },
        "ewma": {
            "vars": [],
            "rets": [],
            "weights": [],
            "frob_err": [],
            "rmse_err": [],
            "predicted_covs": [],
        },
        "dcc_garch": {
            "vars": [],
            "rets": [],
            "weights": [],
            "frob_err": [],
            "rmse_err": [],
            "predicted_covs": [],
        },
        "equal_weight": {"vars": [], "rets": [], "weights": []},
    }
    true_covs_history = []

    model.eval()
    logger.info("Starting Backtest over Test Set...")

    # Walk over the exact same strides for the test set
    clean_returns_test = processor.compute_log_returns(filled_prices_test)
    test_start_t = args.window_size

    t_idx = test_start_t
    for i in range(len(X_test)):
        # 1. Past data for volatility estimation
        # x_window matches X_test[i] exactly
        x_window = X_test[i]
        hist_vol = np.std(x_window, axis=0)  # standard deviation over time dimension for each asset
        hist_vol = np.clip(hist_vol, 1e-8, None)

        # 2. Future exact covariance and return (for realization and ground truth)
        target_raw = raw_prices_test.iloc[t_idx : t_idx + args.window_size]
        target_clean = clean_returns_test.iloc[t_idx : t_idx + args.window_size]

        # HY Covariance over the actual future period
        true_cov = HayashiYoshidaEstimator.compute_covariance(target_raw)
        true_mean_ret = target_clean.mean().values

        # 3. Model Predictions (Correlation)
        x_tensor = torch.tensor(x_window[np.newaxis, :, :], dtype=torch.float32).to(device)
        with torch.no_grad():
            pred_corr = model(x_tensor).cpu().numpy()[0]

        ewma_corr = ewma_baseline.predict(x_tensor).cpu().numpy()[0]
        dcc_corr = dcc_baseline.predict(x_tensor).cpu().numpy()[0]

        # 4. Construct Predicted Covariances
        D = np.diag(hist_vol)
        pred_cov = D @ pred_corr @ D
        ewma_cov = D @ ewma_corr @ D
        dcc_cov = D @ dcc_corr @ D

        # Helper to compute errors
        def get_frob_err(pred_c, true_c):
            return np.linalg.norm(pred_c - true_c, ord="fro")

        def get_rmse_err(pred_c, true_c):
            n_assets_c = pred_c.shape[0]
            mask = ~np.eye(n_assets_c, dtype=bool)
            return np.sqrt(np.mean((pred_c[mask] - true_c[mask]) ** 2))

        true_covs_history.append(true_cov)

        metrics["model"]["frob_err"].append(get_frob_err(pred_cov, true_cov))
        metrics["model"]["rmse_err"].append(get_rmse_err(pred_cov, true_cov))
        metrics["model"]["predicted_covs"].append(pred_cov)

        metrics["ewma"]["frob_err"].append(get_frob_err(ewma_cov, true_cov))
        metrics["ewma"]["rmse_err"].append(get_rmse_err(ewma_cov, true_cov))
        metrics["ewma"]["predicted_covs"].append(ewma_cov)

        metrics["dcc_garch"]["frob_err"].append(get_frob_err(dcc_cov, true_cov))
        metrics["dcc_garch"]["rmse_err"].append(get_rmse_err(dcc_cov, true_cov))
        metrics["dcc_garch"]["predicted_covs"].append(dcc_cov)

        # 5. Get Portfolio Allocations
        w_true = get_min_variance_weights(true_cov)
        w_model = get_min_variance_weights(pred_cov)
        w_ewma = get_min_variance_weights(ewma_cov)
        w_dcc = get_min_variance_weights(dcc_cov)
        w_eq = get_equal_weights(n_assets)

        # 6. Evaluate Realizations exactly using true_cov and true_mean_ret
        vars_res = {
            "ground_truth": compute_portfolio_variance(w_true, true_cov),
            "model": compute_portfolio_variance(w_model, true_cov),
            "ewma": compute_portfolio_variance(w_ewma, true_cov),
            "dcc_garch": compute_portfolio_variance(w_dcc, true_cov),
            "equal_weight": compute_portfolio_variance(w_eq, true_cov),
        }
        rets_res = {
            "ground_truth": compute_portfolio_return(w_true, true_mean_ret),
            "model": compute_portfolio_return(w_model, true_mean_ret),
            "ewma": compute_portfolio_return(w_ewma, true_mean_ret),
            "dcc_garch": compute_portfolio_return(w_dcc, true_mean_ret),
            "equal_weight": compute_portfolio_return(w_eq, true_mean_ret),
        }

        for k in metrics.keys():
            metrics[k]["vars"].append(vars_res[k])
            metrics[k]["rets"].append(rets_res[k])

        metrics["ground_truth"]["weights"].append(w_true)
        metrics["model"]["weights"].append(w_model)
        metrics["ewma"]["weights"].append(w_ewma)
        metrics["dcc_garch"]["weights"].append(w_dcc)
        metrics["equal_weight"]["weights"].append(w_eq)

        t_idx += args.stride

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

    # Plotting
    import matplotlib.pyplot as plt
    import seaborn as sns

    out_dir = Path("data_metals")
    out_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------
    # 1. Error plots and matrices for covariance predictions
    # -------------------------------------------------------------
    model_frob_errs = np.array(metrics["model"]["frob_err"])
    best_idx = np.argmin(model_frob_errs)
    worst_idx = np.argmax(model_frob_errs)

    print(
        f"\nBest Model Covariance Prediction at step {best_idx} (Frob Err: {model_frob_errs[best_idx]:.6f})"
    )
    print(
        f"Worst Model Covariance Prediction at step {worst_idx} (Frob Err: {model_frob_errs[worst_idx]:.6f})"
    )

    # Error Tracking Plot
    fig_err, axes_err = plt.subplots(2, 1, figsize=(12, 10))
    colors_err = {"model": "blue", "ewma": "orange", "dcc_garch": "purple"}
    for strat in ["model", "ewma", "dcc_garch"]:
        axes_err[0].plot(
            metrics[strat]["frob_err"], label=strat, color=colors_err[strat], alpha=0.8
        )
        axes_err[1].plot(
            metrics[strat]["rmse_err"], label=strat, color=colors_err[strat], alpha=0.8
        )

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

    # Best and Worst Heatmaps
    def plot_cov_heatmaps(idx, title_prefix, save_name):
        fig_hm, axes_hm = plt.subplots(1, 4, figsize=(24, 5))

        # We share color scale by finding glob max/min across all 4 matrices
        vmax = max(
            np.max(true_covs_history[idx]),
            np.max(metrics["model"]["predicted_covs"][idx]),
            np.max(metrics["ewma"]["predicted_covs"][idx]),
            np.max(metrics["dcc_garch"]["predicted_covs"][idx]),
        )
        vmin = min(
            np.min(true_covs_history[idx]),
            np.min(metrics["model"]["predicted_covs"][idx]),
            np.min(metrics["ewma"]["predicted_covs"][idx]),
            np.min(metrics["dcc_garch"]["predicted_covs"][idx]),
        )

        sns.heatmap(
            true_covs_history[idx],
            annot=False,
            cmap="coolwarm",
            ax=axes_hm[0],
            center=0,
            vmin=vmin,
            vmax=vmax,
        )
        axes_hm[0].set_title(f"True Cov ({title_prefix})")

        sns.heatmap(
            metrics["model"]["predicted_covs"][idx],
            annot=False,
            cmap="coolwarm",
            ax=axes_hm[1],
            center=0,
            vmin=vmin,
            vmax=vmax,
        )
        axes_hm[1].set_title(f"Model Cov ({title_prefix})")

        sns.heatmap(
            metrics["ewma"]["predicted_covs"][idx],
            annot=False,
            cmap="coolwarm",
            ax=axes_hm[2],
            center=0,
            vmin=vmin,
            vmax=vmax,
        )
        axes_hm[2].set_title(f"EWMA Cov ({title_prefix})")

        sns.heatmap(
            metrics["dcc_garch"]["predicted_covs"][idx],
            annot=False,
            cmap="coolwarm",
            ax=axes_hm[3],
            center=0,
            vmin=vmin,
            vmax=vmax,
        )
        axes_hm[3].set_title(f"DCC-GARCH Cov ({title_prefix})")

        for ax in axes_hm:
            ax.set_xticks(np.arange(n_assets) + 0.5)
            ax.set_xticklabels(available_assets, rotation=45, ha="right")
            ax.set_yticks(np.arange(n_assets) + 0.5)
            ax.set_yticklabels(available_assets, rotation=0)

        plt.tight_layout()
        hm_path = out_dir / f"cov_heatmap_{save_name}.png"
        plt.savefig(hm_path)
        logger.info(f"Saved {save_name} heatmap to {hm_path}")

    plot_cov_heatmaps(best_idx, "Best", "best")
    plot_cov_heatmaps(worst_idx, "Worst", "worst")

    # -------------------------------------------------------------
    # 2. Plotting Returns and Portfolios
    # -------------------------------------------------------------
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 1, figsize=(12, 10))

    colors = {
        "ground_truth": "green",
        "model": "blue",
        "ewma": "orange",
        "dcc_garch": "purple",
        "equal_weight": "red",
    }

    # Plot Cumulative Returns
    for strategy in metrics.keys():
        cum_rets = np.cumsum(metrics[strategy]["rets"])
        axes[0].plot(cum_rets, label=strategy, color=colors[strategy])

    axes[0].set_title("Cumulative Portfolio Log Returns Out-of-Sample")
    axes[0].set_ylabel("Cumulative Return")
    axes[0].set_xlabel("Test Steps")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Plot Variance Over Time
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

    # Plot Portfolio Weights
    fig_w, axes_w = plt.subplots(3, 2, figsize=(16, 18))
    axes_w = axes_w.flatten()

    for idx, strategy in enumerate(metrics.keys()):
        weights_array = np.array(metrics[strategy]["weights"])  # shape: (test_steps, n_assets)
        ax = axes_w[idx]

        # Let's use stackplot for weights if they are roughly non-negative, else line plots
        if np.all(weights_array >= -1e-5):
            fixed_weights = np.clip(weights_array, 0, None)
            # normalize just in case to 1.0 for perfect stackplot representation
            row_sums = fixed_weights.sum(axis=1, keepdims=True)
            row_sums[row_sums == 0] = 1
            fixed_weights = fixed_weights / row_sums
            ax.stackplot(range(len(fixed_weights)), fixed_weights.T, labels=available_assets, alpha=0.8)
        else:
            for asset_idx in range(n_assets):
                ax.plot(weights_array[:, asset_idx], label=available_assets[asset_idx], alpha=0.7)

        ax.set_title(f"Portfolio Allocation Over Time: {strategy}")
        ax.set_ylabel("Weight")
        ax.set_xlabel("Test Steps")
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, len(weights_array))

    # Hide the 6th empty subplot
    fig_w.delaxes(axes_w[5])

    fig_w.legend(available_assets, loc="lower center", ncol=min(10, n_assets), bbox_to_anchor=(0.5, 0.02))
    plt.tight_layout()
    # Adjust layout to make room for the bottom legend
    fig_w.subplots_adjust(bottom=0.08)

    plot_weights_path = out_dir / "portfolio_weights.png"
    plt.savefig(plot_weights_path)
    logger.info(f"Saved portfolio weights plots to {plot_weights_path}")

    # -------------------------------------------------------------
    # 3. New Plots: Risk-Return Scatter, Drawdowns, Rolling Sharpe
    # -------------------------------------------------------------
    fig_extra, axes_extra = plt.subplots(3, 1, figsize=(12, 16))

    # a) Risk-Return Scatter
    for strategy in metrics.keys():
        mean_var = np.mean(metrics[strategy]["vars"])
        mean_ret = np.mean(metrics[strategy]["rets"])
        axes_extra[0].scatter(mean_var, mean_ret, label=strategy, color=colors.get(strategy, "black"), s=100)
        axes_extra[0].text(mean_var, mean_ret * 1.05, f" {strategy}", fontsize=10, verticalalignment='bottom')

    axes_extra[0].set_title("Risk-Return Trade-off")
    axes_extra[0].set_xlabel("Mean Variance (Risk)")
    axes_extra[0].set_ylabel("Mean Return")
    axes_extra[0].grid(True, alpha=0.3)

    # b) Drawdowns
    for strategy in metrics.keys():
        cum_rets = np.cumsum(metrics[strategy]["rets"])
        # convert log returns to simple cumulative returns equivalent
        wealth = np.exp(cum_rets)
        peak = np.maximum.accumulate(wealth)
        drawdown = (wealth - peak) / peak
        axes_extra[1].plot(drawdown, label=strategy, color=colors.get(strategy, "black"), alpha=0.7)

    axes_extra[1].set_title("Portfolio Drawdowns Over Time")
    axes_extra[1].set_ylabel("Drawdown")
    axes_extra[1].set_xlabel("Test Steps")
    axes_extra[1].legend()
    axes_extra[1].grid(True, alpha=0.3)

    # c) Rolling Sharpe Ratio (approximate using 50 steps)
    rolling_window = min(50, len(metrics["model"]["rets"]) // 2 + 1)
    if rolling_window > 2:
        for strategy in metrics.keys():
            rets = np.array(metrics[strategy]["rets"])
            rolling_rets = pd.Series(rets).rolling(window=rolling_window).mean()
            rolling_std = pd.Series(rets).rolling(window=rolling_window).std()
            rolling_sharpe = np.zeros_like(rolling_rets)
            valid = (rolling_std > 1e-8)
            rolling_sharpe[valid] = rolling_rets[valid] / rolling_std[valid]
            axes_extra[2].plot(rolling_sharpe, label=strategy, color=colors.get(strategy, "black"), alpha=0.7)

        axes_extra[2].set_title(f"Rolling Sharpe Ratio ({rolling_window} steps)")
        axes_extra[2].set_ylabel("Sharpe Ratio")
        axes_extra[2].set_xlabel("Test Steps")
        axes_extra[2].legend()
        axes_extra[2].grid(True, alpha=0.3)
    else:
        axes_extra[2].text(0.5, 0.5, "Not enough data for rolling Sharpe", ha='center', va='center')

    plt.tight_layout()
    plot_extra_path = out_dir / "extra_analytics.png"
    plt.savefig(plot_extra_path)
    logger.info(f"Saved extra analytics plots to {plot_extra_path}")



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--assets",
        type=str,
        nargs="+",
        default=["Copper (Cu)", "Aluminum (Al)", "Nickel (Ni)", "Lead (Pb)", "Zinc (Zn)"],
    )
    parser.add_argument("--arrow_path", type=str, default="dataset/*.arrow")
    parser.add_argument("--bar_size", type=str, default="1min")
    parser.add_argument("--train_start", type=str, default="2025-01-01")
    parser.add_argument("--train_end", type=str, default="2025-02-01")
    parser.add_argument("--test_start", type=str, default="2025-02-02")
    parser.add_argument("--test_end", type=str, default="2025-02-10")
    parser.add_argument("--model", type=str, default="Transformer", choices=["Transformer", "GraphTransformer", "SimpleNN"] )
    parser.add_argument("--n_metals", type=int, default=5)
    parser.add_argument("--n_tenors", type=int, default=10)
    parser.add_argument("--window_size", type=int, default=1024)
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default='/rds/general/user/hq122/home/ArticLake_Covar/model_weights/TimeSeriesTransformer_20260402_144922_best_model.pt',
        help="Required path to the pre-trained model checkpoint.",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--n_splits", type=int, default=10, help="Number of K-fold splits within the train window"
    )
    parser.add_argument(
        "--fold_idx",
        type=int,
        default=-1,
        help="Which fold to use as validation (-1 = last / most recent)",
    )
    args = parser.parse_args()
    main(args)
