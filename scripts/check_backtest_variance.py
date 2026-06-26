"""Diagnostic script to verify backtest variance/std statistics.

Replicates the exact return and variance computation from backtest_portfolio.py
and saves per-sample (intraday), per-asset, and portfolio-level stats to CSV.
"""

import argparse
import logging
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from tqdm import tqdm

from artic_lake.data import (
    ArrowDataFetcher,
    DataProcessor,
    create_time_split_dataloaders,
    OUTRIGHT_ASSETS,
    MIXED_ASSETS,
)
from artic_lake.data.cache_manager import CacheManager
from artic_lake.data.constants import RETURN_BPS_SCALE, build_anchor_map
from artic_lake.config.constants import (
    DEFAULT_ARROW_PATH,
    DEFAULT_BAR_SIZE_BACKTEST,
    BACKTEST_TRAIN_START,
    BACKTEST_TRAIN_END,
    BACKTEST_TEST_START,
    BACKTEST_TEST_END,
    DEFAULT_N_TENORS,
    DEFAULT_WINDOW_SIZE,
    DEFAULT_STRIDE,
    DEFAULT_BATCH_SIZE_BACKTEST,
    DEFAULT_SEED,
    DEFAULT_TARGET_HORIZON,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PRICE_SCALE = 1e9


def main(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    fetcher = ArrowDataFetcher(data_path=args.arrow_path, max_tenors=args.n_tenors)
    processor = DataProcessor(
        bar_size=args.bar_size,
        window_size=args.window_size,
        stride=args.stride,
        target_horizon=args.target_size,
    )
    cache_manager = CacheManager(cache_enabled=True)

    outright_assets = list(OUTRIGHT_ASSETS)
    mixed_assets = list(MIXED_ASSETS)
    available_assets = outright_assets
    n_assets = len(available_assets)
    logger.info(f"Outright assets ({n_assets}): {available_assets}")
    logger.info(f"Mixed HY inputs ({len(mixed_assets)}): {mixed_assets}")

    _, _, test_loader = create_time_split_dataloaders(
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

    spread_mask = np.array(['-' in name for name in available_assets])
    outright_mask = ~spread_mask
    w_eq = np.ones(n_assets) / n_assets

    # Pre-compute anchor mapping
    _anchor_map = build_anchor_map(available_assets)
    _anchor_idx = np.array([available_assets.index(_anchor_map.get(a, a)) for a in available_assets])

    intraday_rows = []

    logger.info("Iterating test_loader...")
    sample_idx = 0
    for batch_x, batch_y, batch_v, batch_ps, batch_pe, batch_t in tqdm(test_loader):
        for i in range(batch_x.shape[0]):
            y_i = batch_y[i].numpy()   # (n_assets, n_assets) HY correlation
            v_i = batch_v[i].numpy()   # (n_assets,) HY vol

            p_start = batch_ps[i].numpy() / PRICE_SCALE
            p_end = batch_pe[i].numpy() / PRICE_SCALE

            # Same NaN handling as backtest_portfolio.py
            nan_start_mask = np.isnan(p_start)
            p_start = np.where(nan_start_mask, 1.0, p_start)
            p_end = np.where(nan_start_mask, p_start, p_end)
            p_end = np.where(np.isnan(p_end), p_start, p_end)

            # Anchor-normalised actual returns in bps
            anchor_p_start = p_start[_anchor_idx]
            anchor_p_start = np.where(
                np.isfinite(anchor_p_start) & (np.abs(anchor_p_start) > 1e-12),
                anchor_p_start, 1.0,
            )
            actual_return = np.zeros(n_assets)
            actual_return[outright_mask] = (
                (p_end[outright_mask] - p_start[outright_mask]) / p_start[outright_mask]
            )
            actual_return[spread_mask] = (
                (p_end[spread_mask] - p_start[spread_mask]) / anchor_p_start[spread_mask]
            )
            actual_return *= RETURN_BPS_SCALE

            # HY-vol-based return-space covariance (identical to backtest lines 597-599)
            target_vol = np.clip(v_i, 1e-8, None)
            D = np.diag(target_vol)
            cov_ret = D @ y_i @ D

            eq_weight_hy_var = float(w_eq @ cov_ret @ w_eq)
            eq_weight_actual_ret = float(w_eq @ actual_return)

            row = {"sample_idx": sample_idx}
            for j, asset in enumerate(available_assets):
                safe = asset.replace(" ", "_").replace("(", "").replace(")", "").replace("-", "_")
                row[f"actual_return_{safe}"] = actual_return[j]
                row[f"hy_vol_{safe}"] = target_vol[j]
                row[f"hy_var_{safe}"] = target_vol[j] ** 2
            row["eq_weight_actual_return"] = eq_weight_actual_ret
            row["eq_weight_hy_cov_variance"] = eq_weight_hy_var
            intraday_rows.append(row)
            sample_idx += 1

    n_samples = sample_idx
    logger.info(f"Total test samples processed: {n_samples}")

    df_intraday = pd.DataFrame(intraday_rows)

    # ── Columns per group ──────────────────────────────────────────────────────
    safe_names = [
        asset.replace(" ", "_").replace("(", "").replace(")", "").replace("-", "_")
        for asset in available_assets
    ]
    ret_cols = [f"actual_return_{s}" for s in safe_names]
    vol_cols = [f"hy_vol_{s}" for s in safe_names]
    var_cols = [f"hy_var_{s}" for s in safe_names]

    actual_returns_mat = df_intraday[ret_cols].values         # (N, n_assets)
    hy_vols_mat = df_intraday[vol_cols].values                # (N, n_assets)
    hy_vars_mat = df_intraday[var_cols].values                # (N, n_assets)
    eq_actual_rets = df_intraday["eq_weight_actual_return"].values
    eq_hy_vars = df_intraday["eq_weight_hy_cov_variance"].values

    # ── Per-asset aggregate table ──────────────────────────────────────────────
    per_asset_rows = []
    for j, asset in enumerate(available_assets):
        rets = actual_returns_mat[:, j]
        vols = hy_vols_mat[:, j]
        empirical_std = np.std(rets)
        mean_hy_vol = np.mean(vols)
        per_asset_rows.append({
            "asset": asset,
            "empirical_mean_return": np.mean(rets),
            "empirical_std": empirical_std,
            "empirical_variance": np.var(rets),
            "empirical_variance_annualized": np.var(rets) * 252,
            "mean_hy_vol": mean_hy_vol,
            "mean_hy_var": np.mean(hy_vars_mat[:, j]),
            "hy_vol_vs_actual_std_ratio": mean_hy_vol / (empirical_std + 1e-12),
        })
    df_per_asset = pd.DataFrame(per_asset_rows)

    # ── Portfolio-level summary table ──────────────────────────────────────────
    emp_eq_var = float(np.var(eq_actual_rets))
    emp_eq_std = float(np.std(eq_actual_rets))
    mean_hy_eq_var = float(np.mean(eq_hy_vars))

    summary_rows = [
        {
            "strategy": "equal_weight_empirical",
            "mean": float(np.mean(eq_actual_rets)),
            "std": emp_eq_std,
            "variance": emp_eq_var,
            "variance_annualized_x252": emp_eq_var * 252,
            "note": "var(w^T actual_return) across samples",
        },
        {
            "strategy": "equal_weight_hy_cov_mean",
            "mean": float(np.mean(eq_actual_rets)),
            "std": float(np.sqrt(mean_hy_eq_var)),
            "variance": mean_hy_eq_var,
            "variance_annualized_x252": mean_hy_eq_var * 252,
            "note": "mean(w^T D@corr@D w) across samples",
        },
    ]
    df_summary = pd.DataFrame(summary_rows)

    # ── Save CSVs ──────────────────────────────────────────────────────────────
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    intraday_path = out_dir / "check_variance_intraday.csv"
    per_asset_path = out_dir / "check_variance_per_asset.csv"
    summary_path = out_dir / "check_variance_summary.csv"

    df_intraday.to_csv(intraday_path, index=False)
    df_per_asset.to_csv(per_asset_path, index=False)
    df_summary.to_csv(summary_path, index=False)

    logger.info(f"Saved: {intraday_path}")
    logger.info(f"Saved: {per_asset_path}")
    logger.info(f"Saved: {summary_path}")

    # ── Console output ─────────────────────────────────────────────────────────
    bar_mins = 5 if args.bar_size == "5min" else "?"
    horizon_mins = args.target_size * bar_mins if isinstance(bar_mins, int) else "?"

    print(f"\nTest period : {args.test_start} → {args.test_end}")
    print(f"Target horizon: {args.target_size} bars × {args.bar_size} = {horizon_mins} minutes")
    print(f"Total samples : {n_samples}    Assets: {n_assets}")

    print("\n" + "=" * 100)
    print("PER-ASSET ACTUAL RETURN STATISTICS (empirical across test samples)")
    print("=" * 100)
    print(f"{'Asset':<35} {'Mean':>12} {'Std':>12} {'Variance':>14} {'Ann.Var(×252)':>15}")
    print("-" * 100)
    for _, r in df_per_asset.iterrows():
        print(
            f"{r['asset']:<35} {r['empirical_mean_return']:>12.4e} "
            f"{r['empirical_std']:>12.4e} {r['empirical_variance']:>14.4e} "
            f"{r['empirical_variance_annualized']:>15.4e}"
        )

    print("\n" + "=" * 100)
    print("PER-ASSET HY VOL (batch_v) vs ACTUAL STD")
    print("=" * 100)
    print(f"{'Asset':<35} {'Mean HY Vol':>13} {'Mean HY Var':>13} {'Actual Std':>12} {'HY/Actual':>11}")
    print("-" * 100)
    for _, r in df_per_asset.iterrows():
        print(
            f"{r['asset']:<35} {r['mean_hy_vol']:>13.4e} {r['mean_hy_var']:>13.4e} "
            f"{r['empirical_std']:>12.4e} {r['hy_vol_vs_actual_std_ratio']:>11.3f}"
        )

    print("\n" + "=" * 100)
    print("EQUAL-WEIGHT PORTFOLIO SUMMARY")
    print("=" * 100)
    for _, r in df_summary.iterrows():
        print(
            f"  [{r['strategy']}]\n"
            f"    variance={r['variance']:.4e}  std={r['std']:.4e}  "
            f"annualized variance (×252)={r['variance_annualized_x252']:.4e}\n"
            f"    note: {r['note']}"
        )

    print("\n" + "=" * 100)
    print("DIAGNOSTIC NOTE")
    print("=" * 100)
    if isinstance(horizon_mins, int):
        trading_days_per_year = 252
        bars_per_day = (7 * 60) // (horizon_mins // args.target_size) if isinstance(bar_mins, int) else "?"
        print(
            f"  Target horizon ≈ {horizon_mins} min.  "
            f"If annual vol ≈ 15%, daily vol ≈ 15%/√{trading_days_per_year} ≈ {0.15/np.sqrt(trading_days_per_year)*100:.2f}%  "
            f"→ daily variance ≈ {(0.15/np.sqrt(trading_days_per_year))**2:.2e}"
        )
    ratio = emp_eq_var / mean_hy_eq_var if mean_hy_eq_var > 0 else float("nan")
    print(f"  Empirical eq-weight variance / HY-cov eq-weight variance = {ratio:.4f}")
    print(f"  (ratio ≈ 1 means HY vol is consistent with price-based return std)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Diagnostic: compute per-asset and portfolio variance over the backtest test period."
    )
    parser.add_argument("--arrow_path", type=str, default=DEFAULT_ARROW_PATH)
    parser.add_argument("--bar_size", type=str, default=DEFAULT_BAR_SIZE_BACKTEST)
    parser.add_argument("--train_start", type=str, default=BACKTEST_TRAIN_START)
    parser.add_argument("--train_end", type=str, default=BACKTEST_TRAIN_END)
    parser.add_argument("--test_start", type=str, default=BACKTEST_TEST_START)
    parser.add_argument("--test_end", type=str, default=BACKTEST_TEST_END)
    parser.add_argument("--n_tenors", type=int, default=DEFAULT_N_TENORS)
    parser.add_argument("--window_size", type=int, default=DEFAULT_WINDOW_SIZE)
    parser.add_argument("--target_size", type=int, default=DEFAULT_TARGET_HORIZON)
    parser.add_argument("--stride", type=int, default=DEFAULT_STRIDE)
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE_BACKTEST)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--out_dir",
        type=str,
        default="data_metals",
        help="Directory to save CSV output files",
    )
    args = parser.parse_args()
    main(args)
