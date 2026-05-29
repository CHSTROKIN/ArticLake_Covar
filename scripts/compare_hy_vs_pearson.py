"""Compare the HY correlation matrix against a simple 5-min Pearson baseline.

Builds on `verify_hy_sparsity.py`: loads ONE sample window from the pipeline,
then computes two correlation matrices over the SAME target horizon:

  (A) HY   — Hayashi-Yoshida on raw ticks (what the model is trained on)
  (B) PEAR — Pearson on synchronised 5-min bar returns (with the same
             anchor-normalisation for spreads as the pipeline)

If the pipeline is healthy, both should agree on the broad correlation
structure (sign, ordering, off-diagonal scale). A large mismatch — e.g. HY
sparse / mostly zero while Pearson shows clear cross-asset structure — points
to a data-pipeline bug rather than an estimator-statistical effect.

Run from the repo root:
    conda run -n fin_env python scripts/compare_hy_vs_pearson.py
"""

import os
import sys
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from artic_lake.data import ArrowDataFetcher, DataProcessor
from artic_lake.data.constants import RETURN_BPS_SCALE, build_anchor_map
from artic_lake.data.curated_assets import MIXED_ASSETS, resolve_asset_map
from artic_lake.data.processor import HayashiYoshidaEstimator
from artic_lake.config.constants import (
    DEFAULT_ARROW_PATH, DEFAULT_BAR_SIZE_BACKTEST,
    DEFAULT_WINDOW_SIZE, DEFAULT_STRIDE, DEFAULT_TARGET_HORIZON,
    DEFAULT_N_LEVEL,
)

logging.basicConfig(level=logging.WARNING)


def header(s: str):
    print("\n" + "=" * 90)
    print(s)
    print("=" * 90)


# ---- args & config ---------------------------------------------------------

import argparse
_p = argparse.ArgumentParser()
_p.add_argument("--window", type=int, default=DEFAULT_WINDOW_SIZE)
_p.add_argument("--horizon", type=int, default=DEFAULT_TARGET_HORIZON)
_p.add_argument("--days", type=int, default=45)
# LME contract nomenclature switched in April 2025 and the active MAR/DEC
# calendar spreads only become liquid late in the year — Sep is the earliest
# date where both DEC25-3M and 3M-MAR26 carry usable tick volume.
_p.add_argument("--start", type=str, default="2025-09-15")
_p.add_argument("--out", type=str, default="diagnostics/hy_vs_pearson.png")
_args, _ = _p.parse_known_args()

WINDOW, HORIZ = _args.window, _args.horizon
STRIDE = DEFAULT_STRIDE
BAR = DEFAULT_BAR_SIZE_BACKTEST
START = _args.start
END = (pd.Timestamp(START) + pd.Timedelta(days=_args.days)).strftime("%Y-%m-%d")

print(f"loading {START} -> {END}  (window={WINDOW}, horizon={HORIZ}, bar={BAR})")


# ---- ingest until we have enough bars --------------------------------------

fetcher = ArrowDataFetcher(data_path=DEFAULT_ARROW_PATH, n_levels=DEFAULT_N_LEVEL)
processor = DataProcessor(
    bar_size=BAR, window_size=WINDOW, stride=STRIDE,
    target_horizon=HORIZ, n_levels=DEFAULT_N_LEVEL,
)
# Diagnostic runs HY on the mixed (3M + MAR-3M/DEC-3M spread) universe — that
# is where dense ticks live.  Outright covariance can be reconstructed via
# build_reconstruction_matrix.
available_assets = MIXED_ASSETS

price_frames, tick_frames = [], []
need = WINDOW + HORIZ + 100
last_check = 0
for raw in fetcher.iter_raw_data(start_date=START, end_date=END):
    ref = pd.Timestamp(raw["time"].iloc[0])
    asset_map = resolve_asset_map(ref)
    pdf, tdf = processor._raw_to_bars_and_ticks(raw, available_assets, asset_map=asset_map)
    if not pdf.empty:
        price_frames.append(pdf)
        tick_frames.append(tdf)
        if len(price_frames) - last_check >= 200:
            tmp = pd.concat(price_frames)
            if tmp.index.nunique() >= need:
                break
            last_check = len(price_frames)

if not price_frames:
    raise RuntimeError("no bars produced — adjust --start / --days")

combined_price = pd.concat(price_frames)
combined_price = combined_price[~combined_price.index.duplicated(keep="last")].sort_index()
combined_tick = pd.concat(tick_frames)
filled = processor.clean_data(combined_price, available_assets)
print(f"bars accumulated: {len(filled)} (need >= {need})")


# ---- pick one sample window (t .. t+HORIZ-1) -------------------------------

t = WINDOW
target_start = filled.index[t]
target_end = filled.index[t + HORIZ - 1]
print(f"sample target window: {target_start} -> {target_end}")

bar_times_int = filled.index.values.astype(np.int64)
target_start_int = bar_times_int[t]
target_end_int = bar_times_int[t + HORIZ - 1]

tick_times = combined_tick.index.values.astype(np.int64)
tick_assets = combined_tick["asset_name"].values
tick_prices = combined_tick["mid_price"].values
s_idx = np.searchsorted(tick_times, target_start_int, side="left")
e_idx = np.searchsorted(tick_times, target_end_int, side="right")
w_times = tick_times[s_idx:e_idx]
w_assets = tick_assets[s_idx:e_idx]
w_prices = tick_prices[s_idx:e_idx]
print(f"ticks inside target window: {len(w_times)}")


# ---- (A) HY correlation ----------------------------------------------------

anchor_map = build_anchor_map(available_assets)
hy_cov = HayashiYoshidaEstimator.compute_covariance(
    w_times, w_assets, w_prices, assets=available_assets, anchor_map=anchor_map,
)
hy_cov_norm = hy_cov / HORIZ
hy_cov_psd = HayashiYoshidaEstimator.make_psd(hy_cov_norm)
hy_corr = HayashiYoshidaEstimator.covariance_to_correlation(hy_cov_psd)


# ---- (B) Pearson correlation on 5-min bar returns --------------------------
# Use the exact same returns construction as the pipeline (anchor norm for
# spreads, % returns for outrights), but restricted to the target horizon and
# correlated synchronously across assets.

mid_block = filled["mid_price"].iloc[t : t + HORIZ].copy()
ret_df = pd.DataFrame(index=mid_block.index, columns=mid_block.columns, dtype=np.float64)
for col in mid_block.columns:
    anchor_col = anchor_map.get(col, col)
    if anchor_col != col and anchor_col in mid_block.columns:
        denom = mid_block[anchor_col].shift(1)
        ret_df[col] = (mid_block[col].diff() / denom) * RETURN_BPS_SCALE
    else:
        ret_df[col] = (mid_block[col].diff() / mid_block[col].shift(1)) * RETURN_BPS_SCALE
ret_df = ret_df.iloc[1:]  # drop the first NaN row from .diff()

# Pearson is straight numpy.corrcoef with NaN-safe handling.
ret_arr = ret_df[available_assets].values.astype(np.float64)
# Treat zero-variance columns and all-NaN columns gracefully.
ret_arr = np.where(np.isfinite(ret_arr), ret_arr, 0.0)
col_std = ret_arr.std(axis=0)
nonzero = col_std > 0
pearson = np.eye(len(available_assets), dtype=np.float64)
if nonzero.sum() >= 2:
    sub = ret_arr[:, nonzero]
    sub_corr = np.corrcoef(sub, rowvar=False)
    idx = np.where(nonzero)[0]
    for ai, gi in enumerate(idx):
        for aj, gj in enumerate(idx):
            pearson[gi, gj] = sub_corr[ai, aj]


# ---- diff diagnostics ------------------------------------------------------

n = hy_corr.shape[0]
off_mask = ~np.eye(n, dtype=bool)
hy_off = hy_corr[off_mask]
pe_off = pearson[off_mask]
diff = hy_corr - pearson
diff_off = diff[off_mask]

header("off-diagonal correlation summary")
print(f"{'metric':<28} {'HY':>14} {'Pearson':>14}")
print("-" * 60)
print(f"{'count':<28} {hy_off.size:>14d} {pe_off.size:>14d}")
print(f"{'exact zeros':<28} {(hy_off==0).sum():>14d} {(pe_off==0).sum():>14d}")
print(f"{'|x| > 0.05':<28} {(np.abs(hy_off)>0.05).sum():>14d} {(np.abs(pe_off)>0.05).sum():>14d}")
print(f"{'|x| > 0.20':<28} {(np.abs(hy_off)>0.20).sum():>14d} {(np.abs(pe_off)>0.20).sum():>14d}")
print(f"{'mean':<28} {hy_off.mean():>14.4f} {pe_off.mean():>14.4f}")
print(f"{'mean abs':<28} {np.abs(hy_off).mean():>14.4f} {np.abs(pe_off).mean():>14.4f}")
print(f"{'max abs':<28} {np.abs(hy_off).max():>14.4f} {np.abs(pe_off).max():>14.4f}")

# overlap on the assets where BOTH estimators have signal
both_signal = (np.abs(hy_off) > 1e-12) & (np.abs(pe_off) > 1e-12)
if both_signal.sum() >= 2:
    rho_pair = np.corrcoef(hy_off[both_signal], pe_off[both_signal])[0, 1]
else:
    rho_pair = float("nan")

header("HY vs Pearson agreement")
print(f"off-diag pairs where BOTH are non-zero : {int(both_signal.sum())} / {hy_off.size}")
print(f"Pearson( hy_off, pe_off ) on those     : {rho_pair:.4f}")
print(f"mean |HY - Pearson| (off-diag)         : {np.abs(diff_off).mean():.4f}")
print(f"max  |HY - Pearson| (off-diag)         : {np.abs(diff_off).max():.4f}")
sign_agree = (np.sign(hy_off[both_signal]) == np.sign(pe_off[both_signal])).mean() \
    if both_signal.sum() else float("nan")
print(f"sign agreement (where both non-zero)   : {sign_agree:.2%}")


# ---- plot ------------------------------------------------------------------

out_path = Path(_args.out)
out_path.parent.mkdir(parents=True, exist_ok=True)

short_labels = [a.split("_")[0][:8] for a in available_assets]

fig, axes = plt.subplots(1, 3, figsize=(22, 7))
for ax, mat, title in zip(
    axes,
    [hy_corr, pearson, diff],
    ["HY correlation (raw ticks)", f"Pearson on {BAR} bars", "HY - Pearson"],
):
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="equal")
    ax.set_title(title)
    ax.set_xticks(range(n)); ax.set_xticklabels(short_labels, rotation=90, fontsize=6)
    ax.set_yticks(range(n)); ax.set_yticklabels(short_labels, fontsize=6)
    fig.colorbar(im, ax=ax, shrink=0.7)

fig.suptitle(
    f"HY vs Pearson — {target_start:%Y-%m-%d %H:%M} → {target_end:%Y-%m-%d %H:%M}  "
    f"(HORIZ={HORIZ} bars of {BAR}, pair-corr={rho_pair:.3f})"
)
fig.tight_layout()
fig.savefig(out_path, dpi=140, bbox_inches="tight")
print(f"\nsaved heatmap to: {out_path}")
