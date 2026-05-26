"""Diagnose HY-estimator sparsity — SESSION-AWARE version.

Same diagnostic as verify_hy_sparsity.py, but picks ONE target window that
falls fully inside the LME active session (UTC daytime). The hypothesis is
that the dramatic HY sparsity is driven by the previous script's window
landing on the overnight session (17:25 -> 07:45 next day), where MAR/DEC
contracts are silent.

If this is true, this script should show:
  - far fewer "EMPTY -> zero row/col" assets in section (1)
  - HY corr off-diag |x|>0.05 count jumping from 8 to ~50+
  - HY vs Pearson sign agreement staying high

Run from the repo root:
    conda run -n fin_env python scripts/verify_hy_sparsity_session.py
    conda run -n fin_env python scripts/verify_hy_sparsity_session.py --session 07:00-17:00
    conda run -n fin_env python scripts/verify_hy_sparsity_session.py --compare  # run both day+night

Optional flags:
    --session HH:MM-HH:MM    define the active session in UTC (default 07:00-17:00)
    --window N               feature window in bars (default from config)
    --horizon N              target horizon in bars (default from config)
    --days N                 calendar days to ingest (default 120)
    --start YYYY-MM-DD       start date (default 2025-01-01)
    --compare                also run the original (first-available) window for direct comparison
    --max-windows N          max number of in-session candidates to try (default 20)
"""

import os
import sys
import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from artic_lake.data import ArrowDataFetcher, DataProcessor
from artic_lake.data.constants import (
    RETURN_BPS_SCALE, FEATURE_RETURN_SCALE, FEATURE_SIZE_SCALE, build_anchor_map,
)
from artic_lake.data.curated_assets import MIXED_ASSETS, OUTRIGHT_ASSETS, resolve_asset_map
from artic_lake.data.processor import HayashiYoshidaEstimator
from artic_lake.config.constants import (
    DEFAULT_ARROW_PATH, DEFAULT_BAR_SIZE_BACKTEST,
    DEFAULT_WINDOW_SIZE, DEFAULT_STRIDE, DEFAULT_TARGET_HORIZON,
    DEFAULT_N_LEVEL,
)

logging.basicConfig(level=logging.WARNING)


# ----------------------- helpers -------------------------------------------

def header(s: str, char: str = "="):
    print("\n" + char * 90)
    print(s)
    print(char * 90)


def parse_session(s: str):
    """Parse 'HH:MM-HH:MM' into two pd.Timestamp.time() objects (UTC)."""
    a, b = s.split("-")
    return pd.Timestamp(a.strip()).time(), pd.Timestamp(b.strip()).time()


def in_session(ts: pd.Timestamp, sess_start, sess_end, exclude_weekends=True) -> bool:
    if exclude_weekends and ts.dayofweek >= 5:
        return False
    t = ts.time()
    return sess_start <= t <= sess_end


def find_session_window(filled, WINDOW, HORIZ, sess_start, sess_end,
                        max_candidates=20):
    """Find a target window [t, t+HORIZ-1] fully inside the active session.

    Returns the candidate index t, or None if none found.
    """
    candidates = []
    for t in range(WINDOW, len(filled) - HORIZ):
        ts_start = filled.index[t]
        ts_end = filled.index[t + HORIZ - 1]
        if in_session(ts_start, sess_start, sess_end) and in_session(ts_end, sess_start, sess_end):
            candidates.append(t)
            if len(candidates) >= max_candidates:
                break
    return candidates


# ----------------------- core diagnostic --------------------------------------

def run_diagnostic(t, filled, combined_tick, available_assets, anchor_map,
                   WINDOW, HORIZ, label):
    """Run the full HY + Pearson diagnostic on one chosen target window."""
    header(f"DIAGNOSTIC :: {label}", "#")

    target_start = filled.index[t]
    target_end = filled.index[t + HORIZ - 1]
    print(f"target window: {target_start} -> {target_end}")
    print(f"  weekday(start) = {target_start.day_name()}  hour(start) = {target_start.hour:02d}:{target_start.minute:02d}")
    print(f"  weekday(end)   = {target_end.day_name()}  hour(end)   = {target_end.hour:02d}:{target_end.minute:02d}")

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

    # ------- (1) per-asset tick counts --------------------------------------
    header("(1) per-asset valid-tick counts INSIDE the target horizon")
    print(f"{'asset':<35} {'all_ticks':>10} {'valid_ticks':>12} {'returns_len':>12}  status")
    print("-" * 90)
    zero_assets, nonzero_assets = [], []
    per_asset_ticks = {}
    for asset in available_assets:
        mask = (w_assets == asset)
        prices = w_prices[mask]
        is_spread = "-" in asset
        if is_spread:
            valid = ~np.isnan(prices)
        else:
            valid = (prices > 0.0) & ~np.isnan(prices)
        n_all = mask.sum()
        n_valid = valid.sum()
        n_ret = max(0, n_valid - 1)
        per_asset_ticks[asset] = n_ret
        status = "OK" if n_ret > 0 else "EMPTY -> zero row/col"
        (nonzero_assets if n_ret > 0 else zero_assets).append(asset)
        print(f"{asset:<35} {n_all:>10} {n_valid:>12} {n_ret:>12}  {status}")
    print(f"\n>> {len(zero_assets)}/{len(available_assets)} assets contribute zero.")

    # ------- (2) HY covariance + correlation --------------------------------
    hy_cov = HayashiYoshidaEstimator.compute_covariance(
        w_times, w_assets, w_prices, assets=available_assets, anchor_map=anchor_map,
    )
    hy_cov_norm = hy_cov / HORIZ
    hy_cov_psd = HayashiYoshidaEstimator.make_psd(hy_cov_norm)
    hy_corr = HayashiYoshidaEstimator.covariance_to_correlation(hy_cov_psd)

    header("(2) HY covariance diagonal + correlation summary")
    print(f"{'asset':<35} {'diag(cov)':>14}   variance>0?")
    print("-" * 90)
    n_zero_var = 0
    for i, asset in enumerate(available_assets):
        v = float(hy_cov_norm[i, i])
        if v <= 0:
            n_zero_var += 1
        print(f"{asset:<35} {v:>14.6f}   {'YES' if v > 0 else 'NO  (zero row/col)'}")

    n = hy_corr.shape[0]
    off_mask = ~np.eye(n, dtype=bool)
    off = hy_corr[off_mask]
    print(f"\nhy_corr off-diagonal stats:")
    print(f"  total off-diag entries  : {off.size}")
    print(f"  exact zeros             : {(off == 0).sum()}  ({(off==0).mean()*100:.1f}%)")
    print(f"  |off| > 0.05            : {(np.abs(off) > 0.05).sum()}")
    print(f"  |off| > 0.20            : {(np.abs(off) > 0.20).sum()}")
    print(f"  max abs                 : {np.max(np.abs(off)):.4f}")
    print(f"  zero-variance assets    : {n_zero_var}/{n}")

    # ------- (3) Pearson comparison on 5-min bar returns --------------------
    mid_block = filled["mid_price"].iloc[t : t + HORIZ].copy()
    ret_df = pd.DataFrame(index=mid_block.index, columns=mid_block.columns, dtype=np.float64)
    for col in mid_block.columns:
        anchor_col = anchor_map.get(col, col)
        if anchor_col != col and anchor_col in mid_block.columns:
            denom = mid_block[anchor_col].shift(1)
            ret_df[col] = (mid_block[col].diff() / denom) * RETURN_BPS_SCALE
        else:
            ret_df[col] = (mid_block[col].diff() / mid_block[col].shift(1)) * RETURN_BPS_SCALE
    ret_df = ret_df.iloc[1:]

    ret_arr = ret_df[available_assets].values.astype(np.float64)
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

    hy_off = hy_corr[off_mask]
    pe_off = pearson[off_mask]
    both_signal = (np.abs(hy_off) > 1e-12) & (np.abs(pe_off) > 1e-12)
    if both_signal.sum() >= 2:
        rho_pair = float(np.corrcoef(hy_off[both_signal], pe_off[both_signal])[0, 1])
        sign_agree = float((np.sign(hy_off[both_signal]) == np.sign(pe_off[both_signal])).mean())
    else:
        rho_pair, sign_agree = float("nan"), float("nan")

    header("HY vs Pearson agreement on this window")
    print(f"  HY  |off|>0.05               : {(np.abs(hy_off) > 0.05).sum()}/{hy_off.size}")
    print(f"  Pe  |off|>0.05               : {(np.abs(pe_off) > 0.05).sum()}/{pe_off.size}")
    print(f"  HY  |off|>0.20               : {(np.abs(hy_off) > 0.20).sum()}/{hy_off.size}")
    print(f"  Pe  |off|>0.20               : {(np.abs(pe_off) > 0.20).sum()}/{pe_off.size}")
    print(f"  both non-zero                : {int(both_signal.sum())}/{hy_off.size}")
    print(f"  pair-corr(HY_off, Pe_off)    : {rho_pair:.4f}")
    print(f"  sign agreement               : {sign_agree:.2%}")

    return {
        "label": label,
        "t": t,
        "target_start": target_start,
        "target_end": target_end,
        "n_ticks": len(w_times),
        "n_zero_assets": len(zero_assets),
        "n_zero_variance": n_zero_var,
        "hy_off_gt05": int((np.abs(hy_off) > 0.05).sum()),
        "pe_off_gt05": int((np.abs(pe_off) > 0.05).sum()),
        "hy_off_gt20": int((np.abs(hy_off) > 0.20).sum()),
        "pe_off_gt20": int((np.abs(pe_off) > 0.20).sum()),
        "both_nonzero": int(both_signal.sum()),
        "pair_corr": rho_pair,
        "sign_agree": sign_agree,
        "per_asset_ticks": per_asset_ticks,
        "hy_corr": hy_corr,
        "pearson": pearson,
        "diff": hy_corr - pearson,
    }


# ----------------------- plotting --------------------------------------------

def plot_comparison(day_result, night_result, available_assets, out_path):
    """2x3 grid: top row = day session, bottom row = original/night window.

    Columns: HY correlation | Pearson correlation | HY - Pearson diff.
    All panels share the same -1..+1 colour scale for direct visual comparison.
    """
    short_labels = [a.split("_")[-1][:7] for a in available_assets]
    n = len(available_assets)

    fig, axes = plt.subplots(2, 3, figsize=(22, 14))

    rows = [
        ("DAY  (in-session)", day_result),
        ("NIGHT (original)", night_result),
    ]
    cols = [
        ("HY correlation (raw ticks)", "hy_corr"),
        ("Pearson on 5min bars",        "pearson"),
        ("HY - Pearson",                "diff"),
    ]

    for r, (row_label, res) in enumerate(rows):
        for c, (col_title, key) in enumerate(cols):
            ax = axes[r, c]
            mat = res[key]
            im = ax.imshow(mat, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="equal")
            # Title includes per-window metrics
            n_off = n * (n - 1)
            if c == 0:
                # HY panel: show sparsity stats
                ax.set_title(f"{col_title}\n"
                             f"{row_label}: |off|>0.05 = {res['hy_off_gt05']}/{n_off}, "
                             f"zero-rows = {res['n_zero_variance']}/{n}")
            elif c == 1:
                ax.set_title(f"{col_title}\n"
                             f"|off|>0.05 = {res['pe_off_gt05']}/{n_off}")
            else:
                ax.set_title(f"{col_title}\n"
                             f"pair-corr = {res['pair_corr']:.3f}, "
                             f"sign-agree = {res['sign_agree']:.0%}")
            ax.set_xticks(range(n))
            ax.set_xticklabels(short_labels, rotation=90, fontsize=6)
            ax.set_yticks(range(n))
            ax.set_yticklabels(short_labels, fontsize=6)
            fig.colorbar(im, ax=ax, shrink=0.7)

        # Add a row label on the leftmost panel
        axes[r, 0].set_ylabel(
            f"{row_label}\n"
            f"{res['target_start']:%Y-%m-%d %H:%M} -> {res['target_end']:%H:%M}\n"
            f"ticks = {res['n_ticks']:,}",
            fontsize=10, fontweight="bold",
        )

    fig.suptitle(
        f"Session-aware HY diagnostic — DAY vs NIGHT comparison\n"
        f"(top row should show MORE off-diagonal signal if the session hypothesis holds)",
        fontsize=12, y=1.00,
    )
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"\nsaved comparison heatmap to: {out_path}")


def plot_single(result, available_assets, out_path):
    """1x3 grid for a single (in-session) window when --compare is not set."""
    short_labels = [a.split("_")[-1][:7] for a in available_assets]
    n = len(available_assets)

    fig, axes = plt.subplots(1, 3, figsize=(22, 7))
    for ax, key, title in zip(
        axes,
        ["hy_corr", "pearson", "diff"],
        ["HY correlation (raw ticks)", "Pearson on 5min bars", "HY - Pearson"],
    ):
        im = ax.imshow(result[key], cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="equal")
        ax.set_title(title)
        ax.set_xticks(range(n)); ax.set_xticklabels(short_labels, rotation=90, fontsize=6)
        ax.set_yticks(range(n)); ax.set_yticklabels(short_labels, fontsize=6)
        fig.colorbar(im, ax=ax, shrink=0.7)
    n_off = n * (n - 1)
    fig.suptitle(
        f"{result['label']}  "
        f"{result['target_start']:%Y-%m-%d %H:%M} -> {result['target_end']:%H:%M}  "
        f"(pair-corr = {result['pair_corr']:.3f}, |HY off|>0.05 = {result['hy_off_gt05']}/{n_off})",
        fontsize=12,
    )
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"\nsaved single-window heatmap to: {out_path}")


# ----------------------- main ------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--window", type=int, default=DEFAULT_WINDOW_SIZE)
    p.add_argument("--horizon", type=int, default=DEFAULT_TARGET_HORIZON)
    p.add_argument("--days", type=int, default=45)
    # LME contract nomenclature switched in April 2025; before that, raw rows
    # carry old-format names that don't match MIXED_ASSETS / resolve_asset_map.
    # The default start is also chosen so the active DEC25 and MAR26 calendar
    # spreads (`DEC25-3M` and `3M-MAR26`) are both reasonably liquid; earlier
    # in the year MAR spreads are very sparse (a microstructure reality, not
    # a pipeline bug).
    p.add_argument("--start", type=str, default="2025-01-15")
    p.add_argument("--session", type=str, default="07:00-17:00",
                   help="UTC active session, format HH:MM-HH:MM")
    p.add_argument("--compare", action="store_true",
                   help="also run the original (first-available) window for comparison")
    p.add_argument("--max-windows", type=int, default=20)
    p.add_argument("--out", type=str, default="diagnostics/hy_session_compare.png",
                   help="output path for the comparison heatmap")
    args = p.parse_args()

    WINDOW, HORIZ = args.window, args.horizon
    STRIDE = DEFAULT_STRIDE
    BAR = DEFAULT_BAR_SIZE_BACKTEST
    START = args.start
    END = (pd.Timestamp(START) + pd.Timedelta(days=args.days)).strftime("%Y-%m-%d")
    sess_start, sess_end = parse_session(args.session)

    print(f"loading {START} -> {END}  (window={WINDOW}, horizon={HORIZ}, bar={BAR})")
    print(f"session filter (UTC): {sess_start} - {sess_end}, weekdays only")
    print(f"RETURN_BPS_SCALE={RETURN_BPS_SCALE}   FEATURE_RETURN_SCALE={FEATURE_RETURN_SCALE}")

    # ---- ingest ------------------------------------------------------------
    fetcher = ArrowDataFetcher(data_path=DEFAULT_ARROW_PATH, n_levels=DEFAULT_N_LEVEL)
    processor = DataProcessor(
        bar_size=BAR, window_size=WINDOW, stride=STRIDE,
        target_horizon=HORIZ, n_levels=DEFAULT_N_LEVEL,
    )
    # Diagnostic runs HY directly on the mixed (HY-observable) universe.
    # The outright covariance can be derived from this via build_reconstruction_matrix
    # (see artic_lake.data.reconstruction) but the sparsity story is most clearly
    # told on the mixed inputs themselves.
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

    anchor_map = build_anchor_map(available_assets)

    # ---- find candidate windows -------------------------------------------
    header("searching for in-session target windows")
    candidates = find_session_window(
        filled, WINDOW, HORIZ, sess_start, sess_end,
        max_candidates=args.max_windows,
    )
    if not candidates:
        print(f"!! NO in-session window found in {len(filled)} bars.")
        print(f"   target horizon = {HORIZ} bars = {HORIZ * 5} minutes ({HORIZ * 5 / 60:.1f} hours)")
        sess_len_h = (sess_end.hour + sess_end.minute/60) - (sess_start.hour + sess_start.minute/60)
        print(f"   session length  = {sess_len_h:.1f} hours")
        if HORIZ * 5 / 60 > sess_len_h:
            print(f"   >> target horizon ({HORIZ * 5 / 60:.1f}h) > session length ({sess_len_h:.1f}h)")
            print(f"      You CANNOT fit this horizon inside the session.")
            print(f"      Either shrink --horizon, or extend --session.")
            print(f"      e.g. for horizon=102 (8.5h) you need at least an 8.5h session.")
        sys.exit(1)

    print(f"found {len(candidates)} candidate windows fully inside the session.")
    print(f"first 5 candidates:")
    for c in candidates[:5]:
        ts_s = filled.index[c]
        ts_e = filled.index[c + HORIZ - 1]
        print(f"  t={c:5d}  {ts_s} -> {ts_e}  ({ts_s.day_name()})")

    # ---- run the day-session diagnostic ----------------------------------
    chosen = candidates[len(candidates) // 2]   # pick a middle one to avoid edges
    day_result = run_diagnostic(
        chosen, filled, combined_tick, available_assets, anchor_map,
        WINDOW, HORIZ, label=f"IN-SESSION window (t={chosen})",
    )

    # ---- optionally run the original first-available window --------------
    if args.compare:
        # original behaviour: t = WINDOW (first sample)
        night_result = run_diagnostic(
            WINDOW, filled, combined_tick, available_assets, anchor_map,
            WINDOW, HORIZ, label=f"ORIGINAL window (t=WINDOW={WINDOW})",
        )

        # side-by-side summary
        header("SIDE-BY-SIDE COMPARISON", "#")
        cols = ["metric", "in-session", "original"]
        print(f"{cols[0]:<32} {cols[1]:>15} {cols[2]:>15}")
        print("-" * 65)
        def row(name, a, b, fmt="{:>15}"):
            print(f"{name:<32} {fmt.format(a):>15} {fmt.format(b):>15}")
        row("target window start",
            str(day_result['target_start'])[:16],
            str(night_result['target_start'])[:16])
        row("ticks in window",
            f"{day_result['n_ticks']:,}",
            f"{night_result['n_ticks']:,}")
        n_assets = len(available_assets)
        n_off = n_assets * (n_assets - 1)
        row(f"zero-tick assets / {n_assets}",
            day_result['n_zero_assets'],
            night_result['n_zero_assets'])
        row(f"zero-variance assets / {n_assets}",
            day_result['n_zero_variance'],
            night_result['n_zero_variance'])
        row(f"HY  |off|>0.05 / {n_off}",
            day_result['hy_off_gt05'],
            night_result['hy_off_gt05'])
        row(f"Pearson |off|>0.05 / {n_off}",
            day_result['pe_off_gt05'],
            night_result['pe_off_gt05'])
        row(f"HY  |off|>0.20 / {n_off}",
            day_result['hy_off_gt20'],
            night_result['hy_off_gt20'])
        row(f"Pearson |off|>0.20 / {n_off}",
            day_result['pe_off_gt20'],
            night_result['pe_off_gt20'])
        row(f"both non-zero / {n_off}",
            day_result['both_nonzero'],
            night_result['both_nonzero'])
        row("pair-corr HY vs Pearson",
            f"{day_result['pair_corr']:.4f}",
            f"{night_result['pair_corr']:.4f}")
        row("sign agreement",
            f"{day_result['sign_agree']:.2%}",
            f"{night_result['sign_agree']:.2%}")

        # verdict
        header("VERDICT", "#")
        improvement_off = day_result['hy_off_gt05'] - night_result['hy_off_gt05']
        zero_drop = night_result['n_zero_assets'] - day_result['n_zero_assets']
        if improvement_off >= 20 and zero_drop >= 5:
            print("CONFIRMED: session matters. Day windows show substantially more")
            print(f"  signal: +{improvement_off} pairs with |corr|>0.05, "
                  f"{zero_drop} fewer silent assets.")
            print("  -> proceed with the daily-target pipeline redesign.")
        elif improvement_off >= 5:
            print("PARTIAL: session helps but not dramatically. Other factors")
            print("  (asset universe, HY estimator) may also be contributing.")
        else:
            print("UNCLEAR: in-session window is not much better. The sparsity")
            print("  is probably not driven by session alone — investigate")
            print("  asset universe (MAR/DEC contracts) and HY spread handling.")

        # ---- plot the day vs night comparison ----
        plot_comparison(day_result, night_result, available_assets, args.out)
    else:
        # No comparison requested -> just plot the single in-session window
        plot_single(day_result, available_assets, args.out)


if __name__ == "__main__":
    main()
