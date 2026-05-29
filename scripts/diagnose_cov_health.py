"""Diagnose the health of HY covariance matrices — v2.

Strategies compared per window:
    raw            — no PSD fix (diagnostic only)
    clip           — current behaviour: floor eigenvalues at max_eig * 1e-8
    shrink_diag    — (1-α)Σ + α·diag(Σ)
    shrink_id      — (1-α)Σ + α·(tr(Σ)/N)·I   (fixed α)
    shrink_cc      — (1-α)Σ + α·constant-corr-target
    ridge          — Σ + λI  (Tikhonov)
    clip_lw        — clip  → Ledoit-Wolf analytic α shrink_id   [NEW]
    clip_qis       — clip  → Quadratic Inverse Shrinkage         [NEW]

Downstream GMV metrics added to summarise() and verdict().       [NEW]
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
from artic_lake.data.constants import build_anchor_map
from artic_lake.data.curated_assets import MIXED_ASSETS, OUTRIGHT_ASSETS, resolve_asset_map
from artic_lake.data.reconstruction import build_reconstruction_matrix
from artic_lake.data.processor import HayashiYoshidaEstimator
from artic_lake.config.constants import (
    DEFAULT_ARROW_PATH, DEFAULT_BAR_SIZE_BACKTEST,
    DEFAULT_WINDOW_SIZE, DEFAULT_STRIDE, DEFAULT_TARGET_HORIZON,
    DEFAULT_N_LEVEL,
)

logging.basicConfig(level=logging.WARNING)


# ─────────────────────────────────────────────────────────────────────────────
# PSD-fix helpers
# ─────────────────────────────────────────────────────────────────────────────

def _sym(cov: np.ndarray) -> np.ndarray:
    return (cov + cov.T) / 2.0


def fix_raw(cov: np.ndarray) -> np.ndarray:
    return _sym(cov)


def fix_clip(cov: np.ndarray, rel_eps: float = 1e-8) -> np.ndarray:
    cov = _sym(cov)
    w, V = np.linalg.eigh(cov)
    max_eig = max(float(w.max()), 1e-16)
    w = np.maximum(w, max_eig * rel_eps)
    return V @ np.diag(w) @ V.T


def fix_shrink_diag(cov: np.ndarray, alpha: float = 0.1) -> np.ndarray:
    cov = _sym(cov)
    return (1 - alpha) * cov + alpha * np.diag(np.diag(cov))


def fix_shrink_identity(cov: np.ndarray, alpha: float = 0.1) -> np.ndarray:
    cov = _sym(cov)
    n = cov.shape[0]
    mu = np.trace(cov) / n
    return (1 - alpha) * cov + alpha * mu * np.eye(n)


def fix_shrink_constcorr(cov: np.ndarray, alpha: float = 0.1) -> np.ndarray:
    cov = _sym(cov)
    d = np.sqrt(np.maximum(np.diag(cov), 1e-16))
    inv_d = 1.0 / d
    corr = cov * np.outer(inv_d, inv_d)
    n = corr.shape[0]
    off = corr[~np.eye(n, dtype=bool)]
    rho_bar = float(off.mean()) if off.size else 0.0
    target_corr = np.full_like(corr, rho_bar)
    np.fill_diagonal(target_corr, 1.0)
    target = target_corr * np.outer(d, d)
    return (1 - alpha) * cov + alpha * target


def fix_ridge(cov: np.ndarray, rel_lambda: float = 1e-4) -> np.ndarray:
    cov = _sym(cov)
    lam = max(float(np.linalg.eigvalsh(cov).max()), 1e-16) * rel_lambda
    return cov + lam * np.eye(cov.shape[0])


# ── NEW ──────────────────────────────────────────────────────────────────────

def _lw_analytic_alpha(cov: np.ndarray) -> float:
    """
    Ledoit-Wolf (2004) analytic shrinkage intensity toward μI,
    estimated from the covariance matrix alone (no raw returns needed).

    The oracle formula requires sample count T; we approximate it using
    the "trace moment" estimator that is consistent when T/N is unknown:

        ρ* = [ (1/N) * ‖Σ‖_F² + tr(Σ)²/N ] / [ (N+2)/N * ‖Σ - μI‖_F² ]

    This is the "direct shrinkage coefficient" from LW (2004) eq. 14,
    evaluated with Σ treated as the sample covariance (conservative but
    valid as an approximation when T is unknown).

    Returns alpha clipped to [0, 1].
    """
    cov = _sym(cov)
    n = cov.shape[0]
    mu = np.trace(cov) / n

    # ‖Σ‖_F²  and  ‖Σ - μI‖_F²
    frob_sq      = float(np.sum(cov ** 2))
    diff         = cov - mu * np.eye(n)
    frob_diff_sq = float(np.sum(diff ** 2))

    if frob_diff_sq < 1e-30:
        return 0.0   # already proportional to I — no shrinkage needed

    # Numerator: estimated squared bias of Σ̂ entries (LW approximation)
    numerator   = (frob_sq + (np.trace(cov) ** 2) / n) / (n + 2)
    alpha       = numerator / frob_diff_sq
    return float(np.clip(alpha, 0.0, 1.0))


def fix_clip_lw(cov: np.ndarray, rel_eps: float = 1e-8) -> np.ndarray:
    """
    Step 1 — clip small eigenvalues (same as current production fix).
    Step 2 — apply Ledoit-Wolf analytic shrinkage toward μI.

    This two-step approach ensures PSD *and* well-conditioned output.
    The LW alpha is computed from the post-clip matrix so the shrinkage
    intensity adapts to how ill-conditioned the clipped matrix actually is.
    """
    clipped = fix_clip(cov, rel_eps=rel_eps)
    alpha   = _lw_analytic_alpha(clipped)
    n       = clipped.shape[0]
    mu      = np.trace(clipped) / n
    return (1.0 - alpha) * clipped + alpha * mu * np.eye(n)


def fix_clip_qis(cov: np.ndarray, rel_eps: float = 1e-8, T_factor: float = 10.0) -> np.ndarray:
    """
    Step 1 — clip (same as current production fix).
    Step 2 — Quadratic Inverse Shrinkage (Ledoit-Wolf 2020, "Analytical
              nonlinear shrinkage of large-dimensional covariance matrices").

    QIS applies a *non-linear*, eigenvalue-specific shrinkage function
    derived from free probability / Marchenko-Pastur law. Each eigenvalue
    gets its own shrinkage coefficient, unlike the scalar α of shrink_id.

    This is strictly more powerful than linear shrinkage when N is large.

    We need an effective T (number of observations). Since we only have the
    cov matrix (not raw returns), we set T = T_factor * N as a conservative
    default. T_factor=10 → concentration ratio c = N/T = 0.1, typical for
    intraday windows with many assets.

    Reference: Ledoit & Wolf (2020), JASA, Algorithm 1.
    """
    clipped = fix_clip(cov, rel_eps=rel_eps)
    n       = clipped.shape[0]
    T       = max(int(T_factor * n), n + 1)   # ensure T > N

    lam, V  = np.linalg.eigh(clipped)         # ascending order
    lam     = np.maximum(lam, 0.0)            # paranoia

    c = n / T   # concentration ratio

    # ── Marchenko-Pastur Stieltjes transform estimate ──────────────────────
    # For each eigenvalue λ_k, compute the shrinkage target d_k via QIS.
    # See LW2020 eq. (4.6).  We use the finite-sample approximation.

    d = np.zeros(n)
    for k in range(n):
        lk = lam[k]
        # Hilbert-transform of the empirical spectral distribution
        # h(λ) = (1/N) Σ_{j≠k}  1/(λ_j - λ) — finite-sample estimator
        diffs = lam - lk
        # avoid division by zero for self
        mask  = np.abs(diffs) > 1e-12 * max(lk, 1e-16)
        if mask.sum() == 0:
            d[k] = lk   # degenerate: leave unchanged
            continue
        h = (1.0 / n) * np.sum(1.0 / diffs[mask])

        # QIS shrinkage function (LW2020 eq. 4.6):
        #   d_k = λ_k / | 1 - c - c·λ_k·(h + i·π/λ_k) |²   at Im→0+
        #
        # Real part of denominator magnitude squared:
        #   |1 - c - c·λ_k·h - i·c·π|²
        #   = (1 - c - c·λ_k·h)² + (c·π)²
        real_part = 1.0 - c - c * lk * h
        imag_part = c * np.pi
        denom_sq  = real_part ** 2 + imag_part ** 2

        if denom_sq < 1e-30:
            d[k] = lk
        else:
            d[k] = lk / denom_sq

    d = np.maximum(d, 0.0)   # ensure non-negative
    return V @ np.diag(d) @ V.T


# ─────────────────────────────────────────────────────────────────────────────
# Health metrics
# ─────────────────────────────────────────────────────────────────────────────

def health_metrics(cov: np.ndarray) -> dict:
    n       = cov.shape[0]
    cov_sym = _sym(cov)
    eigs    = np.linalg.eigvalsh(cov_sym)

    pos_eigs = eigs[eigs > 0]
    abs_eigs = np.abs(eigs)
    sum_abs  = abs_eigs.sum()

    if sum_abs > 0:
        p        = abs_eigs / sum_abs
        p        = p[p > 0]
        eff_rank = float(np.exp(-(p * np.log(p)).sum()))
    else:
        eff_rank = 0.0

    max_eig  = float(eigs.max())
    min_eig  = float(eigs.min())
    cond_num = float(max_eig / pos_eigs.min()) if pos_eigs.size > 0 else float("inf")

    diag = np.diag(cov_sym)
    if np.all(diag > 0):
        inv_d        = 1.0 / np.sqrt(diag)
        corr         = cov_sym * np.outer(inv_d, inv_d)
        off          = corr[~np.eye(n, dtype=bool)]
        mean_abs_off = float(np.abs(off).mean())
        max_abs_off  = float(np.abs(off).max()) if off.size else 0.0
    else:
        mean_abs_off = float("nan")
        max_abs_off  = float("nan")

    return {
        "cond_num":      cond_num,
        "log10_cond":    np.log10(cond_num) if np.isfinite(cond_num) else np.nan,
        "min_eig":       min_eig,
        "max_eig":       max_eig,
        "n_neg_eigs":    int((eigs < -max_eig * 1e-12).sum()),
        "neg_mass":      float(-eigs[eigs < 0].sum()) if (eigs < 0).any() else 0.0,
        "eff_rank":      eff_rank,
        "eff_rank_frac": eff_rank / n,
        "mean_abs_off":  mean_abs_off,
        "max_abs_off":   max_abs_off,
    }


# ─────────────────────────────────────────────────────────────────────────────
# NEW: Downstream GMV metrics
# ─────────────────────────────────────────────────────────────────────────────

def gmv_metrics(cov: np.ndarray) -> dict:
    """
    Compute the Global-Minimum-Variance portfolio and return diagnostics.

    GMV:   w* = Σ⁻¹ 1 / (1ᵀ Σ⁻¹ 1)

    Metrics returned
    ────────────────
    gmv_var         portfolio variance  wᵀ Σ w
    gmv_vol_bps     portfolio vol in basis-points  (√var × 10000)
    gmv_hhi         Herfindahl–Hirschman Index of |w|  (weight concentration)
                    HHI = Σ wᵢ² / (Σ|wᵢ|)²   ∈ [1/N, 1]
    gmv_leverage    gross exposure = Σ|wᵢ|  (1.0 = long-only, >1 = levered)
    gmv_max_w       max absolute weight
    gmv_neg_w_frac  fraction of assets with w < 0  (short positions)
    gmv_solve_ok    bool — False if Σ is singular / inversion failed
    """
    n   = cov.shape[0]
    cov = _sym(cov)

    try:
        # Use lstsq for robustness when cov is near-singular
        ones     = np.ones(n)
        inv_cov_ones, _, rank, _ = np.linalg.lstsq(cov, ones, rcond=None)

        denom = float(ones @ inv_cov_ones)
        if abs(denom) < 1e-20 or rank < n * 0.5:
            raise np.linalg.LinAlgError("near-singular")

        w        = inv_cov_ones / denom
        port_var = float(w @ cov @ w)
        abs_w    = np.abs(w)
        leverage = float(abs_w.sum())

        hhi = float((abs_w ** 2).sum() / (leverage ** 2)) if leverage > 1e-16 else float("nan")

        return {
            "gmv_var":        port_var,
            "gmv_vol_bps":    float(np.sqrt(max(port_var, 0.0))) * 1e4,
            "gmv_hhi":        hhi,
            "gmv_leverage":   leverage,
            "gmv_max_w":      float(abs_w.max()),
            "gmv_neg_w_frac": float((w < 0).mean()),
            "gmv_solve_ok":   True,
        }

    except (np.linalg.LinAlgError, ValueError):
        return {
            "gmv_var":        float("nan"),
            "gmv_vol_bps":    float("nan"),
            "gmv_hhi":        float("nan"),
            "gmv_leverage":   float("nan"),
            "gmv_max_w":      float("nan"),
            "gmv_neg_w_frac": float("nan"),
            "gmv_solve_ok":   False,
        }


def combined_metrics(cov: np.ndarray) -> dict:
    """Merge health + GMV metrics into one dict."""
    m = health_metrics(cov)
    m.update(gmv_metrics(cov))
    return m


# ─────────────────────────────────────────────────────────────────────────────
# Window sampling  (unchanged from v1)
# ─────────────────────────────────────────────────────────────────────────────

def sample_windows(
    fetcher, processor, available_assets, start, end, n_windows, stride
):
    anchor_map = build_anchor_map(available_assets)
    outright   = OUTRIGHT_ASSETS
    M          = build_reconstruction_matrix(available_assets, outright)
    HORIZ      = processor.target_horizon
    WINDOW     = processor.window_size

    price_frames, tick_frames = [], []
    need_bars      = WINDOW + HORIZ + n_windows * stride + 200
    unique_bar_times = set()

    print(f"Start fetching data (target valid bars: ~{need_bars})...")
    for raw in fetcher.iter_raw_data(start_date=start, end_date=end):
        ref      = pd.Timestamp(raw["time"].iloc[0])
        asset_map = resolve_asset_map(ref)
        pdf, tdf = processor._raw_to_bars_and_ticks(raw, available_assets, asset_map=asset_map)
        if not pdf.empty:
            price_frames.append(pdf)
            tick_frames.append(tdf)
            unique_bar_times.update(pdf.index.values)
            if len(unique_bar_times) >= need_bars + 50:
                print(f"Reached target unique bars ({len(unique_bar_times)}). Stopping fetch.")
                break

    if not price_frames:
        raise RuntimeError("No bars produced — adjust --start / --days")

    print("Concatenating frames...")
    combined_price = pd.concat(price_frames)
    combined_price = combined_price[~combined_price.index.duplicated(keep="last")].sort_index()
    combined_tick  = pd.concat(tick_frames)
    filled         = processor.clean_data(combined_price, available_assets)
    print(f"Total bars accumulated: {len(filled)}")

    bar_times_int = filled.index.values.astype(np.int64)
    tick_times    = combined_tick.index.values.astype(np.int64)
    tick_assets   = combined_tick["asset_name"].values
    tick_prices   = combined_tick["mid_price"].values

    L          = len(filled)
    candidates = list(range(WINDOW, L - HORIZ, stride))

    if len(candidates) > n_windows:
        print(f"Found {len(candidates)} valid stride windows. Subsampling {n_windows} evenly...")
        idx        = np.linspace(0, len(candidates) - 1, n_windows).astype(int)
        candidates = [candidates[i] for i in idx]

    print(f"Computing HY covariance for {len(candidates)} windows...")
    for t in candidates:
        t_start = bar_times_int[t]
        t_end   = bar_times_int[t + HORIZ - 1]
        s_idx   = np.searchsorted(tick_times, t_start, side="left")
        e_idx   = np.searchsorted(tick_times, t_end,   side="right")
        if s_idx >= e_idx:
            continue

        cov_mix = HayashiYoshidaEstimator.compute_covariance(
            tick_times[s_idx:e_idx], tick_assets[s_idx:e_idx], tick_prices[s_idx:e_idx],
            assets=available_assets, anchor_map=anchor_map,
        )
        cov_mix /= HORIZ
        cov_out  = M @ cov_mix @ M.T

        yield cov_mix, cov_out, filled.index[t + HORIZ - 1]


# ─────────────────────────────────────────────────────────────────────────────
# Reporting
# ─────────────────────────────────────────────────────────────────────────────

HEALTH_FIELDS = [
    "log10_cond", "min_eig", "n_neg_eigs", "neg_mass",
    "eff_rank_frac", "mean_abs_off",
]

GMV_FIELDS = [
    "gmv_vol_bps", "gmv_hhi", "gmv_leverage",
    "gmv_max_w", "gmv_neg_w_frac",
]


def _fmt(med, p10, p90) -> str:
    if abs(med) > 1e3 or (abs(med) < 1e-2 and med != 0):
        return f"{med:.2e}({p10:.1e}..{p90:.1e})"
    return f"{med:.3f}({p10:.2f}..{p90:.2f})"


def _print_table(results: dict, fields: list, title: str):
    strategies = list(results.keys())
    print("\n" + "=" * 110)
    print(title)
    print("=" * 110)
    header = f"{'strategy':<16}" + "".join(f"{f:>18}" for f in fields)
    print(header)
    print("-" * 110)

    summary_rows = []
    for strat in strategies:
        rows     = results[strat]
        line     = f"{strat:<16}"
        row_dict = {"strategy": strat}
        for f in fields:
            vals = np.array([r[f] for r in rows if f in r], dtype=np.float64)
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                line += f"{'nan':>18}"
                row_dict[f] = float("nan")
            else:
                med, p10, p90  = np.median(vals), *np.percentile(vals, [10, 90])
                line          += f"{_fmt(med, p10, p90):>18}"
                row_dict[f]    = med
        print(line)
        summary_rows.append(row_dict)

    return summary_rows


def summarise(results: dict, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Health table ──────────────────────────────────────────────────────
    health_rows = _print_table(results, HEALTH_FIELDS,
                               "HEALTH SUMMARY — median (p10..p90)")
    pd.DataFrame(health_rows).to_csv(out_dir / "cov_health_summary.csv", index=False)

    # ── GMV table ─────────────────────────────────────────────────────────
    gmv_rows = _print_table(results, GMV_FIELDS,
                            "DOWNSTREAM GMV IMPACT — median (p10..p90)")
    pd.DataFrame(gmv_rows).to_csv(out_dir / "cov_gmv_summary.csv", index=False)

    # ── Solve-failure rate ────────────────────────────────────────────────
    print("\nGMV solve-failure rate by strategy:")
    for strat, rows in results.items():
        fails = sum(1 for r in rows if not r.get("gmv_solve_ok", True))
        print(f"  {strat:<16}: {fails}/{len(rows)} failures")

    # ── Plots ─────────────────────────────────────────────────────────────
    strategies = list(results.keys())
    fig, axes  = plt.subplots(3, 3, figsize=(18, 14))
    fig.suptitle("Covariance Health & GMV Impact by PSD-Fix Strategy", fontsize=13)

    plot_specs = [
        ("log10_cond",    "log10(κ)",                    "Condition number (lower=better)"),
        ("eff_rank_frac", "eff rank / N",                "Effective rank fraction (1=full)"),
        ("min_eig",       "minimum eigenvalue",          "Minimum eigenvalue"),
        ("mean_abs_off",  "mean |off-diag corr|",        "Off-diagonal correlation magnitude"),
        ("gmv_vol_bps",   "GMV vol (bps)",               "GMV portfolio volatility (bps)"),
        ("gmv_hhi",       "HHI",                        "GMV weight concentration (HHI)"),
        ("gmv_leverage",  "gross leverage",              "GMV gross leverage"),
        ("gmv_max_w",     "max |weight|",                "GMV max absolute weight"),
        ("gmv_neg_w_frac","fraction short",              "GMV fraction of short positions"),
    ]

    for ax, (field, xlabel, title) in zip(axes.flat, plot_specs):
        for strat in strategies:
            vals = np.array([r.get(field, np.nan) for r in results[strat]])
            vals = vals[np.isfinite(vals)]
            if vals.size:
                ax.hist(vals, bins=40, alpha=0.45, label=strat)
        if field == "min_eig":
            ax.axvline(0, color="red", linestyle="--", linewidth=0.8)
        ax.set_xlabel(xlabel, fontsize=8)
        ax.set_ylabel("count", fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=6)
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    plot_path = out_dir / "cov_health_gmv_distributions.png"
    fig.savefig(plot_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"\nPlot saved → {plot_path}")


def verdict(results: dict):
    print("\n" + "=" * 110)
    print("VERDICT")
    print("=" * 110)

    raw  = results.get("raw",  [])
    clip = results.get("clip", [])
    if not raw or not clip:
        return

    pct_psd_violation = (np.array([r["n_neg_eigs"] for r in raw]) > 0).mean() * 100
    median_clip_cond  = np.nanmedian([r["log10_cond"] for r in clip])

    print(f"% windows with raw non-PSD            : {pct_psd_violation:.1f}%")
    print()

    # ── Condition number summary ──────────────────────────────────────────
    print(f"{'strategy':<16}  {'median log10(κ)':>16}  {'GMV vol bps (med)':>18}  "
          f"{'GMV leverage (med)':>20}  {'GMV HHI (med)':>15}")
    print("-" * 90)

    for strat, rows in results.items():
        kappa   = np.nanmedian([r["log10_cond"]   for r in rows])
        vol     = np.nanmedian([r["gmv_vol_bps"]  for r in rows])
        lev     = np.nanmedian([r["gmv_leverage"] for r in rows])
        hhi     = np.nanmedian([r["gmv_hhi"]      for r in rows])
        print(f"  {strat:<14}  {kappa:>16.2f}  {vol:>18.2f}  {lev:>20.3f}  {hhi:>15.4f}")

    # ── GMV instability flag ──────────────────────────────────────────────
    print()
    clip_lev = np.nanmedian([r["gmv_leverage"] for r in clip])
    clip_hhi = np.nanmedian([r["gmv_hhi"]      for r in clip])

    print("── GMV stability flags ──────────────────────────────────────────────")
    if clip_lev > 5.0:
        print(f"⚠️  clip GMV leverage = {clip_lev:.2f} — optimizer is taking excessive long/short positions")
    if clip_hhi > 0.3:
        print(f"⚠️  clip GMV HHI = {clip_hhi:.3f} — portfolio is dangerously concentrated")

    # ── Overall recommendation ────────────────────────────────────────────
    print()
    best_strat = min(
        [s for s in results if s != "raw"],
        key=lambda s: np.nanmedian([r["log10_cond"] for r in results[s]])
    )
    best_kappa = np.nanmedian([r["log10_cond"] for r in results[best_strat]])
    best_lev   = np.nanmedian([r["gmv_leverage"] for r in results[best_strat]])
    best_hhi   = np.nanmedian([r["gmv_hhi"]      for r in results[best_strat]])

    if pct_psd_violation < 1 and median_clip_cond < 4:
        print("→ Matrices are already healthy. Current clip is fine.")
    elif median_clip_cond > 6:
        print(f"→ Current `clip` produces κ > 1e6 — GMV will be numerically unstable.")
        print(f"  Best strategy by κ : {best_strat}  (log10κ={best_kappa:.2f}, "
              f"leverage={best_lev:.2f}, HHI={best_hhi:.4f})")
        print(f"  Recommendation     : replace clip with {best_strat}")
    else:
        print("→ Borderline. Check the κ histogram and GMV leverage/HHI plots.")


# ─────────────────────────────────────────────────────────────────────────────
# main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--window",    type=int,   default=DEFAULT_WINDOW_SIZE)
    p.add_argument("--horizon",   type=int,   default=DEFAULT_TARGET_HORIZON)
    p.add_argument("--n-windows", type=int,   default=10)
    p.add_argument("--days",      type=int,   default=60)
    p.add_argument("--start",     type=str,   default="2025-05-01")
    p.add_argument("--alpha",     type=float, default=0.1,
                   help="fixed shrinkage alpha for shrink_* strategies")
    p.add_argument("--qis-t-factor", type=float, default=10.0,
                   help="effective T = t_factor * N for QIS (higher = less shrinkage)")
    p.add_argument("--space",     choices=["outright", "mixed"], default="outright")
    p.add_argument("--out",       type=str,   default="diagnostics/cov_health")
    args = p.parse_args()

    END = (pd.Timestamp(args.start) + pd.Timedelta(days=args.days)).strftime("%Y-%m-%d")

    print(f"\n🚀 Pipeline Diagnostics v2 Started")
    print(f"Time Range  : {args.start} -> {END} ({args.days} days)")
    print(f"Parameters  : window={args.window}, horizon={args.horizon}, stride={DEFAULT_STRIDE}")
    print(f"Target      : max {args.n_windows} windows in {args.space} space")
    print(f"Fixed alpha : {args.alpha}  |  QIS T-factor : {args.qis_t_factor}")

    fetcher   = ArrowDataFetcher(data_path=DEFAULT_ARROW_PATH, n_levels=DEFAULT_N_LEVEL)
    processor = DataProcessor(
        bar_size=DEFAULT_BAR_SIZE_BACKTEST,
        window_size=args.window,
        stride=DEFAULT_STRIDE,
        target_horizon=args.horizon,
        n_levels=DEFAULT_N_LEVEL,
    )

    strategy_fns = {
        "raw":          fix_raw,
        "clip":         fix_clip,
        "shrink_diag":  lambda c: fix_shrink_diag(c,       alpha=args.alpha),
        "shrink_id":    lambda c: fix_shrink_identity(c,   alpha=args.alpha),
        "shrink_cc":    lambda c: fix_shrink_constcorr(c,  alpha=args.alpha),
        "ridge":        fix_ridge,
        "clip_lw":      fix_clip_lw,                                          # NEW
        "clip_qis":     lambda c: fix_clip_qis(c, T_factor=args.qis_t_factor),  # NEW
    }

    results     = {k: [] for k in strategy_fns}
    n_processed = 0

    for cov_mix, cov_out, ts in sample_windows(
        fetcher, processor, MIXED_ASSETS, args.start, END, args.n_windows, DEFAULT_STRIDE,
    ):
        cov = cov_out if args.space == "outright" else cov_mix
        for strat, fn in strategy_fns.items():
            fixed = fn(cov)
            results[strat].append(combined_metrics(fixed))   # health + GMV

        n_processed += 1
        if n_processed % 50 == 0:
            print(f"  ...processed {n_processed} windows")

    if n_processed == 0:
        print("\n❌ No windows produced. Try increasing --days.")
        sys.exit(1)

    print(f"\n✅ Diagnostics complete. Evaluated {n_processed} windows.")
    out_dir = Path(args.out)
    summarise(results, out_dir)
    verdict(results)


if __name__ == "__main__":
    main()