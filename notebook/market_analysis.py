"""
Market Analysis Script for LME Metal Futures

Reads tick data from Arrow files, builds OHLCV bars, and produces:
  - Candlestick bar charts with volume
  - MACD + RSI + Bollinger Bands panel
  - Realized volatility & regime analysis (low / medium / high)
  - Cross-asset correlation heatmap
  - Annualized volatility summary bar chart

Usage:
  python scripts/market_analysis.py \
    --arrow_path "dataset/*.arrow" \
    --start_date 2025-08-01 \
    --end_date   2025-08-10 \
    --bar_size   5min \
    --out_dir    market_analysis_output
"""

import os
import sys
import logging
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from matplotlib.gridspec import GridSpec
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from artic_lake.data.arrow_fetcher import ArrowDataFetcher
from artic_lake.data.constants import SYMBOL_MAP
from artic_lake.config.constants import DEFAULT_ARROW_PATH

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Bar building
# ─────────────────────────────────────────────────────────────────────────────

def build_ohlcv_bars(
    fetcher: ArrowDataFetcher,
    asset: str,
    start_date: str,
    end_date: str,
    bar_size: str = "5min",
) -> pd.DataFrame:
    """
    Stream raw ticks for one asset and aggregate to OHLCV bars.

    Parameters
    ----------
    asset : "MetalName_ContractCode", e.g. "Copper (Cu)_CAD3M"

    Returns
    -------
    DataFrame with columns: open, high, low, close, volume, vwap
    """
    symbol_rev = {v: k for k, v in SYMBOL_MAP.items()}
    metal_name, contract = asset.rsplit("_", 1)
    symbol_code = symbol_rev.get(metal_name)
    if symbol_code is None:
        raise ValueError(f"Unknown metal '{metal_name}'. Known: {list(symbol_rev)}")

    records: List[pd.DataFrame] = []
    for raw_chunk in fetcher.iter_raw_data(start_date=start_date, end_date=end_date):
        mask = (raw_chunk["symbol"] == symbol_code) & (raw_chunk["contract"] == contract)
        chunk = raw_chunk[mask]
        if chunk.empty:
            continue
        chunk = chunk[(chunk["bestBid"] > 0) & (chunk["bestOffer"] > 0)].copy()
        if chunk.empty:
            continue
        chunk["mid_price"] = (chunk["bestBid"] + chunk["bestOffer"]) / 2.0
        chunk["volume"] = chunk["bestBidSize"] + chunk["bestOfferSize"]
        records.append(chunk[["time", "mid_price", "volume"]].set_index("time"))

    if not records:
        logger.warning("No data found for %s in [%s, %s]", asset, start_date, end_date)
        return pd.DataFrame()

    ticks = pd.concat(records).sort_index()

    mid = ticks["mid_price"]
    vol = ticks["volume"]

    bars = mid.resample(bar_size).ohlc()
    bars["volume"] = vol.resample(bar_size).sum()
    dollar_vol = (mid * vol).resample(bar_size).sum()
    bars["vwap"] = dollar_vol / bars["volume"].replace(0, np.nan)
    bars = bars.dropna(subset=["open"])
    return bars


# ─────────────────────────────────────────────────────────────────────────────
# Technical indicators
# ─────────────────────────────────────────────────────────────────────────────

def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def compute_macd(
    close: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Return (macd_line, signal_line, histogram)."""
    macd = _ema(close, fast) - _ema(close, slow)
    sig = _ema(macd, signal)
    return macd, sig, macd - sig


def compute_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    avg_gain = delta.clip(lower=0).ewm(com=window - 1, adjust=False).mean()
    avg_loss = (-delta.clip(upper=0)).ewm(com=window - 1, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def compute_bollinger_bands(
    close: pd.Series, window: int = 20, n_std: float = 2.0
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Return (upper, mid, lower)."""
    mid = close.rolling(window).mean()
    std = close.rolling(window).std()
    return mid + n_std * std, mid, mid - n_std * std


def compute_atr(bars: pd.DataFrame, window: int = 14) -> pd.Series:
    hl = bars["high"] - bars["low"]
    hc = (bars["high"] - bars["close"].shift(1)).abs()
    lc = (bars["low"] - bars["close"].shift(1)).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    return tr.rolling(window).mean()


def compute_realized_vol(
    close: pd.Series,
    window: int = 20,
    bars_per_year: int = 252 * 96,  # 5-min bars on ~8h LME session
) -> pd.Series:
    log_ret = np.log(close / close.shift(1))
    return log_ret.rolling(window).std() * np.sqrt(bars_per_year)


def volatility_regimes(rv: pd.Series) -> pd.Series:
    """Label each bar as 'low', 'medium', or 'high' volatility."""
    q33, q67 = rv.quantile(0.33), rv.quantile(0.67)
    out = pd.Series("medium", index=rv.index, dtype=object)
    out[rv <= q33] = "low"
    out[rv > q67] = "high"
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _bar_width(index: pd.DatetimeIndex, bar_size: str) -> float:
    """Return a width in days suitable for ax.bar on a datetime axis."""
    td = pd.tseries.frequencies.to_offset(bar_size)
    if td is not None:
        return pd.Timedelta(td).total_seconds() / 86400 * 0.7
    # Fallback: infer from index
    if len(index) > 1:
        med = pd.Series(index).diff().dropna().median()
        return med.total_seconds() / 86400 * 0.7
    return 1 / 288  # 5-min default


def _safe_name(asset: str) -> str:
    return asset.replace(" ", "_").replace("(", "").replace(")", "")


# ─────────────────────────────────────────────────────────────────────────────
# Plot: candlestick bar chart
# ─────────────────────────────────────────────────────────────────────────────

def plot_bar_chart(
    bars: pd.DataFrame,
    asset: str,
    out_dir: Path,
    bar_size: str = "5min",
    max_bars: Optional[int] = None,
):
    if bars.empty:
        return
    df = bars.tail(max_bars).copy() if max_bars else bars.copy()
    width = _bar_width(df.index, bar_size)

    up = df["close"] >= df["open"]
    colors = np.where(up, "#26a69a", "#ef5350")

    fig, (ax_price, ax_vol) = plt.subplots(
        2, 1, figsize=(16, 8),
        gridspec_kw={"height_ratios": [3, 1]},
        sharex=True,
    )
    fig.suptitle(f"Bar Chart  —  {asset}", fontsize=13, fontweight="bold")

    # Candlestick bodies
    body_bottoms = np.minimum(df["open"].values, df["close"].values)
    body_heights = np.abs(df["close"].values - df["open"].values)
    ax_price.bar(df.index, body_heights, bottom=body_bottoms,
                 color=colors, width=width, zorder=2)
    ax_price.vlines(df.index, df["low"].values, df["high"].values,
                    color=colors, linewidth=0.8, zorder=1)

    # VWAP overlay
    if "vwap" in df.columns:
        ax_price.plot(df.index, df["vwap"], color="orange",
                      linewidth=0.9, alpha=0.8, label="VWAP")
        ax_price.legend(loc="upper left", fontsize=8)

    ax_price.set_ylabel("Mid Price")
    ax_price.grid(True, alpha=0.3)

    ax_vol.bar(df.index, df["volume"].values, color=colors, width=width, alpha=0.85)
    ax_vol.set_ylabel("Volume\n(bid+ask size)")
    ax_vol.grid(True, alpha=0.3)
    ax_vol.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    plt.setp(ax_vol.get_xticklabels(), rotation=30, ha="right", fontsize=8)

    plt.tight_layout()
    fname = out_dir / f"bar_chart_{_safe_name(asset)}.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Saved: %s", fname)


# ─────────────────────────────────────────────────────────────────────────────
# Plot: MACD + RSI + Bollinger Bands
# ─────────────────────────────────────────────────────────────────────────────

def plot_macd_analysis(
    bars: pd.DataFrame,
    asset: str,
    out_dir: Path,
    bar_size: str = "5min",
    max_bars: Optional[int] = None,
):
    if bars.empty or len(bars) < 30:
        return
    df = bars.tail(max_bars).copy() if max_bars else bars.copy()
    close = df["close"]
    width = _bar_width(df.index, bar_size)

    macd, sig, hist = compute_macd(close)
    rsi = compute_rsi(close)
    bb_upper, bb_mid, bb_lower = compute_bollinger_bands(close)
    atr = compute_atr(df)

    fig = plt.figure(figsize=(16, 14))
    gs = GridSpec(5, 1, figure=fig,
                  height_ratios=[3, 1.5, 1.5, 1, 1], hspace=0.06)
    ax_p = fig.add_subplot(gs[0])
    ax_m = fig.add_subplot(gs[1], sharex=ax_p)
    ax_r = fig.add_subplot(gs[2], sharex=ax_p)
    ax_a = fig.add_subplot(gs[3], sharex=ax_p)
    ax_v = fig.add_subplot(gs[4], sharex=ax_p)

    fig.suptitle(f"Technical Analysis  —  {asset}", fontsize=13, fontweight="bold")

    # ── Price + Bollinger Bands ───────────────────────────────────────────────
    ax_p.plot(df.index, close, color="black", linewidth=1, label="Close")
    ax_p.plot(df.index, bb_upper, "b--", linewidth=0.8, alpha=0.6, label="BB ±2σ")
    ax_p.plot(df.index, bb_mid, "b-", linewidth=0.8, alpha=0.4, label="BB Mid (SMA20)")
    ax_p.plot(df.index, bb_lower, "b--", linewidth=0.8, alpha=0.6)
    ax_p.fill_between(df.index, bb_upper, bb_lower, alpha=0.06, color="royalblue")
    if "vwap" in df.columns:
        ax_p.plot(df.index, df["vwap"], color="orange", linewidth=0.9,
                  alpha=0.8, label="VWAP")
    ax_p.set_ylabel("Price")
    ax_p.legend(loc="upper left", fontsize=8, ncol=2)
    ax_p.grid(True, alpha=0.3)
    plt.setp(ax_p.get_xticklabels(), visible=False)

    # ── MACD ─────────────────────────────────────────────────────────────────
    hist_colors = ["#26a69a" if h >= 0 else "#ef5350" for h in hist]
    ax_m.bar(df.index, hist, color=hist_colors, width=width, label="Histogram")
    ax_m.plot(df.index, macd, color="royalblue", linewidth=1, label="MACD (12,26)")
    ax_m.plot(df.index, sig, color="orange", linewidth=1, label="Signal (9)")
    ax_m.axhline(0, color="black", linewidth=0.5)
    ax_m.set_ylabel("MACD")
    ax_m.legend(loc="upper left", fontsize=8)
    ax_m.grid(True, alpha=0.3)
    plt.setp(ax_m.get_xticklabels(), visible=False)

    # ── RSI ──────────────────────────────────────────────────────────────────
    ax_r.plot(df.index, rsi, color="purple", linewidth=1)
    ax_r.axhline(70, color="red", linestyle="--", linewidth=0.8, alpha=0.7, label="Overbought (70)")
    ax_r.axhline(30, color="green", linestyle="--", linewidth=0.8, alpha=0.7, label="Oversold (30)")
    ax_r.fill_between(df.index, 70, 100, alpha=0.06, color="red")
    ax_r.fill_between(df.index, 0, 30, alpha=0.06, color="green")
    ax_r.set_ylim(0, 100)
    ax_r.set_ylabel("RSI (14)")
    ax_r.legend(loc="upper left", fontsize=8)
    ax_r.grid(True, alpha=0.3)
    plt.setp(ax_r.get_xticklabels(), visible=False)

    # ── ATR ──────────────────────────────────────────────────────────────────
    ax_a.plot(df.index, atr, color="darkorange", linewidth=1)
    ax_a.set_ylabel("ATR (14)")
    ax_a.grid(True, alpha=0.3)
    plt.setp(ax_a.get_xticklabels(), visible=False)

    # ── Volume ───────────────────────────────────────────────────────────────
    up = df["close"] >= df["open"]
    vol_colors = np.where(up, "#26a69a", "#ef5350")
    ax_v.bar(df.index, df["volume"], color=vol_colors, width=width)
    ax_v.set_ylabel("Volume")
    ax_v.grid(True, alpha=0.3)
    ax_v.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    plt.setp(ax_v.get_xticklabels(), rotation=30, ha="right", fontsize=8)

    plt.tight_layout()
    fname = out_dir / f"macd_{_safe_name(asset)}.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Saved: %s", fname)


# ─────────────────────────────────────────────────────────────────────────────
# Plot: volatility regime timeline (all assets)
# ─────────────────────────────────────────────────────────────────────────────

def plot_volatility_analysis(
    bars_dict: Dict[str, pd.DataFrame],
    out_dir: Path,
    rv_window: int = 20,
):
    valid = {k: v for k, v in bars_dict.items()
             if not v.empty and len(v) >= rv_window + 2}
    if not valid:
        return

    n = len(valid)
    fig, axes = plt.subplots(n, 1, figsize=(16, 4 * n), sharex=False)
    if n == 1:
        axes = [axes]
    fig.suptitle("Realized Volatility & Regimes", fontsize=13, fontweight="bold")

    palette = {"low": "#66bb6a", "medium": "#ffa726", "high": "#ef5350"}

    for ax, (asset, bars) in zip(axes, valid.items()):
        rv = compute_realized_vol(bars["close"], window=rv_window)
        rv_pct = rv * 100
        regimes = volatility_regimes(rv.dropna())

        ax.plot(rv.index, rv_pct, color="steelblue", linewidth=0.8, label="Ann. Vol (%)")
        for regime, color in palette.items():
            mask = regimes.reindex(rv.index).fillna("medium") == regime
            ax.fill_between(rv.index, 0, rv_pct, where=mask,
                            alpha=0.3, color=color, label=regime.capitalize())

        ax.set_title(asset, fontsize=10)
        ax.set_ylabel("Ann. Vol (%)")
        ax.legend(loc="upper right", fontsize=7, ncol=4)
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))

    plt.tight_layout()
    fname = out_dir / "volatility_regimes.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Saved: %s", fname)


# ─────────────────────────────────────────────────────────────────────────────
# Plot: cross-asset correlation heatmap
# ─────────────────────────────────────────────────────────────────────────────

def plot_correlation_heatmap(bars_dict: Dict[str, pd.DataFrame], out_dir: Path):
    closes = {k: v["close"] for k, v in bars_dict.items() if not v.empty}
    if len(closes) < 2:
        return

    price_df = pd.DataFrame(closes).ffill().dropna()
    log_ret = np.log(price_df / price_df.shift(1)).dropna()
    corr = log_ret.corr()

    short_labels = [a.split("_")[0].replace("Aluminum (Al)", "Al")
                     .replace("Copper (Cu)", "Cu")
                     .replace("Nickel (Ni)", "Ni")
                     .replace("Lead (Pb)", "Pb")
                     .replace("Zinc (Zn)", "Zn")
                    + "\n" + a.split("_")[1]
                    for a in corr.columns]

    fig, ax = plt.subplots(figsize=(max(8, len(corr) * 1.2), max(6, len(corr))))
    sns.heatmap(
        corr, annot=True, fmt=".2f", cmap="coolwarm",
        center=0, vmin=-1, vmax=1, square=True, ax=ax,
        xticklabels=short_labels, yticklabels=short_labels,
        linewidths=0.5,
    )
    ax.set_title("Return Correlation Matrix (All Assets)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fname = out_dir / "correlation_heatmap.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Saved: %s", fname)


# ─────────────────────────────────────────────────────────────────────────────
# Plot: volatility summary bar chart
# ─────────────────────────────────────────────────────────────────────────────

def plot_volatility_summary(bars_dict: Dict[str, pd.DataFrame], out_dir: Path):
    summary: Dict[str, float] = {}
    for asset, bars in bars_dict.items():
        if bars.empty or len(bars) < 22:
            continue
        rv = compute_realized_vol(bars["close"], window=20)
        summary[asset] = float(rv.dropna().mean() * 100)

    if not summary:
        return

    labels = [
        a.replace("Aluminum (Al)", "Al")
         .replace("Copper (Cu)", "Cu")
         .replace("Nickel (Ni)", "Ni")
         .replace("Lead (Pb)", "Pb")
         .replace("Zinc (Zn)", "Zn")
        for a in summary
    ]
    values = list(summary.values())
    cmap = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(values)))

    fig, ax = plt.subplots(figsize=(max(10, len(values) * 1.8), 5))
    bars_h = ax.bar(labels, values, color=cmap, edgecolor="white", width=0.6)
    ax.bar_label(bars_h, fmt="%.1f%%", padding=4, fontsize=9)
    ax.set_ylabel("Mean Annualized Volatility (%)")
    ax.set_title("Average Realized Volatility by Asset", fontsize=13, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    fname = out_dir / "volatility_summary.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Saved: %s", fname)


# ─────────────────────────────────────────────────────────────────────────────
# Plot: rolling correlation over time between two assets
# ─────────────────────────────────────────────────────────────────────────────

def plot_rolling_correlation(
    bars_dict: Dict[str, pd.DataFrame],
    out_dir: Path,
    window: int = 60,
    max_pairs: int = 30,
):
    closes = {k: v["close"] for k, v in bars_dict.items() if not v.empty}
    if len(closes) < 2:
        return

    price_df = pd.DataFrame(closes).ffill().dropna()
    log_ret = np.log(price_df / price_df.shift(1)).dropna()

    assets = list(closes.keys())
    pairs = [(assets[i], assets[j])
             for i in range(len(assets)) for j in range(i + 1, len(assets))]

    if len(pairs) > max_pairs:
        logger.warning(
            "plot_rolling_correlation: %d pairs exceed max_pairs=%d; "
            "truncating to first %d pairs to avoid OOM.",
            len(pairs), max_pairs, max_pairs,
        )
        pairs = pairs[:max_pairs]

    n = len(pairs)
    ncols = min(2, n)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(14 * ncols, 4 * nrows), squeeze=False)
    fig.suptitle(f"Rolling Correlation (window={window} bars)", fontsize=13, fontweight="bold")

    for idx, (a1, a2) in enumerate(pairs):
        row, col = divmod(idx, ncols)
        ax = axes[row][col]
        rc = log_ret[a1].rolling(window).corr(log_ret[a2])
        ax.plot(rc.index, rc, linewidth=0.8, color="steelblue")
        ax.axhline(0, color="black", linewidth=0.5)
        ax.axhline(0.5, color="green", linestyle="--", linewidth=0.7, alpha=0.6)
        ax.axhline(-0.5, color="red", linestyle="--", linewidth=0.7, alpha=0.6)
        ax.fill_between(rc.index, rc, 0,
                        where=(rc >= 0), alpha=0.15, color="green")
        ax.fill_between(rc.index, rc, 0,
                        where=(rc < 0), alpha=0.15, color="red")
        short = lambda s: s.split("_")[0].split("(")[-1].rstrip(")") + "_" + s.split("_")[1]
        ax.set_title(f"{short(a1)}  vs  {short(a2)}", fontsize=9)
        ax.set_ylim(-1.05, 1.05)
        ax.set_ylabel("Correlation")
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
        plt.setp(ax.get_xticklabels(), rotation=20, ha="right", fontsize=7)

    # Hide unused subplots
    for idx in range(n, nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row][col].set_visible(False)

    plt.tight_layout()
    fname = out_dir / "rolling_correlation.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Saved: %s", fname)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Market analysis for LME metal futures (tick → bars → indicators)"
    )
    parser.add_argument(
        "--arrow_path", type=str,
        default="/rds/general/user/hq122/home/ArticLake_Covar/dataset/*.arrow",
    )
    parser.add_argument("--start_date", type=str, default="2025-08-01")
    parser.add_argument("--end_date",   type=str, default="2025-08-10")
    parser.add_argument(
        "--bar_size", type=str, default="5min",
        help="Pandas resample rule: '1min', '5min', '1h', etc.",
    )
    parser.add_argument(
        "--assets", type=str, nargs="+",
        help="Explicit asset names e.g. 'Copper (Cu)_CAD3M'. "
             "If omitted, the first tenor of each discovered metal is used.",
    )
    parser.add_argument(
        "--n_tenors", type=int, default=1,
        help="Number of tenors per metal when auto-discovering assets.",
    )
    parser.add_argument("--out_dir",  type=str, default="market_analysis_output")
    parser.add_argument("--max_bars", type=int, default=500,
                        help="Max bars shown in per-asset charts.")
    parser.add_argument(
        "--rv_window", type=int, default=20,
        help="Rolling window (in bars) for realized volatility.",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fetcher = ArrowDataFetcher(data_path=args.arrow_path, max_tenors=args.n_tenors)

    # Resolve asset list
    if args.assets:
        assets = args.assets
    else:
        discovered = fetcher.peek_available_assets()
        seen_metals: set = set()
        assets = []
        for a in discovered:
            metal = a.rsplit("_", 1)[0]
            if metal not in seen_metals:
                assets.append(a)
                seen_metals.add(metal)
        if not assets:
            logger.error("No assets discovered. Check --arrow_path.")
            sys.exit(1)

    logger.info("Analysing %d assets: %s", len(assets), assets)

    # ── Build bars ─────────────────────────────────────────────────────────────
    bars_dict: Dict[str, pd.DataFrame] = {}
    for asset in assets:
        logger.info("Building %s bars for %s ...", args.bar_size, asset)
        bars = build_ohlcv_bars(
            fetcher, asset, args.start_date, args.end_date, args.bar_size
        )
        bars_dict[asset] = bars
        logger.info("  → %d bars", len(bars))

    # ── Per-asset charts ───────────────────────────────────────────────────────
    for asset, bars in bars_dict.items():
        plot_bar_chart(bars, asset, out_dir,
                       bar_size=args.bar_size, max_bars=args.max_bars)
        plot_macd_analysis(bars, asset, out_dir,
                           bar_size=args.bar_size, max_bars=args.max_bars)

    # ── Multi-asset charts ─────────────────────────────────────────────────────
    plot_volatility_analysis(bars_dict, out_dir, rv_window=args.rv_window)
    plot_rolling_correlation(bars_dict, out_dir, window=args.rv_window * 3)
    plot_correlation_heatmap(bars_dict, out_dir)
    plot_volatility_summary(bars_dict, out_dir)

    logger.info("All charts saved to %s/", out_dir)


if __name__ == "__main__":
    main()
