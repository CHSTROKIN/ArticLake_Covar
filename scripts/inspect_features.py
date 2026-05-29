"""Lightweight X-feature distribution inspector (no cache, no training).

Pulls 1-2 X/Y samples straight through the real DataProcessor (bypassing the
disk cache, DataLoader and any model) and prints per-channel statistics so the
``FEATURE_SPREAD_SCALE / FEATURE_MICRO_SCALE / FEATURE_DEPTH_SCALE`` constants
can be calibrated to keep every channel on a comparable O(0.1-1) scale.

It also runs a few sanity checks (OFI in [-1, 1], log-depth >= 0, no NaN/Inf,
spread vs outright rows separated) on the freshly engineered microstructure
features.

Example:
    python scripts/inspect_features.py --start 2025-09-01 --days 3
"""

import argparse
import logging

import numpy as np
import pandas as pd

from artic_lake.data import (
    ArrowDataFetcher,
    DataProcessor,
    MIXED_ASSETS,
    OUTRIGHT_ASSETS,
)
from artic_lake.data.curated_assets import resolve_asset_map
from artic_lake.data.constants import (
    FEATURE_SPREAD_SCALE,
    FEATURE_MICRO_SCALE,
    FEATURE_DEPTH_SCALE,
)
from artic_lake.config.constants import DEFAULT_ARROW_PATH, BACKTEST_TRAIN_START

logging.basicConfig(level=logging.WARNING)


def channel_names(n_levels: int) -> list:
    names = [
        "ret (ch0)",
        "logBidSz (ch1)",
        "logOffSz (ch2)",
        "OFI (ch3)",
        "relSpread (ch4)",
        "microDev (ch5)",
    ]
    for k in range(2, n_levels + 1):
        names += [f"logBidDepth_{k}", f"logOffDepth_{k}", f"bidSize_{k}", f"offSize_{k}"]
    return names


# Channel index -> the scale constant it was divided by in process_data, so we
# can back out the raw magnitude and suggest a recalibrated divisor.
def scaled_channels(n_levels: int) -> dict:
    out = {4: ("FEATURE_SPREAD_SCALE", FEATURE_SPREAD_SCALE),
           5: ("FEATURE_MICRO_SCALE", FEATURE_MICRO_SCALE)}
    for j in range(n_levels - 1):
        base = 6 + 4 * j
        out[base + 0] = ("FEATURE_DEPTH_SCALE", FEATURE_DEPTH_SCALE)
        out[base + 1] = ("FEATURE_DEPTH_SCALE", FEATURE_DEPTH_SCALE)
    return out


def main(a):
    fetcher = ArrowDataFetcher(
        data_path=a.arrow_path, n_levels=a.n_levels, chunk_rows=a.chunk_rows
    )
    proc = DataProcessor(
        bar_size=a.bar_size,
        window_size=a.window_size,
        stride=a.stride,
        target_horizon=a.target_horizon,
        n_levels=a.n_levels,
    )
    mixed = list(MIXED_ASSETS)
    outright = list(OUTRIGHT_ASSETS)

    end = a.end or (pd.Timestamp(a.start) + pd.Timedelta(days=a.days)).strftime("%Y-%m-%d")
    print(f"Streaming {a.arrow_path}  [{a.start} -> {end}]  bar={a.bar_size} "
          f"window={a.window_size} horizon={a.target_horizon} n_levels={a.n_levels}")

    raw = fetcher.iter_raw_data(start_date=a.start, end_date=end)
    stream = proc.iter_process(raw, mixed, outright, get_asset_map=resolve_asset_map)

    X = Y = None
    for Xc, Yc, Vc, Pc, Pe, Tc in stream:
        if len(Tc) > 0 and Xc.shape[0] > 0:
            X, Y = Xc, Yc
            break

    if X is None:
        print("No samples produced — widen the date range with --days / --end.")
        return

    n = min(a.n_samples, X.shape[0])
    Xs = X[:n]  # (n, window, n_assets, n_features)
    n_feat = X.shape[-1]
    expected = 6 + 4 * (a.n_levels - 1)
    names = channel_names(a.n_levels)
    spread_mask = np.array(["-" in m for m in mixed])

    print(f"\nX shape {X.shape}; Y shape {Y.shape}; inspecting {n} sample(s)")
    print(f"n_features = {n_feat}  (expected {expected})  "
          f"{'OK' if n_feat == expected else 'MISMATCH!'}")
    print(f"spread rows: {int(spread_mask.sum())}/{len(mixed)}  "
          f"outright rows: {int((~spread_mask).sum())}\n")

    hdr = (f"{'channel':<16}{'grp':<9}{'min':>11}{'p1':>11}{'mean':>11}"
           f"{'p99':>11}{'max':>11}{'std':>11}{'nan':>6}{'inf':>6}")
    print(hdr)
    print("-" * len(hdr))
    for ci, nm in enumerate(names):
        chan = Xs[:, :, :, ci]
        for grp, mask in (("outright", ~spread_mask), ("spread", spread_mask)):
            v = chan[:, :, mask].ravel()
            n_nan = int(np.isnan(v).sum())
            n_inf = int(np.isinf(v).sum())
            vf = v[np.isfinite(v)]
            if vf.size == 0:
                print(f"{nm:<16}{grp:<9}{'--':>11}{'':>44}{n_nan:>6}{n_inf:>6}")
                continue
            print(f"{nm:<16}{grp:<9}{vf.min():>11.3e}{np.percentile(vf, 1):>11.3e}"
                  f"{vf.mean():>11.3e}{np.percentile(vf, 99):>11.3e}{vf.max():>11.3e}"
                  f"{vf.std():>11.3e}{n_nan:>6}{n_inf:>6}")

    # ── Sanity checks ─────────────────────────────────────────────────────────
    print("\nSanity checks")
    print("-" * 40)
    ofi = Xs[:, :, :, 3]
    ofi_ok = np.nanmax(np.abs(ofi[np.isfinite(ofi)])) <= 1.0 + 1e-6
    print(f"OFI within [-1, 1]:            {'PASS' if ofi_ok else 'FAIL'}")

    depth_idx = [6 + 4 * j + d for j in range(a.n_levels - 1) for d in (0, 1)]
    if depth_idx:
        dvals = Xs[:, :, :, depth_idx]
        dvals = dvals[np.isfinite(dvals)]
        depth_ok = bool((dvals >= -1e-6).all()) if dvals.size else True
        print(f"log-depth >= 0:               {'PASS' if depth_ok else 'FAIL'}")

    finite_ok = bool(np.isfinite(Xs).all())
    print(f"all channels finite (no NaN/Inf): {'PASS' if finite_ok else 'FAIL'}")

    # ── Calibration suggestion ────────────────────────────────────────────────
    print("\nScale calibration (target |p99| ~ 1.0 to match ch0 magnitude)")
    print("-" * 72)
    print(f"{'channel':<16}{'const':<22}{'current':>12}{'p99|x|':>11}{'suggest':>12}")
    sc = scaled_channels(a.n_levels)
    seen = {}
    for ci, (cname, cval) in sc.items():
        v = Xs[:, :, :, ci]
        vf = np.abs(v[np.isfinite(v)])
        if vf.size == 0:
            continue
        p99 = float(np.percentile(vf, 99))
        suggest = cval * max(p99, 1e-12)
        seen.setdefault(cname, []).append((cval, suggest))
        print(f"{names[ci]:<16}{cname:<22}{cval:>12.2e}{p99:>11.3e}{suggest:>12.2e}")
    print("\nPer-constant median suggestion (use to update data/constants.py):")
    for cname, rows in seen.items():
        cur = rows[0][0]
        med = float(np.median([s for _, s in rows]))
        print(f"  {cname:<22} current={cur:.2e}   suggested~{med:.2e}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arrow_path", type=str, default=DEFAULT_ARROW_PATH)
    p.add_argument("--start", type=str, default=BACKTEST_TRAIN_START)
    p.add_argument("--end", type=str, default=None, help="Override; otherwise start + --days.")
    p.add_argument("--days", type=int, default=3, help="Window length when --end is omitted.")
    p.add_argument("--bar_size", type=str, default="5min")
    p.add_argument("--window_size", type=int, default=64,
                   help="Small by default — channel values are per-bar, independent of window.")
    p.add_argument("--target_horizon", type=int, default=16)
    p.add_argument("--stride", type=int, default=64)
    p.add_argument("--n_levels", type=int, default=10)
    p.add_argument("--n_samples", type=int, default=2)
    p.add_argument("--chunk_rows", type=int, default=1_000_000)
    main(p.parse_args())
