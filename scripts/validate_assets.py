"""Validate arrow dataset: report metals and contracts found, save to CSV."""

import argparse
import logging
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

from artic_lake.config.constants import DEFAULT_ARROW_PATH, DEFAULT_ARROW_PATH_2, DEFAULT_N_TENORS
from artic_lake.data.arrow_fetcher import ArrowDataFetcher

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser(description="Validate metals and contracts in arrow dataset.")
    p.add_argument("--arrow-path", default=DEFAULT_ARROW_PATH,
                   help=f"Glob pattern for arrow files (default: {DEFAULT_ARROW_PATH})")
    p.add_argument("--arrow-path-2", default=DEFAULT_ARROW_PATH_2,
                   help=f"Optional second glob pattern (e.g. {DEFAULT_ARROW_PATH_2})")
    p.add_argument("--max-tenors", type=int, default=DEFAULT_N_TENORS,
                   help="Max contracts per metal to consider (default: %(default)s)")
    p.add_argument("--min-total-size", type=float, default=1.0,
                   help="Min bid+ask size for liquidity filter (default: %(default)s)")
    p.add_argument("--force-refresh", action="store_true",
                   help="Ignore cache and rescan all files")
    p.add_argument("--output-csv", default="validation_assets.csv",
                   help="Output CSV path (default: %(default)s)")
    return p.parse_args()


def discover_and_group(arrow_path: str, max_tenors: int, min_total_size: float,
                       force_refresh: bool) -> list[str]:
    fetcher = ArrowDataFetcher(data_path=arrow_path, max_tenors=max_tenors)
    assets = fetcher.peek_available_assets(force_refresh=force_refresh,
                                           min_total_size=min_total_size)
    return assets


def build_summary(assets: list[str]) -> pd.DataFrame:
    metal_to_contracts: dict[str, list[str]] = defaultdict(list)
    for asset in assets:
        # Format: "{metal_name}_{contract}" e.g. "Copper (Cu)_3M"
        # Metal names never contain "_", so split on first "_" is safe.
        if "_" not in asset:
            logger.warning("Unexpected asset format (no underscore): %s — skipping", asset)
            continue
        metal, contract = asset.split("_", 1)
        metal_to_contracts[metal].append(contract)

    rows = []
    for metal in sorted(metal_to_contracts):
        contracts = sorted(metal_to_contracts[metal])
        rows.append({
            "metal": metal,
            "n_contracts": len(contracts),
            "contracts": ", ".join(contracts),
        })
    return pd.DataFrame(rows, columns=["metal", "n_contracts", "contracts"])


def print_summary(df: pd.DataFrame, source_label: str):
    n_metals = len(df)
    total_assets = df["n_contracts"].sum()
    print(f"\n=== {source_label} ===")
    print(f"Metals found: {n_metals}  |  Total assets: {total_assets}")
    print(df.to_string(index=False))


def main():
    args = parse_args()

    paths = [args.arrow_path]
    if args.arrow_path_2:
        paths.append(args.arrow_path_2)

    all_rows = []
    for path in paths:
        logger.info("Scanning: %s", path)
        assets = discover_and_group(path, args.max_tenors, args.min_total_size, args.force_refresh)
        if not assets:
            logger.warning("No assets discovered for path: %s", path)
            continue
        df = build_summary(assets)
        df.insert(0, "source", path)
        print_summary(df.drop(columns="source"), source_label=path)
        all_rows.append(df)

    if not all_rows:
        logger.error("No assets found across all paths. Check arrow-path and data files.")
        sys.exit(1)

    result = pd.concat(all_rows, ignore_index=True)
    out = Path(args.output_csv)
    result.to_csv(out, index=False)
    print(f"\nSaved to: {out.resolve()}")


if __name__ == "__main__":
    main()
