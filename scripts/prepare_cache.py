"""Prepare reusable bar features, prices, returns and HY labels from Arrow ticks."""

import argparse
import logging
import time
from pathlib import Path

from artic_lake.config import constants as cfg
from artic_lake.data.prepare import prepare_cache
from artic_lake.data.prepared import PreparedCache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arrow_path", default=cfg.DEFAULT_ARROW_PATH, help="Arrow directory or glob")
    parser.add_argument("--output", required=True, type=Path, help="Dedicated cache directory")
    parser.add_argument("--verify_only", action="store_true", help="Check all shards offline")
    parser.add_argument("--stage_dir", type=Path, help="Copy one file at a time to local scratch")
    parser.add_argument("--chunk_rows", type=int, default=250_000, help="Arrow scan batch size")
    parser.add_argument("--shard_bars", type=int, default=288, help="Feature rows per output shard")
    parser.add_argument("--train_start", default=cfg.TRAIN_START)
    parser.add_argument("--train_end", default=cfg.TRAIN_END)
    parser.add_argument("--test_start", default=cfg.TRAIN_TEST_START)
    parser.add_argument("--test_end", default=cfg.TRAIN_TEST_END)
    parser.add_argument("--n_splits", type=int, default=cfg.DEFAULT_N_SPLITS)
    parser.add_argument("--fold_idx", type=int, default=-1)
    parser.add_argument("--bar_size", default=cfg.DEFAULT_BAR_SIZE_TRAIN)
    parser.add_argument("--n_levels", type=int, default=cfg.DEFAULT_N_LEVEL)
    parser.add_argument("--window_size", type=int, default=cfg.DEFAULT_WINDOW_SIZE)
    parser.add_argument("--stride", type=int, default=cfg.DEFAULT_STRIDE)
    parser.add_argument("--target_size", type=int, default=cfg.DEFAULT_TARGET_HORIZON)
    args = parser.parse_args()
    started = time.monotonic()
    if args.verify_only:
        PreparedCache(args.output).verify()
        print(f"Verified all shards in {args.output}")
        return
    options = vars(args).copy()
    options.pop("verify_only")
    build = {k: options.pop(k) for k in ("arrow_path", "chunk_rows", "shard_bars", "stage_dir")}
    root = options.pop("output")
    manifest = prepare_cache(root, options=options, **build)
    for split, parts in manifest["parts"].items():
        print(f"{split}: {sum(p['bars'] for p in parts):,} bars, "
              f"{sum(p['samples'] for p in parts):,} usable samples")
    size = sum((root / p["file"]).stat().st_size
               for parts in manifest["parts"].values() for p in parts)
    print(f"Compressed shards: {size / 2**20:.2f} MiB")
    print(f"Ready in {time.monotonic() - started:.1f}s. Use --prepared_cache {root}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
