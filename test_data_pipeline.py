#!/usr/bin/env python
"""Quick test of the fixed data pipeline."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import torch
from src.data import ArrowDataFetcher, DataProcessor, create_time_split_dataloaders, CacheManager
from config.constants import (
    DEFAULT_ASSETS, DEFAULT_ARROW_PATH, DEFAULT_BAR_SIZE_BACKTEST,
    BACKTEST_TRAIN_START, BACKTEST_TRAIN_END, BACKTEST_TEST_START, BACKTEST_TEST_END,
)

print("Testing data pipeline fix...")

fetcher = ArrowDataFetcher(data_path=DEFAULT_ARROW_PATH, max_tenors=3)
processor = DataProcessor(
    bar_size=DEFAULT_BAR_SIZE_BACKTEST,
    window_size=100,
    stride=10,
    target_horizon=60
)
cache_manager = CacheManager(cache_enabled=False)

discovered_assets = fetcher.peek_available_assets()
available_assets = list(discovered_assets)[:15]

print(f"Using {len(available_assets)} assets: {available_assets[:3]}...")

try:
    _, _, test_loader = create_time_split_dataloaders(
        fetcher=fetcher,
        processor=processor,
        cache_manager=cache_manager,
        available_assets=available_assets,
        train_start=BACKTEST_TRAIN_START,
        train_end=BACKTEST_TRAIN_END,
        test_start=BACKTEST_TEST_START,
        test_end=BACKTEST_TEST_END,
        n_splits=1,
        fold_idx=-1,
        batch_size=2,
    )

    print("Getting first batch from test_loader...")
    batch = next(iter(test_loader))
    print(f"Batch length: {len(batch)}")

    if len(batch) == 3:
        batch_x, batch_y, batch_v = batch
        print(f"✓ Correctly unpacked 3 values")
        print(f"  batch_x shape: {batch_x.shape}")
        print(f"  batch_y shape: {batch_y.shape}")
        print(f"  batch_v shape: {batch_v.shape}")
        print(f"  batch_v dtype: {batch_v.dtype}")
        print(f"  batch_v[0] (first sample): {batch_v[0]}")
    else:
        print(f"✗ Expected 3 values, got {len(batch)}")
        sys.exit(1)

    print("\n✓ Data pipeline test passed!")

except Exception as e:
    print(f"✗ Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
