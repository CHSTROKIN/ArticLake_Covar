"""PyTorch dataset classes for correlation prediction."""

import os
import hashlib
import logging
import warnings
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from typing import Tuple, Optional
from torch.utils.data import Dataset, DataLoader, IterableDataset

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# In-memory dataset (small data path)
# ---------------------------------------------------------------------------


class CorrelationDataset(Dataset):
    """PyTorch dataset for correlation matrix prediction.

    Args:
        X: Input tensor of shape (N, window_size, n_assets)
        Y: Target tensor of shape (N, n_assets, n_assets)
    """

    def __init__(self, X: np.ndarray, Y: np.ndarray):
        """Initialize dataset.

        Args:
            X: Input data (N, window_size, n_assets)
            Y: Target correlation matrices (N, n_assets, n_assets)
        """
        self.X = torch.tensor(X, dtype=torch.float32)
        self.Y = torch.tensor(Y, dtype=torch.float32)

        assert len(self.X) == len(
            self.Y
        ), f"X and Y must have same length: {len(self.X)} vs {len(self.Y)}"

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.Y[idx]

    @property
    def n_assets(self) -> int:
        return self.X.shape[2]

    @property
    def window_size(self) -> int:
        return self.X.shape[1]


def create_dataloaders(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_test: np.ndarray,
    Y_test: np.ndarray,
    batch_size: int = 32,
    num_workers: int = 0,
    pin_memory: bool = True,
) -> Tuple[DataLoader, DataLoader]:
    """Create train and test dataloaders.

    Args:
        X_train, Y_train: Training data
        X_test, Y_test: Test data
        batch_size: Batch size
        num_workers: Number of data loading workers
        pin_memory: Pin memory for faster GPU transfer

    Returns:
        Tuple of (train_loader, test_loader)
    """
    train_dataset = CorrelationDataset(X_train, Y_train)
    test_dataset = CorrelationDataset(X_test, Y_test)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return train_loader, test_loader


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _default_cache_dir() -> str:
    """Return the default cache directory.

    Prefers $RDS_EPHEMERAL (present on Imperial HPC nodes) so caches land on
    the fast ephemeral scratch filesystem rather than the slow home quota.
    Falls back to ./cache when the environment variable is not set.
    """
    rds_ephemeral = os.environ.get("RDS_EPHEMERAL", "")
    if rds_ephemeral:
        return os.path.join(rds_ephemeral, "cache")
    return "./cache"


def _make_cache_key(
    data_path: str,
    bar_size: str,
    window_size: int,
    stride: int,
    assets: list,
) -> str:
    """Create a deterministic hex digest that uniquely identifies a dataset configuration."""
    key_str = "|".join(
        [
            str(data_path),
            str(bar_size),
            str(window_size),
            str(stride),
            ",".join(sorted(assets)),
        ]
    )
    return hashlib.sha256(key_str.encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Streaming dataset
# ---------------------------------------------------------------------------


class StreamingCorrelationDataset(IterableDataset):
    """PyTorch IterableDataset for out-of-core correlation matrix streaming.

    Streams a specific time window from the Arrow dataset, computes HY
    correlation samples on the fly, and optionally caches the result as a
    compressed .npz file so subsequent runs skip all Arrow I/O and
    correlation computation.

    Args:
        fetcher:         ArrowDataFetcher instance.
        processor:       DataProcessor instance.
        available_assets: Ordered list of asset column names.
        start_date:      Inclusive start of the time window (ISO string, e.g.
                         "2020-01-01") or None for no lower bound.
        end_date:        Exclusive end of the time window (ISO string, e.g.
                         "2024-01-01") or None for no upper bound.
        cache_dir:       Directory for .npz cache files.  None → auto-detect
                         from $RDS_EPHEMERAL or ./cache.
        cache_enabled:   Set False to always recompute (useful for debugging).
    """

    def __init__(
        self,
        fetcher,
        processor,
        available_assets: list,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        cache_dir: Optional[str] = None,
        cache_enabled: bool = True,
    ):
        super().__init__()
        self.fetcher = fetcher
        self.processor = processor
        self.available_assets = available_assets
        self.start_date = start_date
        self.end_date = end_date
        self.cache_enabled = cache_enabled
        self.cache_dir = cache_dir if cache_dir is not None else _default_cache_dir()

        # Build cache path directory once so it can be inspected without iterating
        cache_key = _make_cache_key(
            data_path=fetcher.data_path,
            bar_size=fetcher.bar_size,
            window_size=processor.window_size,
            stride=processor.stride,
            assets=available_assets,
        )
        self.cache_dir_path = os.path.join(self.cache_dir, cache_key)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _iter_streaming(self):
        """Stream from Arrow, yield (x, y) pairs, and handle chunk caching."""
        remainder = pd.DataFrame()

        if self.cache_enabled:
            os.makedirs(self.cache_dir_path, exist_ok=True)

        for chunk_idx, price_df in enumerate(
            self.fetcher.iter_merged_prices(
                start_date=self.start_date,
                end_date=self.end_date,
            )
        ):
            # Stitch boundary buffer from the previous chunk
            if not remainder.empty:
                combined_df = pd.concat([remainder, price_df])
                combined_df = combined_df[~combined_df.index.duplicated(keep="last")].sort_index()
            else:
                combined_df = price_df.copy()

            # Not enough rows for even one rolling window pair
            if len(combined_df) < 2 * self.processor.window_size:
                remainder = combined_df
                continue

            # Identify chunk based on its exact data slice to support cross-run reuse
            chunk_start = combined_df.index.min().isoformat()
            chunk_end = combined_df.index.max().isoformat()
            chunk_len = len(combined_df)
            chunk_sig = f"{chunk_start}_{chunk_end}_{chunk_len}"
            chunk_hash = hashlib.sha256(chunk_sig.encode()).hexdigest()[:12]

            chunk_file = os.path.join(
                self.cache_dir_path, f"chunk_{chunk_idx:05d}_{chunk_hash}.npz"
            )

            if self.cache_enabled and os.path.exists(chunk_file):
                # logger.info(f"Loaded chunk {chunk_idx} from cache: {chunk_file}")
                data = np.load(chunk_file)
                for x, y in zip(data["X"], data["Y"]):
                    yield torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
            else:
                filled_prices, raw_prices = self.processor.prepare_data(
                    combined_df, self.available_assets
                )

                try:
                    X_chunk, Y_chunk = self.processor.create_samples(
                        filled_prices, raw_prices, self.available_assets
                    )
                except ValueError:
                    remainder = combined_df
                    continue

                if self.cache_enabled:
                    np.savez_compressed(
                        chunk_file,
                        X=np.array(X_chunk, dtype=np.float32),
                        Y=np.array(Y_chunk, dtype=np.float32),
                    )
                    logger.info(
                        f"Cached chunk {chunk_idx} ({len(X_chunk)} samples) -> {chunk_file}"
                    )

                for x, y in zip(X_chunk, Y_chunk):
                    assert x.shape == (self.processor.window_size, len(self.available_assets))
                    yield torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

            # Keep the tail of the window to bridge the next chunk
            keep_len = 2 * self.processor.window_size
            remainder = (
                combined_df.iloc[-keep_len:].copy()
                if len(combined_df) > keep_len
                else combined_df.copy()
            )

    # ------------------------------------------------------------------
    # IterableDataset interface
    # ------------------------------------------------------------------

    def __iter__(self):
        yield from self._iter_streaming()


# ---------------------------------------------------------------------------
# Dataloader factories
# ---------------------------------------------------------------------------


def create_time_split_dataloaders(
    fetcher,
    processor,
    available_assets: list,
    train_start: str,
    train_end: str,
    test_start: str,
    test_end: str,
    n_splits: int = 5,
    fold_idx: int = -1,
    batch_size: int = 32,
    num_workers: int = 0,
    pin_memory: bool = True,
    cache_dir: Optional[str] = None,
    cache_enabled: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create streaming train / validation / test dataloaders with time-based splits.

    K-fold validation is done **purely on the time axis** — no data is loaded
    into memory to determine fold boundaries.  The train window is divided into
    ``n_splits`` equal-duration sub-windows; the sub-window at position
    ``fold_idx`` (Python-style, so -1 = last / most-recent) becomes the
    validation set and the remainder becomes the actual training set.

    All three loaders stream independently from Arrow via predicate pushdown,
    so memory usage remains O(chunk_size), not O(dataset_size).

    Args:
        fetcher:          ArrowDataFetcher instance.
        processor:        DataProcessor instance.
        available_assets: Ordered list of asset column names.
        train_start:      Inclusive start of the overall training window.
        train_end:        Exclusive end of the overall training window
                          (== start of test window or later).
        test_start:       Inclusive start of the test window.
        test_end:         Exclusive end of the test window.
        n_splits:         Number of K-fold folds to cut the train window into.
        fold_idx:         Which fold to use as validation (default -1 = last,
                          i.e. the most recent sub-period).
        batch_size:       DataLoader batch size.
        num_workers:      DataLoader worker count.
        pin_memory:       DataLoader pin_memory flag.
        cache_dir:        Cache directory override.  None → auto-detect.
        cache_enabled:    Whether to read/write .npz caches.

    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    # ------------------------------------------------------------------
    # Compute fold boundaries on the time axis only
    # ------------------------------------------------------------------
    t0 = pd.Timestamp(train_start)
    t1 = pd.Timestamp(train_end)
    total_duration = t1 - t0
    fold_duration = total_duration / n_splits

    # Normalise fold_idx (support negative indexing like Python lists)
    fold_idx = fold_idx % n_splits

    # The chosen fold's time boundaries
    val_start = t0 + fold_duration * fold_idx
    val_end = t0 + fold_duration * (fold_idx + 1)

    # Actual training period: everything in [train_start, val_start)
    # If fold_idx is not 0 there might be a gap (folds before val_start that
    # are still in train); for simplicity we use a contiguous block up to
    # val_start, which is the correct walk-forward setup.
    actual_train_end = val_start.isoformat()
    actual_val_start = val_start.isoformat()
    actual_val_end = val_end.isoformat()

    logger.info(
        f"Time splits  train=[{train_start}, {actual_train_end})  "
        f"val=[{actual_val_start}, {actual_val_end})  "
        f"test=[{test_start}, {test_end})"
    )

    train_dataset = StreamingCorrelationDataset(
        fetcher=fetcher,
        processor=processor,
        available_assets=available_assets,
        start_date=train_start,
        end_date=actual_train_end,
        cache_dir=cache_dir,
        cache_enabled=cache_enabled,
    )

    val_dataset = StreamingCorrelationDataset(
        fetcher=fetcher,
        processor=processor,
        available_assets=available_assets,
        start_date=actual_val_start,
        end_date=actual_val_end,
        cache_dir=cache_dir,
        cache_enabled=cache_enabled,
    )

    test_dataset = StreamingCorrelationDataset(
        fetcher=fetcher,
        processor=processor,
        available_assets=available_assets,
        start_date=test_start,
        end_date=test_end,
        cache_dir=cache_dir,
        cache_enabled=cache_enabled,
    )

    # IterableDatasets must not be shuffled (ordering is enforced by the stream)
    loader_kwargs = dict(
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    train_loader = DataLoader(train_dataset, **loader_kwargs)
    val_loader = DataLoader(val_dataset, **loader_kwargs)
    test_loader = DataLoader(test_dataset, **loader_kwargs)

    return train_loader, val_loader, test_loader
