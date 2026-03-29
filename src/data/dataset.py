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
        
        assert len(self.X) == len(self.Y), \
            f"X and Y must have same length: {len(self.X)} vs {len(self.Y)}"
    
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
    pin_memory: bool = True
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
        pin_memory=pin_memory
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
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
    start_date: Optional[str],
    end_date: Optional[str],
    assets: list,
) -> str:
    """Create a deterministic hex digest that uniquely identifies a dataset slice."""
    key_str = "|".join([
        str(data_path),
        str(bar_size),
        str(window_size),
        str(stride),
        str(start_date),
        str(end_date),
        ",".join(sorted(assets)),
    ])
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

        # Build cache path once so it can be inspected without iterating
        cache_key = _make_cache_key(
            data_path=fetcher.data_path,
            bar_size=fetcher.bar_size,
            window_size=processor.window_size,
            stride=processor.stride,
            start_date=start_date,
            end_date=end_date,
            assets=available_assets,
        )
        self.cache_file = os.path.join(self.cache_dir, f"{cache_key}.npz")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _iter_from_cache(self):
        """Yield all (x, y) pairs stored in the .npz cache."""
        logger.info(f"Loading dataset from cache: {self.cache_file}")
        data = np.load(self.cache_file)
        X, Y = data["X"], data["Y"]
        logger.info(f"  → {len(X)} cached samples")
        for x, y in zip(X, Y):
            yield torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

    def _iter_streaming(self):
        """Stream from Arrow, yield (x, y) pairs, and cache when done."""
        remainder = pd.DataFrame()
        X_buf: list = []
        Y_buf: list = []

        for price_df in self.fetcher.iter_merged_prices(
            start_date=self.start_date,
            end_date=self.end_date,
        ):
            # Stitch boundary buffer from the previous chunk
            if not remainder.empty:
                combined_df = pd.concat([remainder, price_df])
                combined_df = (
                    combined_df[~combined_df.index.duplicated(keep="last")]
                    .sort_index()
                )
            else:
                combined_df = price_df.copy()

            # Not enough rows for even one rolling window pair
            if len(combined_df) < 2 * self.processor.window_size:
                remainder = combined_df
                continue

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

            for x, y in zip(X_chunk, Y_chunk):
                assert x.shape == (self.processor.window_size, len(self.available_assets))
                if self.cache_enabled:
                    X_buf.append(x)
                    Y_buf.append(y)
                yield torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

            # Keep the tail of the window to bridge the next chunk
            keep_len = 2 * self.processor.window_size
            remainder = (
                combined_df.iloc[-keep_len:].copy()
                if len(combined_df) > keep_len
                else combined_df.copy()
            )

        # Persist cache after the full stream completes
        if self.cache_enabled and len(X_buf) > 0:
            os.makedirs(self.cache_dir, exist_ok=True)
            np.savez_compressed(
                self.cache_file,
                X=np.array(X_buf, dtype=np.float32),
                Y=np.array(Y_buf, dtype=np.float32),
            )
            logger.info(f"Cached {len(X_buf)} samples → {self.cache_file}")

    # ------------------------------------------------------------------
    # IterableDataset interface
    # ------------------------------------------------------------------

    def __iter__(self):
        if self.cache_enabled and os.path.exists(self.cache_file):
            yield from self._iter_from_cache()
        else:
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
    val_end   = t0 + fold_duration * (fold_idx + 1)

    # Actual training period: everything in [train_start, val_start)
    # If fold_idx is not 0 there might be a gap (folds before val_start that
    # are still in train); for simplicity we use a contiguous block up to
    # val_start, which is the correct walk-forward setup.
    actual_train_end = val_start.isoformat()
    actual_val_start = val_start.isoformat()
    actual_val_end   = val_end.isoformat()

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
    val_loader   = DataLoader(val_dataset,   **loader_kwargs)
    test_loader  = DataLoader(test_dataset,  **loader_kwargs)

    return train_loader, val_loader, test_loader


def create_streaming_dataloaders(
    fetcher,
    processor,
    available_assets: list,
    batch_size: int = 32,
    num_workers: int = 0,
    pin_memory: bool = True,
    cache_dir: Optional[str] = None,
    cache_enabled: bool = True,
) -> Tuple[DataLoader, DataLoader]:
    """Create streaming train and test dataloaders (legacy interface).

    .. deprecated::
        Use :func:`create_time_split_dataloaders` which accepts explicit
        ``train_start``, ``train_end``, ``test_start``, ``test_end`` arguments
        for precise, reproducible time-based splits.

    This function retains the old chunk-modulo split heuristic
    (8/10 train, 2/10 test) via ``start_fraction`` / ``end_fraction``.
    It now also supports caching.
    """
    warnings.warn(
        "create_streaming_dataloaders() is deprecated. "
        "Use create_time_split_dataloaders() with explicit date ranges instead.",
        DeprecationWarning,
        stacklevel=2,
    )

    # Legacy behaviour: no date filtering — stream the full dataset and let
    # StreamingCorrelationDataset handle the chunk-modulo split internally.
    # We keep start_date/end_date as None so Arrow reads everything.
    train_dataset = _LegacyStreamingDataset(
        fetcher, processor, available_assets, is_train=True,
        cache_dir=cache_dir, cache_enabled=cache_enabled,
    )
    test_dataset = _LegacyStreamingDataset(
        fetcher, processor, available_assets, is_train=False,
        cache_dir=cache_dir, cache_enabled=cache_enabled,
    )

    loader_kwargs = dict(
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return DataLoader(train_dataset, **loader_kwargs), DataLoader(test_dataset, **loader_kwargs)


class _LegacyStreamingDataset(IterableDataset):
    """Backwards-compatible streaming dataset using chunk-modulo train/test split.

    Preserved so that existing callers of ``create_streaming_dataloaders`` keep
    working while migration to ``create_time_split_dataloaders`` proceeds.
    """

    def __init__(self, fetcher, processor, available_assets, is_train,
                 cache_dir=None, cache_enabled=True):
        super().__init__()
        self.fetcher = fetcher
        self.processor = processor
        self.available_assets = available_assets
        self.is_train = is_train
        self.cache_enabled = cache_enabled
        self.cache_dir = cache_dir if cache_dir is not None else _default_cache_dir()

        split_tag = "train" if is_train else "test"
        cache_key = _make_cache_key(
            data_path=fetcher.data_path,
            bar_size=fetcher.bar_size,
            window_size=processor.window_size,
            stride=processor.stride,
            start_date=f"legacy_{split_tag}",
            end_date=None,
            assets=available_assets,
        )
        self.cache_file = os.path.join(self.cache_dir, f"{cache_key}.npz")

    def __iter__(self):
        if self.cache_enabled and os.path.exists(self.cache_file):
            logger.info(f"Loading legacy dataset from cache: {self.cache_file}")
            data = np.load(self.cache_file)
            for x, y in zip(data["X"], data["Y"]):
                yield torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
            return

        remainder = pd.DataFrame()
        X_buf, Y_buf = [], []

        for chunk_idx, price_df in enumerate(self.fetcher.iter_merged_prices()):
            is_train_block = (chunk_idx % 10) < 8
            if self.is_train and not is_train_block:
                remainder = pd.DataFrame()
                continue
            elif not self.is_train and is_train_block:
                remainder = pd.DataFrame()
                continue

            if not remainder.empty:
                combined_df = pd.concat([remainder, price_df])
                combined_df = (
                    combined_df[~combined_df.index.duplicated(keep="last")]
                    .sort_index()
                )
            else:
                combined_df = price_df.copy()

            if len(combined_df) < 2 * self.processor.window_size:
                remainder = combined_df
                continue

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

            for x, y in zip(X_chunk, Y_chunk):
                assert x.shape == (self.processor.window_size, len(self.available_assets))
                if self.cache_enabled:
                    X_buf.append(x)
                    Y_buf.append(y)
                yield torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

            keep_len = 2 * self.processor.window_size
            remainder = (
                combined_df.iloc[-keep_len:].copy()
                if len(combined_df) > keep_len
                else combined_df.copy()
            )

        if self.cache_enabled and len(X_buf) > 0:
            os.makedirs(self.cache_dir, exist_ok=True)
            np.savez_compressed(
                self.cache_file,
                X=np.array(X_buf, dtype=np.float32),
                Y=np.array(Y_buf, dtype=np.float32),
            )
            logger.info(f"Cached {len(X_buf)} legacy samples → {self.cache_file}")
