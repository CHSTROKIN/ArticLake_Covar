"""PyTorch dataset classes for correlation prediction.

This module provides Dataset classes for loading correlation prediction data,
including both in-memory datasets for small data and streaming datasets for
out-of-core processing of large financial time series.
"""

import os
import hashlib
import logging
import warnings
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from typing import Tuple, Optional, Callable, Iterator
from torch.utils.data import Dataset, DataLoader, IterableDataset
from artic_lake.data.arrow_fetcher import ArrowDataFetcher
from artic_lake.data.processor import DataProcessor
from artic_lake.data.cache_manager import CacheManager
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# In-memory dataset (small data path)
# ---------------------------------------------------------------------------


class CorrelationDataset(Dataset):
    """PyTorch Dataset for in-memory correlation matrix prediction.

    Stores input-output pairs for correlation prediction where:
    - X: Past window of log returns (features)
    - Y: Hayashi-Yoshida correlation matrix (target)

    Suitable for datasets that fit entirely in memory.

    Args:
        X (np.ndarray): Input feature array of past returns
            - Shape: (N, window_size, n_assets)
            - Content: Log returns for past window_size periods
            - dtype: np.float32
            - Example: For 1000 samples, window_size=100, 5 assets:
              shape = (1000, 100, 5)
        Y (np.ndarray): Target correlation matrix array
            - Shape: (N, n_assets, n_assets)
            - Content: Hayashi-Yoshida correlation matrices
            - dtype: np.float32
            - Example: For 1000 samples, 5 assets:
              shape = (1000, 5, 5)

    Attributes:
        X (torch.Tensor): Input features as PyTorch tensor
        Y (torch.Tensor): Target correlation matrices as PyTorch tensor
        n_assets (int): Number of assets in the dataset
        window_size (int): Size of the input window

    Example:
        >>> X = np.random.randn(100, 10, 2)  # 100 samples, window_size=10, 2 assets
        >>> Y = np.random.randn(100, 2, 2)   # 100 correlation matrices
        >>> dataset = CorrelationDataset(X, Y)
        >>> len(dataset)
        100
        >>> dataset.n_assets
        2
        >>> dataset.window_size
        10
        >>> x, y = dataset[0]
        >>> x.shape, y.shape
        (torch.Size([10, 2]), torch.Size([2, 2]))
    """

    def __init__(self, X: np.ndarray, Y: np.ndarray):
        """Initialize the in-memory correlation dataset.

        Args:
            X (np.ndarray): Input feature array
                - Shape: (N, window_size, n_assets)
                - Content: Log returns for past window_size periods
                - dtype: np.float32
                - Example: shape = (1000, 100, 5)
            Y (np.ndarray): Target correlation matrix array
                - Shape: (N, n_assets, n_assets)
                - Content: Hayashi-Yoshida correlation matrices
                - dtype: np.float32
                - Example: shape = (1000, 5, 5)

        Raises:
            ValueError: If X and Y have different number of samples (first dimension)
            ValueError: If X or Y have incompatible shapes
            TypeError: If inputs are not numpy arrays

        Example:
            >>> X = np.random.randn(100, 10, 2).astype(np.float32)
            >>> Y = np.random.randn(100, 2, 2).astype(np.float32)
            >>> dataset = CorrelationDataset(X, Y)
            >>> dataset.X.shape
            torch.Size([100, 10, 2])
            >>> dataset.Y.shape
            torch.Size([100, 2, 2])
        """
        self.X = torch.tensor(X, dtype=torch.float32)
        self.Y = torch.tensor(Y, dtype=torch.float32)

        assert len(self.X) == len(
            self.Y
        ), f"X and Y must have same length: {len(self.X)} vs {len(self.Y)}"

    def __len__(self) -> int:
        """Return the number of samples in the dataset.

        Returns:
            int: Number of samples (N)

        Example:
            >>> dataset = CorrelationDataset(
            ...     np.random.randn(100, 10, 2),
            ...     np.random.randn(100, 2, 2)
            ... )
            >>> len(dataset)
            100
        """
        return len(self.X)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get a single sample from the dataset.

        Args:
            idx (int): Index of the sample to retrieve (0-based)

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: (X_sample, Y_sample) where:
                - X_sample: Input features for sample idx
                    - Shape: (window_size, n_assets)
                - Y_sample: Target correlation matrix for sample idx
                    - Shape: (n_assets, n_assets)

        Raises:
            IndexError: If idx is out of bounds

        Example:
            >>> dataset = CorrelationDataset(
            ...     np.random.randn(100, 10, 2),
            ...     np.random.randn(100, 2, 2)
            ... )
            >>> x, y = dataset[0]
            >>> x.shape
            torch.Size([10, 2])
            >>> y.shape
            torch.Size([2, 2])
        """
        return self.X[idx], self.Y[idx]

    @property
    def n_assets(self) -> int:
        """Get the number of assets in the dataset.

        Returns:
            int: Number of assets (n_assets)

        Example:
            >>> dataset = CorrelationDataset(
            ...     np.random.randn(100, 10, 5),
            ...     np.random.randn(100, 5, 5)
            ... )
            >>> dataset.n_assets
            5
        """
        return self.X.shape[2]

    @property
    def window_size(self) -> int:
        """Get the window size (number of time points) in the input features.

        Returns:
            int: Window size

        Example:
            >>> dataset = CorrelationDataset(
            ...     np.random.randn(100, 20, 3),
            ...     np.random.randn(100, 3, 3)
            ... )
            >>> dataset.window_size
            20
        """
        return self.X.shape[1]


# ---------------------------------------------------------------------------
# Streaming dataset
# ---------------------------------------------------------------------------

class StreamingCorrelationDataset(IterableDataset):
    """[SINK] Pure PyTorch adapter for a stream of X, Y, T numpy chunks.
    
    Uses a factory callable to create fresh iterators on each epoch,
    enabling multi-epoch training with cached data.
    """
    
    def __init__(self, data_stream_factory: Callable[[], Iterator[Tuple[np.ndarray, np.ndarray, list]]]):
        super().__init__()
        self.data_stream_factory = data_stream_factory

    def __iter__(self):
        last_yielded_time = None
        skipped_count = 0
        yielded_count = 0
        for X_chunk, Y_chunk, V_chunk, PS_chunk, PE_chunk, T_chunk in self.data_stream_factory():
            for x, y, v, ps, pe, t in zip(X_chunk, Y_chunk, V_chunk, PS_chunk, PE_chunk, T_chunk):
                t_ts = pd.Timestamp(str(t))
                # Strict chronological enforcement
                if last_yielded_time is None or t_ts > last_yielded_time:
                    yield (torch.tensor(x, dtype=torch.float32),
                           torch.tensor(y, dtype=torch.float32),
                           torch.tensor(v, dtype=torch.float32),
                           torch.tensor(ps, dtype=torch.float32),
                           torch.tensor(pe, dtype=torch.float32))
                    last_yielded_time = t_ts
                    yielded_count += 1
                else:
                    skipped_count += 1

        if skipped_count > 0:
            total = skipped_count + yielded_count
            logger.warning(
                "StreamingCorrelationDataset: skipped %d/%d samples "
                "(yielded %d) due to non-monotonic timestamps.",
                skipped_count, total, yielded_count,
            )
                    
# ---------------------------------------------------------------------------
# Dataloader factories
# ---------------------------------------------------------------------------
def create_time_split_dataloaders(
    fetcher: ArrowDataFetcher,
    processor: DataProcessor,
    cache_manager: CacheManager,
    available_assets: list,
    train_start: str, train_end: str,
    test_start: str, test_end: str,
    n_splits: int = 5, fold_idx: int = -1,
    batch_size: int = 32, num_workers: int = 0
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    
    t0, t1 = pd.Timestamp(train_start), pd.Timestamp(train_end)
    total_duration = t1 - t0
    if num_workers > 0:
        logger.warning("Streaming correlation datasets MUST use num_workers=0 to prevent cache corruption and ensure sequential time order. Forcing num_workers=0.")
        num_workers = 0

    if n_splits <= 1:
        # Reserve the last 10% of the train window as validation so that
        # n_splits=1 still produces a non-empty val set for early stopping.
        val_start = t0 + total_duration * 0.9
        actual_train_end = val_start.isoformat()
        actual_val_start = val_start.isoformat()
        actual_val_end = t1.isoformat()
        logger.info("n_splits<=1: using last 10%% of train window as validation.")
    else:
        # Guard before modulo so fold_idx=n_splits doesn't silently wrap to 0.
        if fold_idx % n_splits == 0:
            raise ValueError(
                f"fold_idx={fold_idx} resolves to fold 0 after modulo, which produces "
                "an empty training set in walk-forward validation. "
                "Use fold_idx>=1, or fold_idx=-1 to select the last fold."
            )
        fold_idx = fold_idx % n_splits
        val_start = t0 + (total_duration / n_splits) * fold_idx
        val_end = t0 + (total_duration / n_splits) * (fold_idx + 1)
        actual_train_end = val_start.isoformat()
        actual_val_start = val_start.isoformat()
        actual_val_end = val_end.isoformat()

    # Catch accidental overlap between validation and test windows (data leakage).
    if pd.Timestamp(test_start) < pd.Timestamp(actual_val_end):
        logger.warning(
            "test_start (%s) precedes actual_val_end (%s): possible data leakage.",
            test_start, actual_val_end,
        )

    def build_pipeline(start: str, end: str):
        if start == end:
            return StreamingCorrelationDataset(lambda: iter([]))  # Empty dataset

        def stream_factory():
            raw_stream = fetcher.iter_raw_data(start_date=start, end_date=end)
            processed_stream = processor.iter_process(raw_stream, available_assets)
            stream_key = cache_manager.make_stream_key(
                data=fetcher.data_path, start=start, end=end,
                assets=",".join(sorted(available_assets)), bar=processor.bar_size,
                win=processor.window_size, horiz=processor.target_horizon, stride=processor.stride,
                n_levels=processor.n_levels,
            )
            return cache_manager.iter_cached(processed_stream, stream_key)

        return StreamingCorrelationDataset(stream_factory)

    train_ds = build_pipeline(train_start, actual_train_end)
    val_ds = build_pipeline(actual_val_start, actual_val_end)
    test_ds = build_pipeline(test_start, test_end)

    kw = dict(batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return DataLoader(train_ds, **kw), DataLoader(val_ds, **kw), DataLoader(test_ds, **kw)