"""PyTorch dataset for Neural Covariance Cleaning model.

Provides (R_in, R_out) pairs for portfolio variance loss computation.
- R_in: Lookback return window for predicting covariance
- R_out: Forward return window for computing out-of-sample realized covariance
"""

import os
import hashlib
import logging
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from typing import Tuple, Optional
from torch.utils.data import Dataset, DataLoader, IterableDataset

logger = logging.getLogger(__name__)


def _default_cache_dir() -> str:
    """Return the default cache directory."""
    rds_ephemeral = os.environ.get("RDS_EPHEMERAL", "")
    if rds_ephemeral:
        return os.path.join(rds_ephemeral, "cache")
    return "./cache"


def _make_cache_key_neural_cov(
    data_path: str,
    bar_size: str,
    window_in: int,
    window_out: int,
    stride: int,
    assets: list,
) -> str:
    """Create a deterministic hex digest for neural covariance dataset config."""
    key_str = "|".join(
        [
            str(data_path),
            str(bar_size),
            str(window_in),
            str(window_out),
            str(stride),
            ",".join(sorted(assets)),
        ]
    )
    return hashlib.sha256(key_str.encode()).hexdigest()[:16]


class NeuralCovarianceDataset(IterableDataset):
    """Streaming dataset for Neural Covariance Cleaning training.

    Streams price data and yields (R_in, R_out) pairs:
        - R_in: Returns matrix of shape (window_in, n_assets) for input
        - R_out: Returns matrix of shape (window_out, n_assets) for OOS covariance

    Optionally caches computed samples as compressed .npz files.
    """

    def __init__(
        self,
        fetcher,
        processor,
        available_assets: list,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        window_in: int = 100,
        window_out: int = 5,
        stride: int = 10,
        cache_dir: Optional[str] = None,
        cache_enabled: bool = True,
    ):
        """Initialize the dataset.

        Args:
            fetcher: ArrowDataFetcher instance.
            processor: DataProcessor instance.
            available_assets: Ordered list of asset column names.
            start_date: Inclusive start of the time window.
            end_date: Exclusive end of the time window.
            window_in: Lookback window size for input returns.
            window_out: Forward window size for OOS covariance computation.
            stride: Step size for sliding window.
            cache_dir: Directory for .npz cache files.
            cache_enabled: Set False to always recompute.
        """
        super().__init__()
        self.fetcher = fetcher
        self.processor = processor
        self.available_assets = available_assets
        self.start_date = start_date
        self.end_date = end_date
        self.window_in = window_in
        self.window_out = window_out
        self.stride = stride
        self.cache_enabled = cache_enabled
        self.cache_dir = cache_dir if cache_dir is not None else _default_cache_dir()

        # Build cache path
        cache_key = _make_cache_key_neural_cov(
            data_path=fetcher.data_path,
            bar_size=fetcher.bar_size,
            window_in=window_in,
            window_out=window_out,
            stride=stride,
            assets=available_assets,
        )
        self.cache_dir_path = os.path.join(self.cache_dir, cache_key)

    def _compute_log_returns_from_prices(self, prices: pd.DataFrame) -> pd.DataFrame:
        """Compute log returns from price data.

        Args:
            prices: Price DataFrame

        Returns:
            DataFrame of log returns
        """
        return np.log(prices / prices.shift(1)).fillna(0)

    def _iter_streaming(self):
        """Stream from Arrow, yield (R_in, R_out) pairs."""
        # Accumulate all returns in the time window
        # We need enough data for window_in (input) + window_out (output) + buffer
        
        all_returns = pd.DataFrame()
        chunk_returns_list = []

        for chunk_idx, (price_df, _) in enumerate(
            self.fetcher.iter_merged_prices(
                start_date=self.start_date,
                end_date=self.end_date,
            )
        ):
            # Prepare prices
            filled_prices = self.processor.prepare_data(
                price_df, self.available_assets
            )
            
            # Compute log returns
            chunk_returns = self._compute_log_returns_from_prices(filled_prices)
            chunk_returns_list.append(chunk_returns)

        # Combine all returns
        if chunk_returns_list:
            all_returns = pd.concat(chunk_returns_list)
            all_returns = all_returns[~all_returns.index.duplicated(keep="not first")].sort_index()
        
        # Check cache
        if self.cache_enabled:
            os.makedirs(self.cache_dir_path, exist_ok=True)
        
        total_len = len(all_returns)
        min_needed = self.window_in + self.window_out
        
        if total_len < min_needed:
            logger.warning(
                f"Not enough data: have {total_len}, need at least {min_needed}"
            )
            return

        yields_count = 0
        
        # Generate samples
        for t in range(self.window_in, total_len - self.window_out + 1, self.stride):
            # Input: past window_in returns
            R_in = all_returns.iloc[t - self.window_in : t].values  # (window_in, n)
            
            # Output: next window_out returns
            R_out = all_returns.iloc[t : t + self.window_out].values  # (window_out, n)
            
            if R_in.shape[0] < self.window_in or R_out.shape[0] < self.window_out:
                continue
            
            # Check for NaN or Inf
            if np.any(np.isnan(R_in)) or np.any(np.isinf(R_in)):
                continue
            if np.any(np.isnan(R_out)) or np.any(np.isinf(R_out)):
                continue
            
            R_in_tensor = torch.tensor(R_in, dtype=torch.float32)
            R_out_tensor = torch.tensor(R_out, dtype=torch.float32)
            
            yield R_in_tensor, R_out_tensor
            yields_count += 1

        logger.info(f"Yielded {yields_count} samples from time window")


def create_neural_cov_dataloaders(
    fetcher,
    processor,
    available_assets: list,
    train_start: str,
    train_end: str,
    test_start: str,
    test_end: str,
    n_splits: int = 5,
    fold_idx: int = -1,
    window_in: int = 100,
    window_out: int = 5,
    batch_size: int = 1,
    num_workers: int = 0,
    pin_memory: bool = True,
    cache_dir: Optional[str] = None,
    cache_enabled: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create train/validation/test dataloaders for neural covariance model.

    Args:
        fetcher: ArrowDataFetcher instance.
        processor: DataProcessor instance.
        available_assets: Ordered list of asset column names.
        train_start: Inclusive start of training window.
        train_end: Exclusive end of training window.
        test_start: Inclusive start of test window.
        test_end: Exclusive end of test window.
        n_splits: Number of K-fold splits within training window.
        fold_idx: Which fold to use as validation (-1 = last/most recent).
        window_in: Lookback window size.
        window_out: Forward window size for OOS covariance.
        batch_size: Batch size.
        num_workers: Number of data loading workers.
        pin_memory: Pin memory for faster GPU transfer.
        cache_dir: Cache directory override.
        cache_enabled: Whether to use caching.

    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    # Compute validation fold boundaries
    t0 = pd.Timestamp(train_start)
    t1 = pd.Timestamp(train_end)
    total_duration = t1 - t0
    fold_duration = total_duration / n_splits

    fold_idx = fold_idx % n_splits

    val_start = t0 + fold_duration * fold_idx
    val_end = t0 + fold_duration * (fold_idx + 1)

    actual_train_end = val_start.isoformat()
    actual_val_start = val_start.isoformat()
    actual_val_end = val_end.isoformat()

    logger.info(
        f"Neural Cov time splits: "
        f"train=[{train_start}, {actual_train_end})  "
        f"val=[{actual_val_start}, {actual_val_end})  "
        f"test=[{test_start}, {test_end})"
    )

    # Create datasets
    train_dataset = NeuralCovarianceDataset(
        fetcher=fetcher,
        processor=processor,
        available_assets=available_assets,
        start_date=train_start,
        end_date=actual_train_end,
        window_in=window_in,
        window_out=window_out,
        stride=processor.stride,
        cache_dir=cache_dir,
        cache_enabled=cache_enabled,
    )

    val_dataset = NeuralCovarianceDataset(
        fetcher=fetcher,
        processor=processor,
        available_assets=available_assets,
        start_date=actual_val_start,
        end_date=actual_val_end,
        window_in=window_in,
        window_out=window_out,
        stride=processor.stride,
        cache_dir=cache_dir,
        cache_enabled=cache_enabled,
    )

    test_dataset = NeuralCovarianceDataset(
        fetcher=fetcher,
        processor=processor,
        available_assets=available_assets,
        start_date=test_start,
        end_date=test_end,
        window_in=window_in,
        window_out=window_out,
        stride=processor.stride,
        cache_dir=cache_dir,
        cache_enabled=cache_enabled,
    )

    # Create DataLoaders (no shuffle for IterableDataset)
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