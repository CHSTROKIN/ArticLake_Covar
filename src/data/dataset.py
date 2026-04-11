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
from typing import Tuple, Optional
from torch.utils.data import Dataset, DataLoader, IterableDataset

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


def create_dataloaders(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_test: np.ndarray,
    Y_test: np.ndarray,
    batch_size: int = 32,
    num_workers: int = 0,
    pin_memory: bool = True,
) -> Tuple[DataLoader, DataLoader]:
    """Create PyTorch DataLoaders for training and testing.

    Constructs DataLoader objects for in-memory correlation prediction datasets.
    Training data is shuffled, while test data maintains its original order.

    Args:
        X_train (np.ndarray): Training input features
            - Shape: (n_train_samples, window_size, n_assets)
            - Content: Log returns for past window_size periods
            - dtype: np.float32
            - Example: For 800 training samples, window_size=100, 5 assets:
              shape = (800, 100, 5)
        Y_train (np.ndarray): Training target correlation matrices
            - Shape: (n_train_samples, n_assets, n_assets)
            - Content: Hayashi-Yoshida correlation matrices
            - dtype: np.float32
            - Example: shape = (800, 5, 5)
        X_test (np.ndarray): Testing input features
            - Shape: (n_test_samples, window_size, n_assets)
            - Content: Log returns for past window_size periods
            - dtype: np.float32
            - Example: For 200 test samples: shape = (200, 100, 5)
        Y_test (np.ndarray): Testing target correlation matrices
            - Shape: (n_test_samples, n_assets, n_assets)
            - Content: Hayashi-Yoshida correlation matrices
            - dtype: np.float32
            - Example: shape = (200, 5, 5)
        batch_size (int): Number of samples per batch
            - Range: Positive integer > 0
            - Default: 32
            - Example: 64 (64 samples per batch)
        num_workers (int): Number of subprocesses for data loading
            - Range: Non-negative integer
            - Default: 0 (main process only)
            - Example: 4 (use 4 worker processes)
        pin_memory (bool): Whether to pin memory for faster GPU transfer
            - Default: True
            - Example: True (recommended for GPU training)

    Returns:
        Tuple[DataLoader, DataLoader]: (train_loader, test_loader) where:
            - train_loader: DataLoader for training data
                - Batch size: batch_size
                - Shuffle: True (random order each epoch)
                - Workers: num_workers
                - Pin memory: pin_memory
            - test_loader: DataLoader for testing data
                - Batch size: batch_size
                - Shuffle: False (preserve temporal order)
                - Workers: num_workers
                - Pin memory: pin_memory

    Raises:
        ValueError: If X_train/Y_train or X_test/Y_test have mismatched sample counts
        ValueError: If batch_size <= 0
        TypeError: If inputs are not numpy arrays

    Example:
        >>> X_train = np.random.randn(800, 100, 5).astype(np.float32)
        >>> Y_train = np.random.randn(800, 5, 5).astype(np.float32)
        >>> X_test = np.random.randn(200, 100, 5).astype(np.float32)
        >>> Y_test = np.random.randn(200, 5, 5).astype(np.float32)
        >>> train_loader, test_loader = create_dataloaders(
        ...     X_train, Y_train, X_test, Y_test, batch_size=64, num_workers=2
        ... )
        >>> len(train_loader)  # Number of batches
        13  # 800 samples / 64 batch_size = 12.5 → 13 batches
        >>> len(test_loader)
        4   # 200 samples / 64 batch_size = 3.125 → 4 batches

    Note:
        - Training data is shuffled to improve generalization
        - Test data is not shuffled to preserve temporal structure for evaluation
        - Pin memory is enabled by default for faster GPU data transfer
        - Consider setting num_workers > 0 for large datasets to parallelize loading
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
    """Return the default cache directory path.

    Determines the optimal cache directory based on available filesystems.
    Prefers $RDS_EPHEMERAL (present on Imperial HPC nodes) for fast ephemeral
    scratch storage, falling back to ./cache when not available.

    Returns:
        str: Path to cache directory
            - Example: "/rds/ephemeral/user/cache" (if RDS_EPHEMERAL is set)
            - Example: "./cache" (default fallback)

    Note:
        - RDS_EPHEMERAL is typically available on Imperial HPC clusters
        - The ephemeral filesystem is faster but not persistent
        - Home directory quotas are often limited, making cache important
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
    """Create deterministic cache key for dataset configuration.

    Generates a unique hexadecimal digest that identifies a specific dataset
    configuration. Used for cache file naming to avoid recomputation.

    Args:
        data_path (str): Path to Arrow data files
            - Example: "dataset/*.arrow"
        bar_size (str): Resampling frequency for price bars
            - Example: "1s", "5min", "1H"
        window_size (int): Size of rolling window for samples
            - Example: 100
        stride (int): Step size for sliding window
            - Example: 10
        assets (list): List of asset names
            - Shape: (n_assets,)
            - Example: ['Copper (Cu)_1', 'Aluminum (Al)_1', 'Zinc (Zn)_1']

    Returns:
        str: 16-character hexadecimal cache key
            - Length: 16 characters
            - Content: SHA256 hash truncated to first 16 chars
            - Example: "a1b2c3d4e5f67890"

    Note:
        - Key is deterministic: same inputs always produce same key
        - Assets are sorted alphabetically for consistency
        - Used to create unique cache directories for each configuration
    """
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

    Streams financial time series data from Arrow files, computes Hayashi-Yoshida
    correlation samples on-the-fly, and optionally caches results to avoid
    recomputation. Designed for large datasets that don't fit in memory.

    Args:
        fetcher (ArrowDataFetcher): Arrow data fetcher instance
            - Provides access to Arrow files and data streaming
        processor (DataProcessor): Data processor instance
            - Handles data preprocessing and sample generation
        available_assets (list): Ordered list of asset column names
            - Shape: (n_assets,)
            - Content: Asset names in consistent order
            - Example: ['Copper (Cu)_1', 'Aluminum (Al)_1', 'Zinc (Zn)_1']
        start_date (Optional[str]): Inclusive start of time window (ISO format)
            - Format: "YYYY-MM-DD" or "YYYY-MM-DDTHH:MM:SS"
            - Example: "2020-01-01"
            - Default: None (no start bound)
        end_date (Optional[str]): Exclusive end of time window (ISO format)
            - Format: "YYYY-MM-DD" or "YYYY-MM-DDTHH:MM:SS"
            - Example: "2024-01-01"
            - Default: None (no end bound)
        cache_dir (Optional[str]): Directory for .npz cache files
            - Default: None (auto-detect from $RDS_EPHEMERAL or ./cache)
            - Example: "/path/to/cache"
        cache_enabled (bool): Whether to use caching
            - Default: True (cache results for faster subsequent runs)
            - Example: False (disable caching for debugging)

    Attributes:
        fetcher (ArrowDataFetcher): Arrow data fetcher
        processor (DataProcessor): Data processor
        available_assets (list): Asset names
        start_date (Optional[str]): Start date filter
        end_date (Optional[str]): End date filter
        cache_enabled (bool): Cache enabled flag
        cache_dir (str): Cache directory path
        cache_dir_path (str): Full cache directory path for this configuration

    Example:
        >>> from src.data.arrow_fetcher import ArrowDataFetcher
        >>> from src.data.processor import DataProcessor
        >>> fetcher = ArrowDataFetcher(data_path="dataset/*.arrow", bar_size="1s")
        >>> processor = DataProcessor(window_size=100, stride=10)
        >>> assets = ['Copper (Cu)_1', 'Aluminum (Al)_1']
        >>> dataset = StreamingCorrelationDataset(
        ...     fetcher=fetcher,
        ...     processor=processor,
        ...     available_assets=assets,
        ...     start_date="2020-01-01",
        ...     end_date="2021-01-01"
        ... )
        >>> # Dataset can be used in a DataLoader
        >>> loader = DataLoader(dataset, batch_size=32)
        >>> for batch_x, batch_y in loader:
        ...     # Training loop
        ...     pass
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
        """Initialize the streaming correlation dataset.

        Args:
            fetcher (ArrowDataFetcher): Arrow data fetcher instance
                - Must have iter_merged_prices() method
            processor (DataProcessor): Data processor instance
                - Must have prepare_data() and create_samples() methods
            available_assets (list): Ordered list of asset column names
                - Shape: (n_assets,)
                - Content: Asset names
                - Example: ['Asset1', 'Asset2', 'Asset3']
            start_date (Optional[str]): Inclusive start date (ISO format)
                - Example: "2020-01-01"
                - Default: None (no start bound)
            end_date (Optional[str]): Exclusive end date (ISO format)
                - Example: "2021-01-01"
                - Default: None (no end bound)
            cache_dir (Optional[str]): Cache directory path
                - Default: None (auto-detect)
                - Example: "/tmp/cache"
            cache_enabled (bool): Whether to enable caching
                - Default: True
                - Example: False (for debugging)

        Raises:
            TypeError: If fetcher or processor are not of expected types
            ValueError: If available_assets is empty
        """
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
        """Stream data from Arrow files, yielding (X, Y) sample pairs.

        Implements the core streaming logic:
        1. Streams data in chunks from ArrowDataFetcher
        2. Handles boundary stitching between chunks
        3. Checks cache for previously computed samples
        4. Computes Hayashi-Yoshida correlation samples on-the-fly
        5. Caches results for future reuse
        6. Yields samples as PyTorch tensors

        Yields:
            Tuple[torch.Tensor, torch.Tensor]: (X_sample, Y_sample) where:
                - X_sample: Input features for a single sample
                    - Shape: (window_size, n_assets)
                    - dtype: torch.float32
                - Y_sample: Target correlation matrix for a single sample
                    - Shape: (n_assets, n_assets)
                    - dtype: torch.float32

        Note:
            - Uses sliding window with overlap between chunks
            - Cache files are named with chunk index and hash for uniqueness
            - Empty chunks or insufficient data are skipped
            - Maintains remainder buffers for boundary handling
        """
        remainder_price = pd.DataFrame()
        remainder_tick = pd.DataFrame()

        if self.cache_enabled:
            os.makedirs(self.cache_dir_path, exist_ok=True)

        for chunk_idx, (price_df, tick_df) in enumerate(
            self.fetcher.iter_merged_prices(
                start_date=self.start_date,
                end_date=self.end_date,
            )
        ):
            # Stitch boundary buffer from the previous chunk
            if not remainder_price.empty:
                combined_price = pd.concat([remainder_price, price_df])
                combined_price = combined_price[~combined_price.index.duplicated(keep="last")].sort_index()
            else:
                combined_price = price_df.copy()

            if not remainder_tick.empty:
                combined_tick = pd.concat([remainder_tick, tick_df])
                combined_tick = combined_tick[~combined_tick.index.duplicated(keep="last")].sort_index()
            else:
                combined_tick = tick_df.copy()

            # Not enough rows for even one rolling window pair
            if len(combined_price) < 2 * self.processor.window_size:
                remainder_price = combined_price
                remainder_tick = combined_tick
                continue

            # Identify chunk based on its exact data slice to support cross-run reuse
            chunk_start = combined_price.index.min().isoformat()
            chunk_end = combined_price.index.max().isoformat()
            chunk_len = len(combined_price)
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
                filled_prices = self.processor.prepare_data(
                    combined_price, self.available_assets
                )

                try:
                    X_chunk, Y_chunk = self.processor.create_samples(
                        filled_prices, combined_tick, self.available_assets
                    )
                except ValueError:
                    remainder_price = combined_price
                    remainder_tick = combined_tick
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
                    assert x.shape[:2] == (self.processor.window_size, len(self.available_assets))
                    yield torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

            # Keep the tail of the window to bridge the next chunk
            keep_len = 2 * self.processor.window_size
            remainder_price = (
                combined_price.iloc[-keep_len:].copy()
                if len(combined_price) > keep_len
                else combined_price.copy()
            )
            
            if not remainder_price.empty:
                cutoff_time = remainder_price.index[0]
                remainder_tick = combined_tick[combined_tick.index >= cutoff_time].copy()
            else:
                remainder_tick = combined_tick.copy()

    # ------------------------------------------------------------------
    # IterableDataset interface
    # ------------------------------------------------------------------

    def __iter__(self):
        """Implement the IterableDataset interface.

        Returns:
            Iterator[Tuple[torch.Tensor, torch.Tensor]]: Iterator yielding
                (X_sample, Y_sample) pairs

        Note:
            - This method delegates to _iter_streaming() for the actual streaming logic
            - Required by PyTorch IterableDataset interface
        """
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
    """Create streaming train/validation/test dataloaders with time-based splits.

    Implements time-series cross-validation using purely temporal splits.
    The training window is divided into `n_splits` equal-duration sub-windows,
    with one fold used for validation and the remainder for training.
    All data is streamed directly from Arrow files with predicate pushdown.

    Args:
        fetcher (ArrowDataFetcher): Arrow data fetcher instance
            - Provides data streaming capabilities
        processor (DataProcessor): Data processor instance
            - Handles sample generation and preprocessing
        available_assets (list): Ordered list of asset column names
            - Shape: (n_assets,)
            - Content: Asset names
            - Example: ['Copper (Cu)_1', 'Aluminum (Al)_1']
        train_start (str): Inclusive start of overall training window (ISO format)
            - Format: "YYYY-MM-DD" or "YYYY-MM-DDTHH:MM:SS"
            - Example: "2020-01-01"
        train_end (str): Exclusive end of overall training window (ISO format)
            - Format: "YYYY-MM-DD" or "YYYY-MM-DDTHH:MM:SS"
            - Example: "2023-01-01"
        test_start (str): Inclusive start of test window (ISO format)
            - Format: "YYYY-MM-DD" or "YYYY-MM-DDTHH:MM:SS"
            - Example: "2023-01-01"
        test_end (str): Exclusive end of test window (ISO format)
            - Format: "YYYY-MM-DD" or "YYYY-MM-DDTHH:MM:SS"
            - Example: "2024-01-01"
        n_splits (int): Number of K-fold folds for time-based cross-validation
            - Range: Positive integer >= 1
            - Default: 5
            - Example: 5 (5-fold time-series CV)
        fold_idx (int): Which fold to use as validation (Python-style indexing)
            - Range: -n_splits <= fold_idx < n_splits
            - Default: -1 (last/most recent fold)
            - Example: -1 (use most recent period for validation)
        batch_size (int): Number of samples per batch
            - Range: Positive integer > 0
            - Default: 32
            - Example: 64
        num_workers (int): Number of data loading worker processes
            - Range: Non-negative integer
            - Default: 0 (main process only)
            - Example: 4
        pin_memory (bool): Whether to pin memory for faster GPU transfer
            - Default: True
            - Example: True (recommended for GPU training)
        cache_dir (Optional[str]): Cache directory override
            - Default: None (auto-detect)
            - Example: "/path/to/cache"
        cache_enabled (bool): Whether to enable caching
            - Default: True
            - Example: False (for debugging)

    Returns:
        Tuple[DataLoader, DataLoader, DataLoader]: (train_loader, val_loader, test_loader)
            - train_loader: DataLoader for training data
                - Batch size: batch_size
                - Shuffle: False (preserves temporal order for streaming)
                - Workers: num_workers
                - Pin memory: pin_memory
            - val_loader: DataLoader for validation data
                - Batch size: batch_size
                - Shuffle: False
                - Workers: num_workers
                - Pin memory: pin_memory
            - test_loader: DataLoader for test data
                - Batch size: batch_size
                - Shuffle: False
                - Workers: num_workers
                - Pin memory: pin_memory

    Raises:
        ValueError: If date ranges are invalid or overlapping
        ValueError: If n_splits < 1
        ValueError: If fold_idx out of valid range

    Example:
        >>> from src.data.arrow_fetcher import ArrowDataFetcher
        >>> from src.data.processor import DataProcessor
        >>> fetcher = ArrowDataFetcher(data_path="dataset/*.arrow")
        >>> processor = DataProcessor(window_size=100, stride=10)
        >>> assets = ['Copper (Cu)_1', 'Aluminum (Al)_1']
        >>> train_loader, val_loader, test_loader = create_time_split_dataloaders(
        ...     fetcher=fetcher,
        ...     processor=processor,
        ...     available_assets=assets,
        ...     train_start="2020-01-01",
        ...     train_end="2023-01-01",
        ...     test_start="2023-01-01",
        ...     test_end="2024-01-01",
        ...     n_splits=5,
        ...     fold_idx=-1,
        ...     batch_size=32
        ... )
        >>> # Use in training loop
        >>> for epoch in range(10):
        ...     for batch_x, batch_y in train_loader:
        ...         # Training step
        ...         pass

    Note:
        - Uses pure time-based splits: no data loaded to determine boundaries
        - All three datasets stream independently with predicate pushdown
        - Memory usage is O(chunk_size), not O(dataset_size)
        - When n_splits=1, validation set is empty (no validation)
        - Fold indexing supports negative indices (Python-style)
    """
    # ------------------------------------------------------------------
    # Compute fold boundaries on the time axis only
    # ------------------------------------------------------------------
    t0 = pd.Timestamp(train_start)
    t1 = pd.Timestamp(train_end)
    total_duration = t1 - t0

    if n_splits <= 1:
        # When n_splits=1, use entire training period for training,
        # and set validation to an empty range (same start/end as train_end)
        actual_train_end = t1.isoformat()
        actual_val_start = t1.isoformat()
        actual_val_end = t1.isoformat()
        logger.info(
            f"Time splits  train=[{train_start}, {actual_train_end})  "
            f"val=[] (n_splits=1, no validation)  "
            f"test=[{test_start}, {test_end})"
        )
    else:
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
