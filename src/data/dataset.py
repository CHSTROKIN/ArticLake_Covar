"""PyTorch dataset classes for correlation prediction."""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import Tuple, Optional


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


from torch.utils.data import IterableDataset
import pandas as pd

class StreamingCorrelationDataset(IterableDataset):
    """PyTorch IterableDataset for out-of-core correlation matrix streaming.
    
    Dynamically consumes resampled price dataframes yielded chunk-by-chunk 
    from a data fetcher. Maintains boundary state to ensure rolling windows 
    cross over chunks perfectly seamlessly.
    """
    
    def __init__(
        self, 
        fetcher, 
        processor, 
        available_assets: list,
        start_fraction: float = 0.0,
        end_fraction: float = 1.0
    ):
        """Initialize streaming dataset.
        
        Args:
            fetcher: The ArrowDataFetcher instance exposing `iter_merged_prices`.
            processor: The DataProcessor instance for creating samples.
            available_assets: List of metal symbol columns expected.
            start_fraction: Used to interleave Train/Test sequentially.
            end_fraction: (0.0 to 0.8 mostly Train chunks, >0.8 Test chunks).
        """
        super().__init__()
        self.fetcher = fetcher
        self.processor = processor
        self.available_assets = available_assets
        self.is_train = start_fraction < 0.5
        
    def __iter__(self):
        remainder = pd.DataFrame()
        
        for chunk_idx, price_df in enumerate(self.fetcher.iter_merged_prices()):
            # Deterministic Time-Series safe split: 8 contiguous train chunks against 2 test chunks
            is_train_block = (chunk_idx % 10) < 8
            
            if self.is_train and not is_train_block:
                remainder = pd.DataFrame() # Drop boundary across test block gap
                continue
            elif not self.is_train and is_train_block:
                remainder = pd.DataFrame() # Drop boundary across train block gap
                continue
                
            # Stitch the unconsumed boundary buffer from the previous valid chunk
            if not remainder.empty:
                combined_df = pd.concat([remainder, price_df])
                combined_df = combined_df[~combined_df.index.duplicated(keep='last')].sort_index()
            else:
                combined_df = price_df.copy()
                
            # Not enough data for a single full rolling window yet
            if len(combined_df) < 2 * self.processor.window_size:
                remainder = combined_df
                continue
                
            filled_prices, raw_prices = self.processor.prepare_data(combined_df, self.available_assets)
            
            try:
                X_chunk, Y_chunk = self.processor.create_samples(filled_prices, raw_prices, self.available_assets)
            except ValueError:
                remainder = combined_df
                continue
                
            for x, y in zip(X_chunk, Y_chunk):
                # Shape validations just to ensure models get standard format
                assert x.shape == (self.processor.window_size, len(self.available_assets))
                yield torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
                
            # Safely reserve precisely the final (2 * window_size) items to seamlessly bridge the next adjacent chunk.
            keep_len = 2 * self.processor.window_size
            if len(combined_df) > keep_len:
                remainder = combined_df.iloc[-keep_len:].copy()
            else:
                remainder = combined_df.copy()


def create_streaming_dataloaders(
    fetcher,
    processor,
    available_assets: list,
    batch_size: int = 32,
    num_workers: int = 0,
    pin_memory: bool = True
) -> Tuple[DataLoader, DataLoader]:
    """Create streaming train and test dataloaders for infinite dataset sequences.
    
    Args:
        fetcher: The ArrowDataFetcher instance.
        processor: The DataProcessor instance.
        available_assets: List of active asset identifiers.
        batch_size: Batch size.
        num_workers: Data loading workers.
        pin_memory: Pin memory.
        
    Returns:
        Tuple of (train_loader, test_loader)
    """
    train_dataset = StreamingCorrelationDataset(
        fetcher, processor, available_assets, start_fraction=0.0, end_fraction=0.8
    )
    test_dataset = StreamingCorrelationDataset(
        fetcher, processor, available_assets, start_fraction=0.8, end_fraction=1.0
    )
    
    # Shuffle isn't naturally supported on IterableDatasets without buffers.
    # Sequential yields are native and required for accurate rolling boundaries anyways.
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=False, 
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
