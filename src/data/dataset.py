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
