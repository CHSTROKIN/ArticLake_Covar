"""Simple Neural Network model for correlation prediction."""

import torch
import torch.nn as nn

from .base import BaseModel, CholeskyDecoder


class SimpleNN(BaseModel):
    """Simple feedforward neural network for correlation prediction.
    
    Architecture:
        - Flatten input time series
        - MLP encoder
        - Cholesky decoder for valid correlation matrices
    """
    
    def __init__(
        self, 
        n_assets: int, 
        window_size: int, 
        hidden_dim: int = 128,
        encoder_dim: int = 64,
        device: str = "cuda"
    ):
        """Initialize SimpleNN model.
        
        Args:
            n_assets: Number of assets
            window_size: Input window size
            hidden_dim: First hidden layer dimension
            encoder_dim: Encoder output dimension
            device: Device for computation
        """
        self.hidden_dim = hidden_dim
        self.encoder_dim = encoder_dim
        super().__init__(n_assets, window_size, device)
    
    def _init_decoder(self):
        """Initialize Cholesky decoder."""
        flatten_dim = self.n_assets * self.window_size
        self.encoder = nn.Sequential(
            nn.Linear(flatten_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.encoder_dim),
            nn.ReLU()
        )
        self.decoder = CholeskyDecoder(self.n_assets, self.encoder_dim)
    
    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input time series.
        
        Args:
            x: Input tensor (batch, window, n_assets)
            
        Returns:
            Encoded representation (batch, encoder_dim)
        """
        batch_size = x.shape[0]
        x_flat = x.view(batch_size, -1)  # Flatten
        return self.encoder(x_flat)
    
    def __repr__(self) -> str:
        return (
            f"SimpleNN(n_assets={self.n_assets}, "
            f"window_size={self.window_size}, "
            f"hidden_dim={self.hidden_dim}, "
            f"encoder_dim={self.encoder_dim})"
        )
