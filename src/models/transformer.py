"""Transformer model for correlation prediction."""

import torch
import torch.nn as nn

from .base import BaseModel, CholeskyDecoder


class TimeSeriesTransformer(BaseModel):
    """Transformer encoder for time series correlation prediction.

    Architecture:
        - Input projection to d_model dimensions
        - Positional encoding
        - Transformer encoder layers
        - Global average pooling
        - Cholesky decoder
    """

    def __init__(
        self,
        n_assets: int,
        window_size: int,
        d_model: int = 32,
        n_head: int = 4,
        num_layers: int = 2,
        device: str = "cuda",
    ):
        """Initialize Transformer model.

        Args:
            n_assets: Number of assets
            window_size: Input window size
            d_model: Model dimension
            n_head: Number of attention heads
            num_layers: Number of transformer layers
            device: Device for computation
        """
        self.d_model = d_model
        self.n_head = n_head
        self.num_layers = num_layers
        super().__init__(n_assets, window_size, device)

    def _init_decoder(self):
        """Initialize encoder and decoder."""
        # Input projection
        self.input_proj = nn.Linear(self.n_assets, self.d_model)

        # Learnable positional encoding
        self.pos_enc = nn.Parameter(torch.randn(1, self.window_size, self.d_model))

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.n_head,
            batch_first=True,
            dim_feedforward=self.d_model * 4,
            dropout=0.1,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=self.num_layers)

        # Pooling and output
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.decoder = CholeskyDecoder(self.n_assets, self.d_model)

        # Adjacency mask for structure-aware attention (default fully connected)
        # Added for compatibility with SparseGraphTransformer requirement
        self.register_parameter(
            "adj_mask",
            nn.Parameter(torch.ones(self.n_assets, self.n_assets)),
        )

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input time series with transformer.

        Args:
            x: Input tensor (batch, window, n_assets)

        Returns:
            Encoded representation (batch, d_model)
        """
        # Project and add positional encoding
        x_emb = self.input_proj(x) + self.pos_enc

        # Transformer encoding
        x_trans = self.transformer(x_emb)

        # Global average pooling over time
        x_trans = x_trans.transpose(1, 2)  # (batch, d_model, window)
        x_pool = self.pool(x_trans).squeeze(2)  # (batch, d_model)

        return x_pool

    def __repr__(self) -> str:
        return (
            f"TimeSeriesTransformer("
            f"n_assets={self.n_assets}, "
            f"window_size={self.window_size}, "
            f"d_model={self.d_model}, "
            f"n_head={self.n_head}, "
            f"num_layers={self.num_layers})"
        )
