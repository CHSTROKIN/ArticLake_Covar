"""Abstract base model class for correlation prediction."""

import torch
import torch.nn as nn
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
import numpy as np


class BaseModel(nn.Module, ABC):
    """Abstract base class for all correlation prediction models.

    All models must implement the encoding and decoding logic
    to produce correlation matrices from input time series.
    """

    def __init__(self, n_assets: int, window_size: int, device: str = "cuda"):
        """Initialize base model.

        Args:
            n_assets: Number of assets/metals
            window_size: Input time series window size
            device: Device for computation
        """
        super().__init__()
        self.n_assets = n_assets
        self.window_size = window_size
        self.device = device

        # Initialize decoder
        self._init_decoder()

    @abstractmethod
    def _init_decoder(self):
        """Initialize the decoder that produces correlation matrices."""
        pass

    @abstractmethod
    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input time series to hidden representation.

        Args:
            x: Input tensor of shape (batch, window, n_assets)

        Returns:
            Hidden representation tensor
        """
        pass

    @staticmethod
    def _normalize_features(x: torch.Tensor) -> torch.Tensor:
        """
        Static feature scaling tailored for high-frequency financial data.
        x shape: [B, W, N, F] (Batch, Window, Assets, Features)

        Feature layout (F = 6 + 4*(n_levels-1)), as produced by
        DataProcessor.process_data:
          [0]        mid-price return              → × 1000
          [1]        log(bestBidSize + 1)          → ÷ 20
          [2]        log(bestOfferSize + 1)        → ÷ 20
          [3]        OFI                           → passthrough (already in [-1, 1])
          [4]        relative bid-ask spread       → passthrough (calibrated O(1))
          [5]        micro-price deviation         → passthrough (calibrated O(1))
          [6+4*j+0]  log_bid_depth_{k}             → passthrough (calibrated O(1))
          [6+4*j+1]  log_offer_depth_{k}           → passthrough (calibrated O(1))
          [6+4*j+2]  log(bidSize_{k} + 1)          → ÷ 20
          [6+4*j+3]  log(offerSize_{k} + 1)        → ÷ 20

        The microstructure channels (3-5) and the per-level log-depth channels
        are already normalised to ~O(1) in process_data (via FEATURE_*_SCALE),
        so they are passed through here; only the return and the log-size
        channels keep their historical ×1000 / ÷20 treatment.
        """
        x_norm = x.clone()
        if x_norm.dim() == 4:
            n_f = x_norm.shape[-1]
            if n_f >= 1:
                x_norm[..., 0] = x[..., 0] * 1000.0
            if n_f >= 2:
                x_norm[..., 1] = x[..., 1] / 20.0
            if n_f >= 3:
                x_norm[..., 2] = x[..., 2] / 20.0
            # Channels 3-5 (OFI / relative spread / micro-price deviation) are
            # passed through unchanged. Per-level blocks start at index 6 with
            # layout [log_bid_depth, log_offer_depth, log_bid_size, log_offer_size]:
            # depths pass through, only the two log-size channels get ÷20.
            for idx in range(6, n_f):
                pos = (idx - 6) % 4
                if pos >= 2:
                    x_norm[..., idx] = x[..., idx] / 20.0
        # Backward compatibility: returns-only input (3D)
        elif x_norm.dim() == 3 or (x_norm.dim() == 4 and x_norm.shape[-1] == 1):
            x_norm = x_norm * 100.0

        return x_norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the model.

        Args:
            x: Input tensor of shape (batch, window, n_assets)
               or (batch, window, n_assets, n_features)

        Returns:
            Predicted correlation matrix (batch, n_assets, n_assets)
        """
        x = self._normalize_features(x)
        hidden = self._encode(x)
        return self.decoder(hidden)

    def predict(self, x: np.ndarray | torch.Tensor) -> torch.Tensor:
        """Predict correlation matrices from numpy or tensor input.

        Args:
            x: Input of shape (batch, window, n_assets) —
               numpy array or torch Tensor.

        Returns:
            Predicted correlation matrices as torch.Tensor (batch, n_assets, n_assets).
            Call .cpu().numpy() only when numpy is explicitly required.
        """
        self.eval()
        with torch.no_grad():
            if isinstance(x, torch.Tensor):
                x = x.to(dtype=torch.float32, device=self.device)
            else:
                x = torch.as_tensor(x, dtype=torch.float32, device=self.device)
            pred = self.forward(x)
        return pred.cpu()

    def get_config(self) -> Dict[str, Any]:
        """Get model configuration."""
        return {
            "n_assets": self.n_assets,
            "window_size": self.window_size,
            "name": self.__class__.__name__,
        }


class CholeskyDecoder(nn.Module):
    """Decoder that produces valid correlation matrices via Cholesky decomposition.

    This ensures the output is always a positive definite correlation matrix.
    """

    def __init__(self, n_assets: int, hidden_dim: int):
        """Initialize Cholesky decoder.

        Args:
            n_assets: Number of assets
            hidden_dim: Dimension of input hidden vector
        """
        super().__init__()
        self.n_assets = n_assets
        self.n_params = n_assets * (n_assets + 1) // 2  # Lower triangular params

        self.fc = nn.Linear(hidden_dim, self.n_params)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Generate correlation matrix from hidden representation.

        Args:
            x: Hidden representation (batch, hidden_dim)

        Returns:
            Correlation matrix (batch, n_assets, n_assets)
        """
        batch_size = x.shape[0]

        # Get lower triangular parameters
        params = self.fc(x)

        # Build lower triangular matrix L
        L = torch.zeros(batch_size, self.n_assets, self.n_assets, device=x.device, dtype=x.dtype)

        # Fill lower triangular
        indices = torch.tril_indices(self.n_assets, self.n_assets, device=x.device)

        L[:, indices[0], indices[1]] = params

        # Ensure diagonal is positive (exp for positivity)
        # Clamp before exp to prevent overflow (exp(20) ≈ 5e8, safe; exp(88) = inf)
        diag_indices = torch.arange(self.n_assets, device=x.device)
        L[:, diag_indices, diag_indices] = torch.exp(
            torch.clamp(L[:, diag_indices, diag_indices], min=-20.0, max=20.0)
        )

        # Compute covariance: Sigma = L @ L^T
        cov = torch.bmm(L, L.transpose(1, 2))

        # Convert to correlation: C_ij = S_ij / sqrt(S_ii * S_jj)
        std = torch.sqrt(torch.diagonal(cov, dim1=1, dim2=2)).unsqueeze(2)
        corr = cov / (torch.bmm(std, std.transpose(1, 2)) + 1e-6)

        return corr


class PSDDecoder(nn.Module):
    """Decoder that produces valid correlation matrices using Positive Semi-Definite low-rank factorization.
    """
    def __init__(self, n_assets: int, hidden_dim: int, rank: int = 4):
        """Initialize PSD decoder.
        
        Args:
            n_assets: Number of assets
            hidden_dim: Output dimension of node embeddings
            rank: Rank of factor loading matrix
        """
        super().__init__()
        self.n_assets = n_assets
        self.rank = rank
        
        # Predict factor loadings
        self.W_proj = nn.Linear(hidden_dim, rank)
        # Initialize W_proj with Xavier normal to break symmetry and prevent vanishing gradients
        nn.init.xavier_normal_(self.W_proj.weight, gain=1.0)
        
        # Predict idiosyncratic risk (diagonal elements) to ensure strictly positive variance
        self.sigma_sq_proj = nn.Linear(hidden_dim, 1)
        # Initialize idiosyncratic risk bias negatively so softplus output starts smaller
        nn.init.constant_(self.sigma_sq_proj.bias, -2.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Generate correlation matrix from node embeddings.
        
        Args:
            x: Node embeddings (batch, n_assets, hidden_dim)
            
        Returns:
            Correlation matrix (batch, n_assets, n_assets)
        """
        batch_size = x.shape[0]
        
        # W -> [batch, n_assets, rank]
        W = self.W_proj(x)
        
        # sigma_sq -> [batch, n_assets] (Using softplus to ensure strictly positive diagonal added value)
        import torch.nn.functional as F
        sigma_sq = F.softplus(self.sigma_sq_proj(x).squeeze(-1)) + 1e-6
        
        # Sigma = W * W^T + diag(sigma_sq)
        cov = torch.bmm(W, W.transpose(1, 2))
        
        # Add sigma_sq to diagonal
        diag_indices = torch.arange(self.n_assets, device=x.device)
        cov[:, diag_indices, diag_indices] = cov[:, diag_indices, diag_indices] + sigma_sq
        
        # Convert to correlation matrix
        # Clamp diagonal to prevent NaN from numerical negative values
        diag = torch.diagonal(cov, dim1=1, dim2=2).clamp(min=1e-8)
        std = diag.sqrt().unsqueeze(2)
        corr = cov / (torch.bmm(std, std.transpose(1, 2)) + 1e-6)
        
        # Final safety clamp and diagonal enforcement
        corr = torch.clamp(corr, min=-1.0, max=1.0)
        I = torch.eye(self.n_assets, device=x.device).unsqueeze(0).expand(batch_size, self.n_assets, self.n_assets)
        corr = corr * (1 - I) + I
        
        return corr


class EWMABaseline:
    """Exponentially Weighted Moving Average baseline (non-DL).

    This provides a classical baseline for comparison.
    """

    def __init__(self, alpha: float = 0.94):
        """Initialize EWMA.

        Args:
            alpha: Smoothing factor (0 < alpha < 1)
        """
        self.alpha = alpha
        self.output_type = "covariance"

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Predict correlation using EWMA.

        Args:
            x: Input tensor (batch, window, n_assets)

        Returns:
            Predicted correlation matrices as torch.Tensor (batch, n_assets, n_assets).
            Call .numpy() only when numpy is explicitly required.
        """
        x_np = x.cpu().numpy() if x.is_cuda else x.numpy()

        # Extract price return feature if there are multiple features
        if len(x_np.shape) == 4:
            x_np = x_np[..., 0]

        preds = []
        for i in range(x_np.shape[0]):
            window = x_np[i]

            # Compute EWMA weights
            t = len(window)
            weights = np.array([self.alpha ** (t - 1 - tau) for tau in range(t)])
            weights /= weights.sum()

            # Weighted mean
            mean = np.average(window, axis=0, weights=weights)
            demeaned = window - mean

            # Weighted covariance
            cov = (demeaned.T * weights) @ demeaned

            preds.append(cov)

        return torch.from_numpy(np.array(preds, dtype=np.float32))

    def __repr__(self) -> str:
        return f"EWMABaseline(alpha={self.alpha})"
