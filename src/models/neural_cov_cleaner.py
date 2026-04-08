"""End-to-End Neural Covariance Cleaning model (Bongiorno et al. 2026).

Implements the architecture described in "End-to-End Neural Covariance Cleaning":
    Module 1: Learnable Lag-Transformation
    Module 2: Eigenvalue Cleaning (BiLSTM)
    Module 3: Marginal Volatility Scaling (MLP)

The model produces a PSD inverse covariance matrix and GMV portfolio weights,
trained end-to-end with portfolio variance as the loss function.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, Any
import numpy as np
import logging

logger = logging.getLogger(__name__)


class LearnableLagTransform(nn.Module):
    """Module 1: Learnable temporal weighting and soft-clipping of returns.

    Applies a parametric transform to every raw return:
        r_tilde = (alpha_t / beta_t) * tanh(252 * beta_t * r_t)

    where alpha_t scales the influence of lag t, and beta_t controls
    outlier sensitivity via the tanh saturation.
    """

    def __init__(self, window_size: int):
        """Initialize learnable lag transformation.

        Args:
            window_size: Lookback window size (delta_t_in).
        """
        super().__init__()
        self.window_size = window_size

        # Learnable parameters for each lag position
        # alpha controls scaling, beta controls saturation/outlier sensitivity
        self.alpha = nn.Parameter(torch.ones(window_size))
        self.beta = nn.Parameter(torch.ones(window_size) * 0.01)  # Start small for stability

    def forward(self, R: torch.Tensor) -> torch.Tensor:
        """Apply learnable lag transformation.

        Args:
            R: Raw return matrix of shape (batch, window_size, n_assets)

        Returns:
            Transformed return matrix of same shape
        """
        # alpha, beta are shape (window_size,) -> broadcast to (batch, window_size, n_assets)
        alpha = self.alpha.view(1, self.window_size, 1)  # (1, T, 1)
        beta = self.beta.view(1, self.window_size, 1)  # (1, T, 1)

        # Transformation: (alpha/beta) * tanh(252 * beta * R)
        # Clamp beta to avoid division by zero
        beta_safe = beta.clamp(min=1e-6)
        
        R_tilde = (alpha / beta_safe) * torch.tanh(252.0 * beta_safe * R)
        return R_tilde

    def get_decay_profile(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return the learned decay and sensitivity profiles.

        Returns:
            Tuple of (alpha, beta) as numpy arrays
        """
        return self.alpha.detach().cpu().numpy(), self.beta.detach().cpu().numpy()


class EigenvalueCleanerBiLSTM(nn.Module):
    """Module 2: BiLSTM-based eigenvalue cleaning (Rotation Invariant Estimator).

    Treats sorted eigenvalues as a 1D sequence and uses BiLSTM to learn
    a cleaned spectrum, producing cleaned inverse eigenvalues.
    """

    def __init__(self, hidden_size: int = 64, n_assets: int = 30):
        """Initialize eigenvalue cleaner.

        Args:
            hidden_size: BiLSTM hidden dimension (omega=64 in paper).
            n_assets: Number of assets (used for initialization).
        """
        super().__init__()
        self.hidden_size = hidden_size

        # BiLSTM processes sorted eigenvalue sequence
        # Input: eigenvalue + aspect ratio q = n/T (appended as feature)
        input_size = 2  # eigenvalue + aspect_ratio

        self.bilstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )

        # Dense layer with softplus activation for inverse eigenvalues
        # Concatenated hidden states from forward + backward passes
        self.fc = nn.Linear(2 * hidden_size, hidden_size)
        self.fc_out = nn.Linear(hidden_size, 1)

        # Trace constraint scale factor (learnable scalar for normalization)
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(
        self, eigenvalues: torch.Tensor, aspect_ratio: torch.Tensor
    ) -> torch.Tensor:
        """Clean eigenvalues and produce inverse eigenvalue matrix.

        Args:
            eigenvalues: Sorted eigenvalues of shape (batch, n_assets),
                        sorted in ascending order.
            aspect_ratio: Broadcastable scalar q = n / delta_t_in.

        Returns:
            Cleaned inverse eigenvalues as diagonal tensor of shape (batch, n_assets, n_assets)
        """
        batch_size, n = eigenvalues.shape

        # Create input sequence: [lambda_k, q] for each position k
        q_expanded = aspect_ratio.expand(batch_size, n).unsqueeze(-1)  # (batch, n, 1)
        lambda_expanded = eigenvalues.unsqueeze(-1)  # (batch, n, 1)
        lstm_input = torch.cat([lambda_expanded, q_expanded], dim=-1)  # (batch, n, 2)

        # BiLSTM forward pass
        lstm_out, _ = self.bilstm(lstm_input)  # (batch, n, 2*hidden)

        # Dense layers with activation
        h = F.leaky_relu(self.fc(lstm_out))  # (batch, n, hidden)
        raw_inv_eigen = self.fc_out(h).squeeze(-1)  # (batch, n)

        # Softplus activation ensures positive inverse eigenvalues
        inv_eigen = F.softplus(raw_inv_eigen)  # (batch, n)

        # Trace constraint: normalize so sum of inverse eigenvalues = n
        # This ensures the average variance contribution is preserved
        current_sum = inv_eigen.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        inv_eigen = inv_eigen * (n / current_sum)

        # Create diagonal matrix
        diag_inv_eigen = torch.diag_embed(inv_eigen)  # (batch, n, n)
        return diag_inv_eigen, inv_eigen


class VolatilityMLP(nn.Module):
    """Module 3: MLP-based marginal volatility cleaning.

    Processes each asset's marginal volatility independently using a shared MLP,
    producing cleaned inverse volatility estimates.
    """

    def __init__(self):
        """Initialize volatility MLP.

        Architecture: 3-layer MLP (64, 32, 16) with LeakyReLU,
        final layer outputs 1 with Softplus activation.
        """
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(1, 64),
            nn.LeakyReLU(),
            nn.Linear(64, 32),
            nn.LeakyReLU(),
            nn.Linear(32, 16),
            nn.LeakyReLU(),
        )
        self.fc_out = nn.Linear(16, 1)

    def forward(self, volatilities: torch.Tensor) -> torch.Tensor:
        """Process marginal volatilities to get cleaned inverse volatilities.

        Args:
            volatilities: Marginal std of shape (batch, n_assets) or (batch, n_assets, 1)

        Returns:
            Tuple of (diagonal inverse vol matrix, inverse vol vector)
        """
        if volatilities.dim() == 2:
            vol = volatilities.unsqueeze(-1)  # (batch, n, 1)
        else:
            vol = volatilities

        # Shared MLP forward pass
        h = self.mlp(vol)  # (batch, n, 16)
        raw_inv_vol = self.fc_out(h).squeeze(-1)  # (batch, n)

        # Softplus ensures positive inverse volatilities
        inv_vol = F.softplus(raw_inv_vol)  # (batch, n)

        # Scale normalization: divide each by mean of all inverse volatilities
        mean_inv_vol = inv_vol.mean(dim=-1, keepdim=True).clamp(min=1e-8)
        inv_vol_normalized = inv_vol / mean_inv_vol

        # Create diagonal matrix
        diag_inv_vol = torch.diag_embed(inv_vol_normalized)  # (batch, n, n)
        return diag_inv_vol, inv_vol_normalized


class NeuralCovarianceCleaner(nn.Module):
    """End-to-End Neural Covariance Cleaning architecture.

    Combines three modules to produce a PSD inverse covariance matrix:
        1. LearnableLagTransform: Preprocess returns
        2. EigenvalueCleanerBiLSTM: Denoise correlation spectrum
        3. VolatilityMLP: Clean marginal volatilities

    The model then reconstructs the full inverse covariance matrix and
    computes Global Minimum Variance (GMV) portfolio weights.
    """

    def __init__(
        self,
        n_assets: int,
        window_size: int,
        bilstm_hidden: int = 64,
        device: str = "cuda",
    ):
        """Initialize the neural covariance cleaner.

        Args:
            n_assets: Number of assets (tenors/metals).
            window_size: Lookback window size (delta_t_in=1200 in paper).
            bilstm_hidden: BiLSTM hidden size (omega=64 in paper).
            device: Device for computation.
        """
        super().__init__()
        self.n_assets = n_assets
        self.window_size = window_size
        self.device = device
        self.aspect_ratio = n_assets / window_size  # q = n / T

        # Module 1: Learnable Lag Transformation
        self.lag_transform = LearnableLagTransform(window_size)

        # Module 2: Eigenvalue Cleaning (BiLSTM)
        self.eigenvalue_cleaner = EigenvalueCleanerBiLSTM(
            hidden_size=bilstm_hidden, n_assets=n_assets
        )

        # Module 3: Volatility Scaling (MLP)
        self.volatility_mlp = VolatilityMLP()

        # Diagonal projection constant for unit diagonal enforcement
        self.eps = 1e-6

    def _compute_correlation_matrix(self, R_tilde: torch.Tensor) -> torch.Tensor:
        """Compute empirical correlation matrix from transformed returns.

        Args:
            R_tilde: Transformed return matrix of shape (batch, window_size, n_assets)

        Returns:
            Correlation matrix of shape (batch, n_assets, n_assets)
        """
        batch_size = R_tilde.shape[0]

        # Compute mean over time axis
        mean_returns = R_tilde.mean(dim=1, keepdim=True)  # (batch, 1, n)

        # Demeaned returns
        centered = R_tilde - mean_returns  # (batch, T, n)

        # Covariance: (1/(T-1)) * R^T @ R per batch
        # Shape: (batch, n, n)
        cov = torch.bmm(centered.transpose(1, 2), centered) / (self.window_size - 1)

        # Convert to correlation matrix
        std_devs = torch.sqrt(torch.diagonal(cov, dim1=1, dim2=2) + self.eps)  # (batch, n)
        std_inv = 1.0 / std_devs  # (batch, n)

        # D_inv @ cov @ D_inv
        D_inv = torch.diag_embed(std_inv)  # (batch, n, n)
        corr = torch.bmm(D_inv, torch.bmm(cov, D_inv))  # (batch, n, n)

        # Ensure symmetry
        corr = (corr + corr.transpose(1, 2)) / 2.0
        return corr

    def _compute_volatilities(self, R_tilde: torch.Tensor) -> torch.Tensor:
        """Compute marginal volatilities from transformed returns.

        Args:
            R_tilde: Transformed return matrix of shape (batch, window_size, n_assets)

        Returns:
            Marginal std of shape (batch, n_assets)
        """
        # Sample standard deviation over time axis
        vol = R_tilde.std(dim=1)  # (batch, n)
        return vol

    def forward(
        self, R: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Forward pass through the complete pipeline.

        Args:
            R: Raw return matrix of shape (batch, window_size, n_assets)

        Returns:
            Tuple of:
                - Sigma_inv_NN: Inverse covariance matrix (batch, n, n)
                - w_gmv: GMV portfolio weights (batch, n)
                - corr_NN: Cleaned correlation matrix (batch, n, n)
                - intermediate: Dict with intermediate outputs for debugging
        """
        batch_size = R.shape[0]
        n = self.n_assets

        # --- Module 1: Learnable Lag Transformation ---
        R_tilde = self.lag_transform(R)  # (batch, T, n)

        # --- Spectral Decomposition ---
        corr_tilde = self._compute_correlation_matrix(R_tilde)  # (batch, n, n)
        volatilities = self._compute_volatilities(R_tilde)  # (batch, n)

        # Eigendecomposition of correlation matrix
        # eigenvalues returned in ascending order
        eigenvalues, eigenvectors = torch.linalg.eigh(corr_tilde)  # (batch, n), (batch, n, n)

        # --- Module 2: Eigenvalue Cleaning ---
        q = torch.tensor(self.aspect_ratio, device=self.device)
        diag_inv_eigen, inv_eigen_values = self.eigenvalue_cleaner(
            eigenvalues, q
        )  # (batch, n, n), (batch, n)

        # --- Module 3: Volatility Cleaning ---
        diag_inv_vol, inv_vol_values = self.volatility_mlp(volatilities)  # (batch, n, n), (batch, n)

        # --- PSD Recombination ---
        # Reconstruct eigenvectors with diagonal projection for unit diagonal
        # V_NN = V * D where D ensures unit diagonal after reconstruction
        # Following paper Eq. 12: rescale eigenvectors

        # Build cleaned inverse correlation: V @ Lambda_inv @ V^T
        # First compute V_NN with diagonal projection
        # V_NN_i = V_i / sqrt(V @ Lambda_inv @ V^T)_ii  for unit diagonal
        clean_corr_inv = torch.bmm(
            eigenvectors, torch.bmm(diag_inv_eigen, eigenvectors.transpose(1, 2))
        )  # (batch, n, n)

        # Extract diagonal for rescaling
        clean_corr_diag = torch.diagonal(clean_corr_inv, dim1=1, dim2=2)  # (batch, n)
        diag_scale = 1.0 / torch.sqrt(clean_corr_diag.clamp(min=self.eps))  # (batch, n)
        D_scale = torch.diag_embed(diag_scale)  # (batch, n, n)

        # Rescaled: V_NN = V @ D_scale
        V_NN = torch.bmm(eigenvectors, D_scale)  # (batch, n, n)

        # Full inverse covariance: Diag(sigma_inv) @ V_NN @ Lambda_inv @ V_NN^T @ Diag(sigma_inv)
        middle = torch.bmm(
            V_NN, torch.bmm(diag_inv_eigen, V_NN.transpose(1, 2))
        )  # (batch, n, n)
        Sigma_inv_NN = torch.bmm(
            diag_inv_vol, torch.bmm(middle, diag_inv_vol)
        )  # (batch, n, n)

        # Ensure symmetry
        Sigma_inv_NN = (Sigma_inv_NN + Sigma_inv_NN.transpose(1, 2)) / 2.0

        # --- GMV Weights ---
        # w = Sigma_inv @ 1 / (1^T @ Sigma_inv @ 1)
        ones = torch.ones(batch_size, n, 1, device=self.device)  # (batch, n, 1)
        numerator = torch.bmm(Sigma_inv_NN, ones).squeeze(-1)  # (batch, n)
        denominator = torch.bmm(ones.transpose(1, 2), Sigma_inv_NN).bmm(ones).squeeze(-1).squeeze(-1)  # (batch,)

        # Avoid division by zero
        denominator = denominator.clamp(min=self.eps)
        w_gmv = numerator / denominator.unsqueeze(-1)  # (batch, n)

        # Cleaned correlation for output compatibility
        corr_NN = torch.inverse(clean_corr_inv.clamp(min=-1e6, max=1e6))
        # Ensure symmetry and unit diagonal
        corr_NN = (corr_NN + corr_NN.transpose(1, 2)) / 2.0
        d = torch.sqrt(torch.diagonal(corr_NN, dim1=1, dim2=2).clamp(min=self.eps))
        D_inv_corr = torch.diag_embed(1.0 / d)
        corr_NN = torch.bmm(D_inv_corr, torch.bmm(corr_NN, D_inv_corr))
        corr_NN = (corr_NN + corr_NN.transpose(1, 2)) / 2.0

        intermediate = {
            "R_tilde": R_tilde,
            "eigenvalues": eigenvalues,
            "inv_eigen_values": inv_eigen_values,
            "volatilities": volatilities,
            "inv_vol_values": inv_vol_values,
            "corr_tilde": corr_tilde,
        }

        return Sigma_inv_NN, w_gmv, corr_NN, intermediate


class NeuralCovPredictor(nn.Module):
    """Wrapper that provides a familiar prediction interface.

    Wraps NeuralCovarianceCleaner to output cleaned correlation matrices
    for compatibility with existing evaluation/backtest code, while
    internally using the full pipeline with portfolio variance loss.
    """

    def __init__(
        self,
        n_assets: int,
        window_size: int,
        bilstm_hidden: int = 64,
        device: str = "cuda",
    ):
        """Initialize the predictor wrapper.

        Args:
            n_assets: Number of assets.
            window_size: Lookback window size (delta_t_in).
            bilstm_hidden: BiLSTM hidden size.
            device: Device for computation.
        """
        super().__init__()
        self.cleaner = NeuralCovarianceCleaner(
            n_assets=n_assets,
            window_size=window_size,
            bilstm_hidden=bilstm_hidden,
            device=device,
        )
        self.n_assets = n_assets
        self.device = device

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning cleaned correlation matrix.

        Args:
            x: Input returns of shape (batch, window_size, n_assets)

        Returns:
            Cleaned correlation matrix of shape (batch, n_assets, n_assets)
        """
        _, _, corr_NN, _ = self.cleaner(x)
        return corr_NN

    def forward_full(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict]:
        """Forward pass returning full pipeline outputs.

        Args:
            x: Input returns of shape (batch, window_size, n_assets)

        Returns:
            Tuple of (Sigma_inv, GMV weights, correlation, intermediates)
        """
        return self.cleaner(x)

    def get_config(self) -> Dict[str, Any]:
        """Get model configuration."""
        return {
            "n_assets": self.n_assets,
            "window_size": self.cleaner.window_size,
            "bilstm_hidden": self.cleaner.eigenvalue_cleaner.hidden_size,
            "name": self.__class__.__name__,
        }