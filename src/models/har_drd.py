"""HAR-DRD baseline model for dynamic correlation prediction.

Implements the Correlation (R) forecasting component of the HAR-DRD 
(Heterogeneous Autoregressive - Diagonal Robust DCC) model.
It decomposes historical returns into short-term, medium-term, and 
long-term realized correlation matrices, and linearly combines them 
using Non-Negative Least Squares (NNLS) weights.
"""

import numpy as np
import torch
from scipy.optimize import nnls
from typing import Optional
import logging
import warnings

logger = logging.getLogger(__name__)

class HARDRDBaseline:
    """Heterogeneous Autoregressive (HAR) model for Realized Correlation.
    
    Features:
        - Extracts short, medium, and long-term realized correlations.
        - Learns global component weights via Non-Negative Least Squares (NNLS).
        - Extremely robust to sparse data (0 values) via fallback weights.
    """

    def __init__(self, short_win: int = 128, med_win: int = 512, long_win: int = 1024):
        """Initialize HAR-DRD with predefined component horizons."""
        self.short_win = short_win
        self.med_win = med_win
        self.long_win = long_win
        
        # HAR parameters (scalar weights for matrices)
        self.w_s: float = 0.6
        self.w_m: float = 0.3
        self.w_l: float = 0.1
        self.w_bar: float = 0.0  # Weight for unconditional correlation
        
        # Unconditional correlation matrix
        self.R_bar: Optional[np.ndarray] = None
        self._fitted: bool = False

    # ------------------------------------------------------------------
    # Stage 1 – OLS Fitting for HAR Weights
    # ------------------------------------------------------------------

    def fit(self, returns: np.ndarray) -> "HARDRDBaseline":
        """Fit HAR correlation weights using OLS on historical rolling windows.
        
        Args:
            returns: (T, n_assets) array of log returns.
            
        Returns:
            self (for chaining).
        """
        T, n_assets = returns.shape
        logger.info(f"Fitting HAR-DRD on {T} observations, {n_assets} assets.")
        
        # Compute unconditional correlation (R_bar) safely
        self.R_bar = self._compute_realized_corr(returns)
        
        # Determine if we have enough historical data to run rolling OLS
        H = self.short_win
        min_required = self.long_win + H + 10  # Need at least 10 samples
        
        if T < min_required:
            logger.info(f"Data length (T={T}) too short for rolling OLS. Using robust fallback weights.")
            self._fitted = True
            return self

        try:
            # Prepare vectors for global OLS on correlation
            Y, X_s, X_m, X_l = [], [], [], []
            step = H // 2  # Step size to avoid overlapping bias
            
            for t in range(self.long_win, T - H, step):
                # Target correlation matrix (next H steps)
                R_target = self._compute_realized_corr(returns[t : t + H])
                
                # HAR Historical Components
                R_short = self._compute_realized_corr(returns[t - self.short_win : t])
                R_med = self._compute_realized_corr(returns[t - self.med_win : t])
                R_long = self._compute_realized_corr(returns[t - self.long_win : t])
                
                # Extract upper triangle off-diagonal elements (pooling all asset pairs)
                idx = np.triu_indices(n_assets, k=1)
                if len(idx[0]) == 0:
                    continue  # Single asset edge case
                
                Y.extend(R_target[idx])
                X_s.extend(R_short[idx])
                X_m.extend(R_med[idx])
                X_l.extend(R_long[idx])
            
            if len(Y) > 0:
                Y_arr = np.array(Y)
                X_arr = np.column_stack((X_s, X_m, X_l))
                
                # Fit Non-Negative Least Squares (NNLS) to ensure valid weights
                res, _ = nnls(X_arr, Y_arr)
                
                # Normalize bounds to prevent explosive correlation matrices
                total = np.sum(res)
                if total > 0.999:
                    res = res / total * 0.999
                    
                self.w_s, self.w_m, self.w_l = float(res[0]), float(res[1]), float(res[2])
                self.w_bar = float(max(0.0, 1.0 - np.sum(res)))
                
                logger.info(
                    f"HAR fitted: w_s={self.w_s:.3f}, w_m={self.w_m:.3f}, "
                    f"w_l={self.w_l:.3f}, w_bar={self.w_bar:.3f}"
                )
            
        except Exception as e:
            logger.warning(f"HAR OLS fitting failed ({str(e)}). Using fallback weights.")
            self.w_s, self.w_m, self.w_l, self.w_bar = 0.6, 0.3, 0.1, 0.0

        self._fitted = True
        return self

    @staticmethod
    def _compute_realized_corr(returns: np.ndarray) -> np.ndarray:
        """Robustly compute realized correlation matrix from a return window."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            R = np.corrcoef(returns, rowvar=False)
            
        if R.ndim == 0:
            R = np.array([[1.0]])
            
        # Clean NaNs caused by 0-variance assets (sparse data)
        R = np.nan_to_num(R, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Ensure strict symmetry and unit diagonal
        R = (R + R.T) / 2.0
        np.fill_diagonal(R, 1.0)
        return R

    # ------------------------------------------------------------------
    # Stage 2 – Public API for Prediction
    # ------------------------------------------------------------------

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Predict correlation matrices from input return windows.

        Matches ``DCCGARCHBaseline.predict()`` signature.

        Args:
            x: Input tensor (batch, window, n_assets) of log returns.

        Returns:
            Predicted correlation matrices (batch, n_assets, n_assets).
        """
        original_device = x.device
        x_np = x.cpu().numpy() if x.is_cuda else x.numpy()
        batch_size, window, n_assets = x_np.shape

        if not self._fitted or self.R_bar is None or self.R_bar.shape[0] != n_assets:
            self.R_bar = np.eye(n_assets)

        preds = []
        for i in range(batch_size):
            returns = x_np[i]  # (window, n_assets)
            
            # Extract components safely (if window < long_win, it caps gracefully)
            s_idx = max(0, window - self.short_win)
            R_s = self._compute_realized_corr(returns[s_idx:])
            
            m_idx = max(0, window - self.med_win)
            R_m = self._compute_realized_corr(returns[m_idx:])
            
            l_idx = max(0, window - self.long_win)
            R_l = self._compute_realized_corr(returns[l_idx:])
            
            # HAR scalar combination equation
            R_pred = (self.w_bar * self.R_bar +
                      self.w_s * R_s + 
                      self.w_m * R_m + 
                      self.w_l * R_l)
            
            # Ensure boundaries are strictly respected
            R_pred = np.clip(R_pred, -0.9999, 0.9999)
            R_pred = (R_pred + R_pred.T) / 2.0
            np.fill_diagonal(R_pred, 1.0)
            
            preds.append(R_pred)

        preds = np.array(preds, dtype=np.float32)
        return torch.tensor(preds).to(original_device)

    def __repr__(self) -> str:
        status = "fitted" if self._fitted else "not fitted"
        return (
            f"HARDRDBaseline(w_s={self.w_s:.2f}, w_m={self.w_m:.2f}, "
            f"w_l={self.w_l:.2f}, short={self.short_win}, med={self.med_win}, "
            f"long={self.long_win}, {status})"
        )