import numpy as np
import torch
import warnings
from sklearn.covariance import LedoitWolf
from typing import Optional
import logging

logger = logging.getLogger(__name__)

# ==========================================
# Helper: safely convert to correlation matrix
# ==========================================
def cov_to_corr(cov_mat: np.ndarray) -> np.ndarray:
    """Safely convert a covariance matrix to a correlation matrix."""
    cov_mat = np.asarray(cov_mat).copy()
    diag = np.diag(cov_mat).copy()
    # Prevent division by zero
    diag[diag < 1e-12] = 1e-12
    inv_std = 1.0 / np.sqrt(diag)
    D_inv = np.diag(inv_std)

    corr = D_inv @ cov_mat @ D_inv
    # Enforce bounds and symmetry
    corr = np.clip(corr, -0.9999, 0.9999).copy()
    corr = (corr + corr.T) / 2.0
    np.fill_diagonal(corr, 1.0)
    # Handle pure zeros/NaNs from sparse data
    corr = np.nan_to_num(corr, nan=0.0)
    np.fill_diagonal(corr, 1.0)
    return corr

# ==========================================
# 1. MLE (Maximum-Likelihood) Baseline
# ==========================================
class MLEBaseline:
    """Sample Correlation Matrix (Maximum-Likelihood Estimator)."""
    
    def fit(self, returns: np.ndarray) -> "MLEBaseline":
        return self  # No global parameters to fit

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        x_np = x.cpu().numpy() if x.is_cuda else x.numpy()
        batch_size, window, n_assets = x_np.shape
        preds = []

        for i in range(batch_size):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                R = np.corrcoef(x_np[i], rowvar=False)

            if R.ndim == 0:
                R = np.array([[1.0]])

            R = np.nan_to_num(R, nan=0.0)
            R = (R + R.T) / 2.0
            np.fill_diagonal(R, 1.0)
            preds.append(R)

        return torch.from_numpy(np.array(preds, dtype=np.float32))

# ==========================================
# 2. LS (Linear Shrinkage) Baseline
# ==========================================
class LSBaseline:
    """Ledoit-Wolf Linear Shrinkage Estimator."""
    
    def __init__(self):
        self.lw = LedoitWolf()

    def fit(self, returns: np.ndarray) -> "LSBaseline":
        return self  # LW is adaptive per window

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        x_np = x.cpu().numpy() if x.is_cuda else x.numpy()
        batch_size, window, n_assets = x_np.shape
        preds = []

        for i in range(batch_size):
            ret = x_np[i]
            if np.all(np.var(ret, axis=0) < 1e-12):
                R = np.eye(n_assets)
            else:
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        cov = self.lw.fit(ret).covariance_
                    R = cov_to_corr(cov)
                except Exception:
                    R = np.eye(n_assets)
            preds.append(R)

        return torch.from_numpy(np.array(preds, dtype=np.float32))

# ==========================================
# 3. QIS (Quadratic-Inverse Shrinkage) Proxy
# ==========================================
class QISBaseline:
    """Non-linear Shrinkage Estimator (RMT Eigenvalue Clipping/Filtering proxy).
    
    Approximates the Ledoit-Wolf Non-linear shrinkage by filtering noise 
    eigenvalues below the Marchenko-Pastur upper bound.
    """
    
    def fit(self, returns: np.ndarray) -> "QISBaseline":
        return self

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        x_np = x.cpu().numpy() if x.is_cuda else x.numpy()
        batch_size, T, N = x_np.shape
        preds = []

        q = N / float(T) if T > 0 else 0

        for i in range(batch_size):
            ret = x_np[i]
            if np.all(np.var(ret, axis=0) < 1e-12):
                preds.append(np.eye(N))
                continue

            cov = np.cov(ret, rowvar=False)
            if cov.ndim == 0:
                preds.append(np.array([[1.0]]))
                continue

            evals, evecs = np.linalg.eigh(cov)

            sigma2 = np.mean(evals)
            lambda_plus = sigma2 * (1 + np.sqrt(q))**2

            evals_shrunk = evals.copy()
            noise_idx = evals < lambda_plus
            if np.any(noise_idx):
                evals_shrunk[noise_idx] = np.mean(evals[noise_idx])

            cov_shrunk = evecs @ np.diag(evals_shrunk) @ evecs.T
            R = cov_to_corr(cov_shrunk)
            preds.append(R)

        return torch.from_numpy(np.array(preds, dtype=np.float32))