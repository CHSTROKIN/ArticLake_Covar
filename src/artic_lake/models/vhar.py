import numpy as np
import torch
from scipy.optimize import nnls
from typing import Optional
import warnings
import logging

logger = logging.getLogger(__name__)
# ==========================================
# 4. VHAR (Vector HAR) Baseline
# ==========================================
class VHARBaseline:
    """Vector Heterogeneous Autoregressive model.
    
    Unlike standard HAR which uses global scalars, VHAR learns an individual
    (short, med, long) weight triplet for EVERY asset pair matrix element.
    """
    
    def __init__(self, short_win: int = 128, med_win: int = 512, long_win: int = 1024):
        self.short_win = short_win
        self.med_win = med_win
        self.long_win = long_win
        
        # Matrix weights of shape (N, N)
        self.W_s: Optional[np.ndarray] = None
        self.W_m: Optional[np.ndarray] = None
        self.W_l: Optional[np.ndarray] = None
        self.W_bar: Optional[np.ndarray] = None
        self.R_bar: Optional[np.ndarray] = None
        self._fitted: bool = False
        self.output_type = "covariance"

    def _get_corr(self, returns: np.ndarray) -> np.ndarray:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            R = np.corrcoef(returns, rowvar=False)
        R = np.nan_to_num(R, nan=0.0)
        np.fill_diagonal(R, 1.0)
        return R

    def fit(self, returns: np.ndarray) -> "VHARBaseline":
        T, N = returns.shape
        logger.info(f"Fitting VHAR on {T} obs, {N} assets. This fits OLS per pair.")
        
        self.R_bar = self._get_corr(returns)
        
        # Initialize weight matrices
        self.W_s = np.full((N, N), 0.6)
        self.W_m = np.full((N, N), 0.3)
        self.W_l = np.full((N, N), 0.1)
        self.W_bar = np.zeros((N, N))
        
        H = self.short_win
        if T < self.long_win + H + 10:
            logger.warning("Data too short for VHAR fitting. Using default weights.")
            self._fitted = True
            return self

        # Collect rolling histories
        targets, X_s, X_m, X_l = [], [], [], []
        step = H // 2
        for t in range(self.long_win, T - H, step):
            targets.append(self._get_corr(returns[t : t + H]))
            X_s.append(self._get_corr(returns[t - self.short_win : t]))
            X_m.append(self._get_corr(returns[t - self.med_win : t]))
            X_l.append(self._get_corr(returns[t - self.long_win : t]))

        targets = np.array(targets) # (samples, N, N)
        X_s = np.array(X_s)
        X_m = np.array(X_m)
        X_l = np.array(X_l)
        
        # Element-wise OLS using Non-Negative Least Squares
        for i in range(N):
            for j in range(i + 1, N):
                # Features for this specific pair
                x_pair = np.column_stack((X_s[:, i, j], X_m[:, i, j], X_l[:, i, j]))
                y_pair = targets[:, i, j]
                
                try:
                    res, _ = nnls(x_pair, y_pair)
                    # Normalize weights
                    tot = np.sum(res)
                    if tot > 0.999:
                        res = res / tot * 0.999
                        
                    w_s, w_m, w_l = res
                    w_bar = max(0.0, 1.0 - (w_s + w_m + w_l))
                    
                    self.W_s[i, j] = self.W_s[j, i] = w_s
                    self.W_m[i, j] = self.W_m[j, i] = w_m
                    self.W_l[i, j] = self.W_l[j, i] = w_l
                    self.W_bar[i, j] = self.W_bar[j, i] = w_bar
                except Exception:
                    pass # Fallback to default initialized values

        # Diagonal elements (self-correlation is always 1.0): pin short weight to 1
        np.fill_diagonal(self.W_s, 1.0)
        np.fill_diagonal(self.W_m, 0.0)
        np.fill_diagonal(self.W_l, 0.0)
        np.fill_diagonal(self.W_bar, 0.0)

        logger.info("VHAR element-wise OLS fitting complete.")
        self._fitted = True
        return self

    @staticmethod
    def _project_to_valid_corr(R: np.ndarray, eps: float = 1e-8) -> np.ndarray:
        """Project an arbitrary symmetric matrix to the nearest valid correlation matrix.

        Uses eigenvalue clipping to ensure PSD, then rescales to unit diagonal.
        """
        R = (R + R.T) / 2.0
        vals, vecs = np.linalg.eigh(R)
        vals = np.maximum(vals, eps)
        R_psd = (vecs * vals) @ vecs.T
        d = np.sqrt(np.diag(R_psd))
        d[d < 1e-12] = 1e-12
        D_inv = np.diag(1.0 / d)
        R_corr = D_inv @ R_psd @ D_inv
        np.fill_diagonal(R_corr, 1.0)
        return R_corr

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        x_np = x.cpu().numpy() if x.is_cuda else x.numpy()
        if x_np.ndim == 4:
            x_np = x_np[..., 0]
        batch_size, window, n_assets = x_np.shape

        if not self._fitted or self.W_s is None or self.W_s.shape[0] != n_assets:
            self.W_s = np.full((n_assets, n_assets), 0.6)
            self.W_m = np.full((n_assets, n_assets), 0.3)
            self.W_l = np.full((n_assets, n_assets), 0.1)
            self.W_bar = np.zeros((n_assets, n_assets))
            self.R_bar = np.eye(n_assets)

        preds = []
        for i in range(batch_size):
            ret = x_np[i]

            s_idx = max(0, window - self.short_win)
            R_s = self._get_corr(ret[s_idx:])

            m_idx = max(0, window - self.med_win)
            R_m = self._get_corr(ret[m_idx:])

            l_idx = max(0, window - self.long_win)
            R_l = self._get_corr(ret[l_idx:])

            R_pred = (self.W_bar * self.R_bar +
                      self.W_s * R_s +
                      self.W_m * R_m +
                      self.W_l * R_l)

            R_pred = np.clip(R_pred, -0.9999, 0.9999)
            R_pred = self._project_to_valid_corr(R_pred)

            std_devs = np.std(ret, axis=0, ddof=1)
            std_devs = np.maximum(std_devs, 1e-8)
            D = np.diag(std_devs)
            preds.append(D @ R_pred @ D)

        return torch.from_numpy(np.array(preds, dtype=np.float32))