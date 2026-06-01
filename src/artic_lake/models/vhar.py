import numpy as np
import torch
from scipy.optimize import nnls
from typing import Optional
import warnings
import logging

logger = logging.getLogger(__name__)


def _realized_quarticity(returns: np.ndarray) -> np.ndarray:
    """Compute N×N realized cross-quarticity matrix.

    RQ[i,j] = mean(r[:,i]**2 * r[:,j]**2).  Floored at 1e-12 to avoid
    division-by-zero when used as a denominator.
    """
    r2 = returns ** 2
    return np.maximum((r2.T @ r2) / max(len(returns), 1), 1e-12)


# ==========================================
# 4. VHAR (Vector HAR) Baseline - Structurally Corrected
# ==========================================
class VHARBaseline:
    """Vector Heterogeneous Autoregressive model (Drop-in Replacement).
    
    Mathematically corrected version:
    - Predicts Variance and Correlation separately.
    - Uses Log-Variance and Fisher Z-transform for structural validity.
    - Maintains exact same public API and sliding window feature logic.
    """
    
    def __init__(self, short_win: int = 128, med_win: int = 512, long_win: int = 1024):
        self.short_win = short_win
        self.med_win = med_win
        self.long_win = long_win
        
        # Storing weights: [intercept, w_s, w_m, w_l]
        self.vol_weights: Optional[np.ndarray] = None   # shape: (N, 4)
        self.corr_weights: Optional[np.ndarray] = None  # shape: (N, N, 4)
        
        self._fitted: bool = False
        self.output_type = "covariance"

    def _get_vol_and_corr(self, returns: np.ndarray):
        """Extracts Variance and Correlation from a window of returns."""
        # Variance
        v = np.var(returns, axis=0, ddof=1)
        v = np.maximum(v, 1e-12) # Prevent log(0)
        
        # Correlation
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            R = np.corrcoef(returns, rowvar=False)
        R = np.nan_to_num(R, nan=0.0)
        np.fill_diagonal(R, 1.0)
        
        return v, R

    def _fisher_z_transform(self, R: np.ndarray) -> np.ndarray:
        R_clipped = np.clip(R, -0.999, 0.999)
        return np.arctanh(R_clipped)
        
    def _inverse_fisher_z(self, Z: np.ndarray) -> np.ndarray:
        return np.tanh(Z)

    def _fit_regression(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Fits OLS with intercept, fallback to NNLS if slopes are heavily negative."""
        try:
            w, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
            if np.all(w[1:] >= -0.05):
                return w
            # Fallback to NNLS (note: NNLS forces intercept >= 0 too, which is a compromise)
            w_nnls, _ = nnls(X, y)
            return w_nnls
        except Exception:
            return np.array([0.0, 0.6, 0.3, 0.1])

    def fit(self, returns: np.ndarray) -> "VHARBaseline":
        T, N = returns.shape
        logger.info(f"Fitting Corrected VHAR on {T} obs, {N} assets.")
        
        H = self.short_win
        if T < self.long_win + H + 10:
            logger.warning("Data too short for VHAR fitting. Using default weights.")
            self.vol_weights = np.tile([0.0, 0.6, 0.3, 0.1], (N, 1))
            self.corr_weights = np.tile([0.0, 0.6, 0.3, 0.1], (N, N, 1))
            self._fitted = True
            return self

        # Collect rolling histories
        targets_v, targets_z = [], []
        X_v_s, X_v_m, X_v_l = [], [], []
        X_z_s, X_z_m, X_z_l = [], [], []
        
        step = H // 2
        for t in range(self.long_win, T - H, step):
            # Targets (Next short_win horizon)
            v_t, r_t = self._get_vol_and_corr(returns[t : t + H])
            targets_v.append(np.log(v_t))
            targets_z.append(self._fisher_z_transform(r_t))
            
            # Features (Lags)
            v_s, r_s = self._get_vol_and_corr(returns[t - self.short_win : t])
            v_m, r_m = self._get_vol_and_corr(returns[t - self.med_win : t])
            v_l, r_l = self._get_vol_and_corr(returns[t - self.long_win : t])
            
            X_v_s.append(np.log(v_s)); X_v_m.append(np.log(v_m)); X_v_l.append(np.log(v_l))
            X_z_s.append(self._fisher_z_transform(r_s))
            X_z_m.append(self._fisher_z_transform(r_m))
            X_z_l.append(self._fisher_z_transform(r_l))

        # Convert to arrays
        T_samples = len(targets_v)
        ones = np.ones((T_samples, 1))
        targets_v = np.array(targets_v); targets_z = np.array(targets_z)
        X_v_s = np.array(X_v_s); X_v_m = np.array(X_v_m); X_v_l = np.array(X_v_l)
        X_z_s = np.array(X_z_s); X_z_m = np.array(X_z_m); X_z_l = np.array(X_z_l)
        
        # Fit Volatility (1D per asset)
        self.vol_weights = np.zeros((N, 4))
        for i in range(N):
            X_vol = np.column_stack((ones, X_v_s[:, i], X_v_m[:, i], X_v_l[:, i]))
            self.vol_weights[i] = self._fit_regression(X_vol, targets_v[:, i])

        # Fit Correlation (Pair-wise)
        self.corr_weights = np.zeros((N, N, 4))
        for i in range(N):
            for j in range(i + 1, N):
                X_corr = np.column_stack((ones, X_z_s[:, i, j], X_z_m[:, i, j], X_z_l[:, i, j]))
                w = self._fit_regression(X_corr, targets_z[:, i, j])
                self.corr_weights[i, j] = w
                self.corr_weights[j, i] = w

        logger.info("VHAR mathematically corrected OLS fitting complete.")
        self._fitted = True
        return self

    @staticmethod
    def _project_to_valid_corr(R: np.ndarray, eps: float = 1e-8) -> np.ndarray:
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

        if not self._fitted or self.vol_weights is None:
            self.vol_weights = np.tile([0.0, 0.6, 0.3, 0.1], (n_assets, 1))
            self.corr_weights = np.tile([0.0, 0.6, 0.3, 0.1], (n_assets, n_assets, 1))

        preds = []
        for i in range(batch_size):
            ret = x_np[i]

            # Extract lag features from the end of the input window
            s_idx = max(0, window - self.short_win)
            v_s, r_s = self._get_vol_and_corr(ret[s_idx:])

            m_idx = max(0, window - self.med_win)
            v_m, r_m = self._get_vol_and_corr(ret[m_idx:])

            l_idx = max(0, window - self.long_win)
            v_l, r_l = self._get_vol_and_corr(ret[l_idx:])

            # Transform features
            log_v_s = np.log(v_s); log_v_m = np.log(v_m); log_v_l = np.log(v_l)
            z_s = self._fisher_z_transform(r_s)
            z_m = self._fisher_z_transform(r_m)
            z_l = self._fisher_z_transform(r_l)

            # Predict Tomorrow's Log-Variance
            pred_log_v = np.zeros(n_assets)
            for j in range(n_assets):
                feat = np.array([1.0, log_v_s[j], log_v_m[j], log_v_l[j]])
                pred_log_v[j] = np.dot(self.vol_weights[j], feat)

            # Predict Tomorrow's Fisher-Z Correlation
            pred_z_corr = np.zeros((n_assets, n_assets))
            for j in range(n_assets):
                for k in range(j + 1, n_assets):
                    feat = np.array([1.0, z_s[j, k], z_m[j, k], z_l[j, k]])
                    val = np.dot(self.corr_weights[j, k], feat)
                    pred_z_corr[j, k] = val
                    pred_z_corr[k, j] = val

            # Inverse transforms
            pred_v = np.exp(pred_log_v)
            pred_R = self._inverse_fisher_z(pred_z_corr)
            np.fill_diagonal(pred_R, 1.0)
            
            # Project to valid PSD correlation
            R_pred_psd = self._project_to_valid_corr(pred_R)

            # Assemble Covariance Matrix (D * R * D)
            # D is Standard Deviation, which is sqrt(Variance)
            D = np.diag(np.sqrt(pred_v))
            preds.append(D @ R_pred_psd @ D)

        return torch.from_numpy(np.array(preds, dtype=np.float32))


# ==========================================
# VHARQ Baseline (Bollerslev et al. 2018)
# ==========================================
class VHARQBaseline(VHARBaseline):
    """VHAR with element-wise realized quarticity adjustment (HARQ extension).

    Adds a 5th feature to the per-pair correlation regression:
        z_s / sqrt(RQ_s[i,j])
    where RQ_s[i,j] is the short-window cross-quarticity.  A negative
    fitted coefficient (w_q < 0) down-weights the short-term component
    when estimation noise (quarticity) is large.
    """

    def __init__(self, short_win: int = 128, med_win: int = 512, long_win: int = 1024):
        super().__init__(short_win=short_win, med_win=med_win, long_win=long_win)
        # corr_weights will be (N, N, 5) instead of (N, N, 4)

    def fit(self, returns: np.ndarray) -> "VHARQBaseline":
        T, N = returns.shape
        logger.info(f"Fitting VHARQ on {T} obs, {N} assets.")

        H = self.short_win
        if T < self.long_win + H + 10:
            logger.warning("Data too short for VHARQ fitting. Using default weights.")
            self.vol_weights = np.tile([0.0, 0.6, 0.3, 0.1], (N, 1))
            self.corr_weights = np.zeros((N, N, 5))
            self.corr_weights[:, :, :4] = np.tile([0.0, 0.6, 0.3, 0.1], (N, N, 1))
            self._fitted = True
            return self

        targets_v, targets_z = [], []
        X_v_s, X_v_m, X_v_l = [], [], []
        X_z_s, X_z_m, X_z_l, X_z_q = [], [], [], []

        step = H // 2
        for t in range(self.long_win, T - H, step):
            v_t, r_t = self._get_vol_and_corr(returns[t: t + H])
            targets_v.append(np.log(v_t))
            targets_z.append(self._fisher_z_transform(r_t))

            v_s, r_s = self._get_vol_and_corr(returns[t - self.short_win: t])
            v_m, r_m = self._get_vol_and_corr(returns[t - self.med_win: t])
            v_l, r_l = self._get_vol_and_corr(returns[t - self.long_win: t])

            X_v_s.append(np.log(v_s)); X_v_m.append(np.log(v_m)); X_v_l.append(np.log(v_l))
            z_s_mat = self._fisher_z_transform(r_s)
            X_z_s.append(z_s_mat)
            X_z_m.append(self._fisher_z_transform(r_m))
            X_z_l.append(self._fisher_z_transform(r_l))

            rq_s = _realized_quarticity(returns[t - self.short_win: t])
            q_adj = np.clip(z_s_mat / np.sqrt(rq_s), -10.0, 10.0)
            X_z_q.append(q_adj)

        T_s = len(targets_v)
        ones = np.ones((T_s, 1))
        targets_v = np.array(targets_v); targets_z = np.array(targets_z)
        X_v_s = np.array(X_v_s); X_v_m = np.array(X_v_m); X_v_l = np.array(X_v_l)
        X_z_s = np.array(X_z_s); X_z_m = np.array(X_z_m)
        X_z_l = np.array(X_z_l); X_z_q = np.array(X_z_q)

        # Fit volatility (same as parent — no quarticity term for variance here)
        self.vol_weights = np.zeros((N, 4))
        for i in range(N):
            X_vol = np.column_stack((ones, X_v_s[:, i], X_v_m[:, i], X_v_l[:, i]))
            self.vol_weights[i] = self._fit_regression(X_vol, targets_v[:, i])

        # Fit correlation with extra quarticity feature (5 weights per pair)
        self.corr_weights = np.zeros((N, N, 5))
        for i in range(N):
            for j in range(i + 1, N):
                X_corr = np.column_stack((
                    ones,
                    X_z_s[:, i, j],
                    X_z_m[:, i, j],
                    X_z_l[:, i, j],
                    X_z_q[:, i, j],
                ))
                try:
                    w, _, _, _ = np.linalg.lstsq(X_corr, targets_z[:, i, j], rcond=None)
                except np.linalg.LinAlgError:
                    w = np.array([0.0, 0.6, 0.3, 0.1, 0.0])
                self.corr_weights[i, j] = w
                self.corr_weights[j, i] = w

        logger.info("VHARQ fitting complete.")
        self._fitted = True
        return self

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        x_np = x.cpu().numpy() if x.is_cuda else x.numpy()
        if x_np.ndim == 4:
            x_np = x_np[..., 0]
        batch_size, window, n_assets = x_np.shape

        if not self._fitted or self.corr_weights is None or self.corr_weights.shape[2] != 5:
            self.vol_weights = np.tile([0.0, 0.6, 0.3, 0.1], (n_assets, 1))
            self.corr_weights = np.zeros((n_assets, n_assets, 5))
            self.corr_weights[:, :, :4] = np.tile([0.0, 0.6, 0.3, 0.1], (n_assets, n_assets, 1))

        preds = []
        for i in range(batch_size):
            ret = x_np[i]

            s_idx = max(0, window - self.short_win)
            v_s, r_s = self._get_vol_and_corr(ret[s_idx:])
            m_idx = max(0, window - self.med_win)
            v_m, r_m = self._get_vol_and_corr(ret[m_idx:])
            l_idx = max(0, window - self.long_win)
            v_l, r_l = self._get_vol_and_corr(ret[l_idx:])

            log_v_s = np.log(v_s); log_v_m = np.log(v_m); log_v_l = np.log(v_l)
            z_s = self._fisher_z_transform(r_s)
            z_m = self._fisher_z_transform(r_m)
            z_l = self._fisher_z_transform(r_l)
            rq_s = _realized_quarticity(ret[s_idx:])
            z_q = np.clip(z_s / np.sqrt(rq_s), -10.0, 10.0)

            pred_log_v = np.zeros(n_assets)
            for j in range(n_assets):
                feat = np.array([1.0, log_v_s[j], log_v_m[j], log_v_l[j]])
                pred_log_v[j] = np.dot(self.vol_weights[j], feat)

            pred_z_corr = np.zeros((n_assets, n_assets))
            for j in range(n_assets):
                for k in range(j + 1, n_assets):
                    feat = np.array([1.0, z_s[j, k], z_m[j, k], z_l[j, k], z_q[j, k]])
                    val = np.dot(self.corr_weights[j, k], feat)
                    pred_z_corr[j, k] = val
                    pred_z_corr[k, j] = val

            pred_v = np.exp(pred_log_v)
            pred_R = self._inverse_fisher_z(pred_z_corr)
            np.fill_diagonal(pred_R, 1.0)
            R_pred_psd = self._project_to_valid_corr(pred_R)
            D = np.diag(np.sqrt(pred_v))
            preds.append(D @ R_pred_psd @ D)

        return torch.from_numpy(np.array(preds, dtype=np.float32))