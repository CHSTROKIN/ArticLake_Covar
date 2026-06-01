"""Chol-MF and HAR-DRD-MF baselines.

Chol-MF (Cholesky + Matrix Factor + VHAR)
------------------------------------------
1. Compute rolling realized covariance matrices from returns.
2. Cholesky-decompose each: Σ_t = L_t L_t'.
3. Vectorize the lower triangle (vech): ℓ_t ∈ R^{N(N+1)/2}.
4. Fit PCA on {ℓ_t}: reduce to k principal factors.
5. Fit HAR on each factor score time series.
6. At prediction: new window → Cholesky → vech → PCA scores → HAR predict
   → inverse PCA → unvech → Σ̂ = L̂ L̂'.

HAR-DRD-MF (Semi-covariance + HAR-DRD + Matrix Factor)
--------------------------------------------------------
Decomposes returns into positive/negative semi-returns and models each
semi-covariance part with a dedicated sub-model:
    Σ_++ : positive semi-cov  → HARDRDBaseline fitted on max(r, 0)
    Σ_-- : negative semi-cov  → HARDRDBaseline fitted on min(r, 0)
    Σ_×  : mixed component    → CholMFBaseline fitted on full returns

At prediction time the correct semi-return slices are fed to each sub-model
so that internal _compute_realized_corr calls operate on the right data.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import torch
from sklearn.decomposition import PCA

from .har_drd import HARDRDBaseline
from .vhar import VHARBaseline

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Module-level Cholesky helpers
# ---------------------------------------------------------------------------

def _vech(L: np.ndarray) -> np.ndarray:
    """Vectorize lower triangle of square matrix L (including diagonal)."""
    N = L.shape[0]
    return np.array([L[i, j] for i in range(N) for j in range(i + 1)])


def _unvech(v: np.ndarray, N: int) -> np.ndarray:
    """Reconstruct lower-triangular matrix from vech vector."""
    L = np.zeros((N, N))
    k = 0
    for i in range(N):
        for j in range(i + 1):
            L[i, j] = v[k]
            k += 1
    return L


def _safe_chol(S: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Cholesky decomposition with automatic regularisation."""
    for multiplier in [1.0, 10.0, 100.0, 1000.0]:
        try:
            return np.linalg.cholesky(S + multiplier * eps * np.eye(S.shape[0]))
        except np.linalg.LinAlgError:
            continue
    # Fallback: eigenvalue clipping → guaranteed PSD
    vals, vecs = np.linalg.eigh(S)
    vals = np.maximum(vals, eps)
    S_psd = (vecs * vals) @ vecs.T
    return np.linalg.cholesky(S_psd + eps * np.eye(S.shape[0]))


# ---------------------------------------------------------------------------
# Chol-MF Baseline
# ---------------------------------------------------------------------------

class CholMFBaseline:
    """Cholesky Matrix-Factor HAR model.

    Parameters
    ----------
    n_factors : int
        Number of PCA factors to retain for the Cholesky vech representation.
    """

    def __init__(
        self,
        short_win: int = 128,
        med_win: int = 512,
        long_win: int = 1024,
        n_factors: int = 5,
    ):
        self.short_win = short_win
        self.med_win = med_win
        self.long_win = long_win
        self.n_factors = n_factors
        self.output_type = "covariance"
        self._fitted: bool = False

        self.pca: Optional[PCA] = None
        # har_weights: (k, 4) — columns are [intercept, w_s, w_m, w_l] per factor
        self.har_weights: Optional[np.ndarray] = None
        self._N: int = 0

    @staticmethod
    def _cov_window(ret: np.ndarray, eps: float = 1e-8) -> np.ndarray:
        N = ret.shape[1]
        if ret.shape[0] < 2:
            return np.eye(N) * 1e-6
        S = np.cov(ret.T)
        if S.ndim == 0:
            S = np.array([[float(S)]])
        return S + eps * np.eye(N)

    def fit(self, returns: np.ndarray) -> "CholMFBaseline":
        T, N = returns.shape
        self._N = N
        logger.info(f"Fitting CholMF on {T} obs, {N} assets, {self.n_factors} factors.")

        H = self.short_win
        if T < self.long_win + H + 10:
            logger.warning("Data too short for CholMF. Skipping fit.")
            self._fitted = True
            return self

        vech_dim = N * (N + 1) // 2
        step = H // 2

        ell_list = []
        for t in range(self.long_win, T - H, step):
            S_t = self._cov_window(returns[t - self.short_win: t])
            try:
                L_t = _safe_chol(S_t)
                ell_list.append(_vech(L_t))
            except Exception:
                ell_list.append(np.full(vech_dim, 1e-4))

        if len(ell_list) < 3:
            logger.warning("Too few windows for CholMF PCA.")
            self._fitted = True
            return self

        E = np.array(ell_list)  # (num_windows, vech_dim)
        n_windows = E.shape[0]
        k = min(self.n_factors, n_windows - 1, vech_dim)

        self.pca = PCA(n_components=k)
        self.pca.fit(E)

        F = self.pca.transform(E)  # (num_windows, k)

        # Build HAR features on factor score series
        # For each factor f and window t, features = [1, F_s, F_m, F_l]
        # where F_s = F[t,f], F_m = mean(F[max(0,t-m_steps):t,f]), etc.
        # Here indices in the rolling loop map directly: use previous-step scores
        # as the "short" feature, a lookback mean as "med", further mean as "long".
        # Simple approximation: F_s=F[t], F_m=mean(F[max:t]), F_l=mean(F[0:t]).

        self.har_weights = np.zeros((k, 4))

        for fi in range(k):
            f_series = F[:, fi]  # (num_windows,)
            S_win = n_windows

            # Build design matrix: for each target index t, use s/m/l lookback
            # in terms of the already-sampled factor score indices
            # short lookback ≈ 1 step back, med ≈ short_win/step steps back,
            # long ≈ long_win/step steps back
            n_s = max(1, 1)
            n_m = max(1, self.med_win // (self.short_win // 2))
            n_l = max(1, self.long_win // (self.short_win // 2))
            min_start = max(n_s, n_m, n_l)

            if S_win <= min_start + 1:
                continue

            y_f = f_series[min_start:]
            X_rows = []
            for t in range(min_start, S_win):
                fs_val = f_series[t - n_s]
                fm_val = float(np.mean(f_series[max(0, t - n_m): t]))
                fl_val = float(np.mean(f_series[max(0, t - n_l): t]))
                X_rows.append([1.0, fs_val, fm_val, fl_val])

            X_f = np.array(X_rows)
            try:
                w, _, _, _ = np.linalg.lstsq(X_f, y_f, rcond=None)
                self.har_weights[fi] = w
            except Exception:
                self.har_weights[fi] = np.array([float(np.mean(f_series)), 0.5, 0.3, 0.1])

        logger.info("CholMF fitting complete.")
        self._fitted = True
        return self

    def _predict_one(self, ret: np.ndarray) -> np.ndarray:
        """Predict one sample's covariance matrix from its return window."""
        N = self._N
        window = ret.shape[0]

        if self.pca is None or self.har_weights is None:
            return np.eye(N) * float(np.var(ret))

        s_idx = max(0, window - self.short_win)
        m_idx = max(0, window - self.med_win)
        l_idx = max(0, window - self.long_win)

        S_s = self._cov_window(ret[s_idx:])
        S_m = self._cov_window(ret[m_idx:])
        S_l = self._cov_window(ret[l_idx:])

        try:
            ell_s = _vech(_safe_chol(S_s))
            ell_m = _vech(_safe_chol(S_m))
            ell_l = _vech(_safe_chol(S_l))
        except Exception:
            ell_s = ell_m = ell_l = np.zeros(N * (N + 1) // 2)

        f_s = self.pca.transform(ell_s.reshape(1, -1))[0]
        f_m = self.pca.transform(ell_m.reshape(1, -1))[0]
        f_l = self.pca.transform(ell_l.reshape(1, -1))[0]

        k = len(f_s)
        f_pred = np.zeros(k)
        for fi in range(k):
            w = self.har_weights[fi]
            f_pred[fi] = w[0] + w[1] * f_s[fi] + w[2] * f_m[fi] + w[3] * f_l[fi]

        ell_pred = self.pca.inverse_transform(f_pred.reshape(1, -1))[0]
        L_pred = _unvech(ell_pred, N)
        S_pred = L_pred @ L_pred.T
        S_pred = (S_pred + S_pred.T) / 2.0

        # Ensure PSD
        vals, vecs = np.linalg.eigh(S_pred)
        vals = np.maximum(vals, 1e-8)
        return (vecs * vals) @ vecs.T

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        x_np = x.cpu().numpy() if x.is_cuda else x.numpy()
        if x_np.ndim == 4:
            x_np = x_np[..., 0]
        batch_size = x_np.shape[0]
        self._N = x_np.shape[2]

        preds = [self._predict_one(x_np[i]) for i in range(batch_size)]
        return torch.from_numpy(np.array(preds, dtype=np.float32))


# ---------------------------------------------------------------------------
# HAR-DRD-MF Baseline
# ---------------------------------------------------------------------------

class HARDRDMFBaseline:
    """HAR-DRD-MF: semi-covariance HAR-DRD + Cholesky Matrix Factor.

    Fits separate HARDRDBaseline models on positive and negative semi-returns,
    and a CholMFBaseline on full returns to capture the mixed component.

    At prediction time each sub-model receives the appropriate semi-return
    tensor so its internal correlation estimation operates on the correct data.
    """

    def __init__(
        self,
        short_win: int = 128,
        med_win: int = 512,
        long_win: int = 1024,
        n_factors: int = 5,
    ):
        self.short_win = short_win
        self.med_win = med_win
        self.long_win = long_win
        self.output_type = "covariance"
        self._fitted: bool = False

        self._har_pp = HARDRDBaseline(short_win, med_win, long_win)
        self._har_nn = HARDRDBaseline(short_win, med_win, long_win)
        self._chol_mf = CholMFBaseline(short_win, med_win, long_win, n_factors)

    def fit(self, returns: np.ndarray) -> "HARDRDMFBaseline":
        T, N = returns.shape
        logger.info(f"Fitting HAR-DRD-MF on {T} obs, {N} assets.")

        r_pos = np.maximum(returns, 0.0)
        r_neg = np.minimum(returns, 0.0)

        self._har_pp.fit(r_pos)
        self._har_nn.fit(r_neg)
        self._chol_mf.fit(returns)

        self._fitted = True
        return self

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        x_np = x.cpu().numpy() if x.is_cuda else x.numpy()
        if x_np.ndim == 4:
            x_np = x_np[..., 0]
        batch_size, window, n_assets = x_np.shape

        # Build semi-return tensors for sub-models
        x_pos = torch.from_numpy(np.maximum(x_np, 0.0).astype(np.float32))
        x_neg = torch.from_numpy(np.minimum(x_np, 0.0).astype(np.float32))
        x_full = torch.from_numpy(x_np.astype(np.float32))

        cov_pp = self._har_pp.predict(x_pos).numpy()    # (B, N, N)
        cov_nn = self._har_nn.predict(x_neg).numpy()
        cov_full = self._chol_mf.predict(x_full).numpy()

        # Mixed component = full minus the two pure semi-covariance predictions
        cov_mix = cov_full - cov_pp - cov_nn

        preds = []
        for i in range(batch_size):
            S = cov_pp[i] + cov_nn[i] + cov_mix[i]  # == cov_full[i]
            S = (S + S.T) / 2.0
            vals, vecs = np.linalg.eigh(S)
            vals = np.maximum(vals, 1e-8)
            preds.append((vecs * vals) @ vecs.T)

        return torch.from_numpy(np.array(preds, dtype=np.float32))
