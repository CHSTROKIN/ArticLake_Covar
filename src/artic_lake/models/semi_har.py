"""Semi-HAR and Semi-VHAR baselines (Bollerslev et al. 2020).

Decomposes the realized covariance matrix into three semi-covariance components:
    Σ_++ : positive–positive  (both returns positive)
    Σ_-- : negative–negative  (both returns negative)
    Σ_×  : mixed sign         (one positive, one negative; symmetrised)

The prediction model (HAR or VHAR) then uses lagged short/med/long averages
of each component as separate predictors — allowing asymmetric leverage effects
and semi-variance asymmetries to be captured.

Reference:
    Bollerslev, Patton, Quaedvlieg (2020).
    "Multivariate Leverage Effects and Realized Semicovariance GARCH Models."
    Journal of Econometrics.
"""

from __future__ import annotations

import warnings
import logging
from typing import Optional

import numpy as np
import torch

from .vhar import VHARBaseline

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Shared helper
# ---------------------------------------------------------------------------

def _compute_semi_covs(returns: np.ndarray):
    """Compute positive, negative and mixed semi-covariance matrices.

    Returns:
        C_pp  (N,N) — realized cov of positive returns (Σ_++)
        C_nn  (N,N) — realized cov of negative returns (Σ_--)
        C_mix (N,N) — symmetric mixed term (Σ_×), can have negative entries
    """
    r_pos = np.maximum(returns, 0.0)
    r_neg = np.minimum(returns, 0.0)
    T = max(len(returns), 1)
    C_pp = r_pos.T @ r_pos / T
    C_nn = r_neg.T @ r_neg / T
    C_pn = r_pos.T @ r_neg / T
    C_mix = (C_pn + C_pn.T) / 2.0  # symmetric
    return C_pp, C_nn, C_mix


def _semi_corr_triplet(returns: np.ndarray):
    """Return (Corr_pp, Corr_nn, Corr_mix) normalised by full-sample variance.

    Uses diag(np.cov(returns.T)) as denominator so that elements fall in
    a comparable range to ordinary correlations.
    """
    C_pp, C_nn, C_mix = _compute_semi_covs(returns)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        full_var = np.var(returns, axis=0, ddof=1)
    full_var = np.maximum(full_var, 1e-12)
    d_inv = 1.0 / np.sqrt(np.outer(full_var, full_var))

    Sc_pp = C_pp * d_inv
    Sc_nn = C_nn * d_inv
    Sc_mix = C_mix * d_inv
    return Sc_pp, Sc_nn, Sc_mix


# ---------------------------------------------------------------------------
# Semi-HAR Baseline (global weights)
# ---------------------------------------------------------------------------

class SemiHARBaseline:
    """HAR model with semi-covariance decomposition — global scalar weights.

    Fit: pools all upper-triangle pairs across rolling windows, fits a single
    set of 9 weights (3 horizons × 3 semi-components) via OLS.
    """

    def __init__(self, short_win: int = 128, med_win: int = 512, long_win: int = 1024):
        self.short_win = short_win
        self.med_win = med_win
        self.long_win = long_win
        self.output_type = "covariance"
        self._fitted: bool = False

        self.R_bar: Optional[np.ndarray] = None
        self.w_bar: float = 0.0
        # 9 global weights: [pp_s, nn_s, x_s, pp_m, nn_m, x_m, pp_l, nn_l, x_l]
        self._w = np.array([1/9] * 9, dtype=float)

    @staticmethod
    def _project_to_valid_corr(R: np.ndarray, eps: float = 1e-8) -> np.ndarray:
        return VHARBaseline._project_to_valid_corr(R, eps)

    def fit(self, returns: np.ndarray) -> "SemiHARBaseline":
        T, N = returns.shape
        logger.info(f"Fitting Semi-HAR on {T} obs, {N} assets.")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            self.R_bar = np.corrcoef(returns, rowvar=False)
        self.R_bar = np.nan_to_num(self.R_bar, nan=0.0)
        np.fill_diagonal(self.R_bar, 1.0)

        H = self.short_win
        if T < self.long_win + H + 10:
            logger.warning("Data too short for Semi-HAR. Using default weights.")
            self._fitted = True
            return self

        Y_all, X_all = [], []
        idx_upper = np.triu_indices(N, k=1)
        step = H // 2

        for t in range(self.long_win, T - H, step):
            R_target = np.corrcoef(returns[t: t + H], rowvar=False)
            R_target = np.nan_to_num(R_target, nan=0.0)
            np.fill_diagonal(R_target, 1.0)
            y = R_target[idx_upper]

            # Build 9-feature vector per pair
            pp_s, nn_s, x_s = _semi_corr_triplet(returns[t - self.short_win: t])
            pp_m, nn_m, x_m = _semi_corr_triplet(returns[t - self.med_win: t])
            pp_l, nn_l, x_l = _semi_corr_triplet(returns[t - self.long_win: t])

            feat = np.stack([
                pp_s[idx_upper], nn_s[idx_upper], x_s[idx_upper],
                pp_m[idx_upper], nn_m[idx_upper], x_m[idx_upper],
                pp_l[idx_upper], nn_l[idx_upper], x_l[idx_upper],
            ], axis=1)  # (n_pairs, 9)

            Y_all.append(y)
            X_all.append(feat)

        if len(Y_all) == 0:
            self._fitted = True
            return self

        Y_arr = np.concatenate(Y_all)
        X_arr = np.vstack(X_all)

        try:
            w, _, _, _ = np.linalg.lstsq(X_arr, Y_arr, rcond=None)
            self._w = w.astype(float)
            total = float(np.sum(np.maximum(self._w, 0)))
            self.w_bar = max(0.0, 1.0 - total) if total < 1.0 else 0.0
            logger.info(f"Semi-HAR fitted: w={np.round(self._w, 3)}")
        except Exception as e:
            logger.warning(f"Semi-HAR OLS failed ({e}). Using defaults.")

        self._fitted = True
        return self

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        x_np = x.cpu().numpy() if x.is_cuda else x.numpy()
        if x_np.ndim == 4:
            x_np = x_np[..., 0]
        batch_size, window, n_assets = x_np.shape

        if self.R_bar is None or self.R_bar.shape[0] != n_assets:
            self.R_bar = np.eye(n_assets)

        w = self._w  # 9-vector
        preds = []
        for i in range(batch_size):
            ret = x_np[i]

            s_idx = max(0, window - self.short_win)
            pp_s, nn_s, x_s = _semi_corr_triplet(ret[s_idx:])
            m_idx = max(0, window - self.med_win)
            pp_m, nn_m, x_m = _semi_corr_triplet(ret[m_idx:])
            l_idx = max(0, window - self.long_win)
            pp_l, nn_l, x_l = _semi_corr_triplet(ret[l_idx:])

            R_pred = (
                self.w_bar * self.R_bar
                + w[0] * pp_s + w[1] * nn_s + w[2] * x_s
                + w[3] * pp_m + w[4] * nn_m + w[5] * x_m
                + w[6] * pp_l + w[7] * nn_l + w[8] * x_l
            )

            R_pred = np.clip(R_pred, -0.9999, 0.9999)
            R_pred = self._project_to_valid_corr(R_pred)

            std_devs = np.maximum(np.std(ret, axis=0, ddof=1), 1e-8)
            D = np.diag(std_devs)
            preds.append(D @ R_pred @ D)

        return torch.from_numpy(np.array(preds, dtype=np.float32))


# ---------------------------------------------------------------------------
# Semi-VHAR Baseline (per-pair element-wise weights)
# ---------------------------------------------------------------------------

class SemiVHARBaseline:
    """VHAR model with semi-covariance decomposition — per-pair element-wise weights.

    Each (i,j) pair gets its own 9-coefficient OLS fit over the rolling windows.
    Stores 9 weight matrices of shape (N,N).
    """

    def __init__(self, short_win: int = 128, med_win: int = 512, long_win: int = 1024):
        self.short_win = short_win
        self.med_win = med_win
        self.long_win = long_win
        self.output_type = "covariance"
        self._fitted: bool = False

        self.R_bar: Optional[np.ndarray] = None
        self.W_bar: Optional[np.ndarray] = None
        # 9 weight matrices — initialised at fit time
        self._W: Optional[np.ndarray] = None   # shape (N, N, 9)

    @staticmethod
    def _project_to_valid_corr(R: np.ndarray, eps: float = 1e-8) -> np.ndarray:
        return VHARBaseline._project_to_valid_corr(R, eps)

    def fit(self, returns: np.ndarray) -> "SemiVHARBaseline":
        T, N = returns.shape
        logger.info(f"Fitting Semi-VHAR on {T} obs, {N} assets.")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            self.R_bar = np.corrcoef(returns, rowvar=False)
        self.R_bar = np.nan_to_num(self.R_bar, nan=0.0)
        np.fill_diagonal(self.R_bar, 1.0)

        H = self.short_win
        if T < self.long_win + H + 10:
            logger.warning("Data too short for Semi-VHAR. Using default weights.")
            self._W = np.full((N, N, 9), 1.0 / 9.0)
            self.W_bar = np.zeros((N, N))
            self._fitted = True
            return self

        # Collect rolling samples per pair
        # Each sample: 9 features + 1 target
        targets_list = []   # list of (n_pairs,) arrays
        feats_list = []     # list of (n_pairs, 9) arrays

        idx_i, idx_j = np.triu_indices(N, k=1)
        step = H // 2

        for t in range(self.long_win, T - H, step):
            R_target = np.corrcoef(returns[t: t + H], rowvar=False)
            R_target = np.nan_to_num(R_target, nan=0.0)
            np.fill_diagonal(R_target, 1.0)

            pp_s, nn_s, x_s = _semi_corr_triplet(returns[t - self.short_win: t])
            pp_m, nn_m, x_m = _semi_corr_triplet(returns[t - self.med_win: t])
            pp_l, nn_l, x_l = _semi_corr_triplet(returns[t - self.long_win: t])

            feat = np.stack([
                pp_s, nn_s, x_s, pp_m, nn_m, x_m, pp_l, nn_l, x_l
            ], axis=-1)  # (N, N, 9)

            targets_list.append(R_target)  # (N, N)
            feats_list.append(feat)        # (N, N, 9)

        if len(targets_list) == 0:
            self._W = np.full((N, N, 9), 1.0 / 9.0)
            self.W_bar = np.zeros((N, N))
            self._fitted = True
            return self

        targets_arr = np.array(targets_list)  # (S, N, N)
        feats_arr = np.array(feats_list)       # (S, N, N, 9)

        self._W = np.full((N, N, 9), 1.0 / 9.0)
        self.W_bar = np.zeros((N, N))

        for i in range(N):
            for j in range(i + 1, N):
                y = targets_arr[:, i, j]        # (S,)
                X = feats_arr[:, i, j, :]       # (S, 9)
                try:
                    w, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
                    self._W[i, j] = w
                    self._W[j, i] = w
                    total = float(np.sum(np.maximum(w, 0)))
                    self.W_bar[i, j] = self.W_bar[j, i] = max(0.0, 1.0 - total) if total < 1.0 else 0.0
                except Exception:
                    pass  # keep default 1/9 uniform weights

        logger.info("Semi-VHAR element-wise OLS fitting complete.")
        self._fitted = True
        return self

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        x_np = x.cpu().numpy() if x.is_cuda else x.numpy()
        if x_np.ndim == 4:
            x_np = x_np[..., 0]
        batch_size, window, n_assets = x_np.shape

        if self.R_bar is None or self.R_bar.shape[0] != n_assets:
            self.R_bar = np.eye(n_assets)
        if self._W is None or self._W.shape[0] != n_assets:
            self._W = np.full((n_assets, n_assets, 9), 1.0 / 9.0)
            self.W_bar = np.zeros((n_assets, n_assets))

        preds = []
        for i in range(batch_size):
            ret = x_np[i]

            s_idx = max(0, window - self.short_win)
            pp_s, nn_s, x_s = _semi_corr_triplet(ret[s_idx:])
            m_idx = max(0, window - self.med_win)
            pp_m, nn_m, x_m = _semi_corr_triplet(ret[m_idx:])
            l_idx = max(0, window - self.long_win)
            pp_l, nn_l, x_l = _semi_corr_triplet(ret[l_idx:])

            # (N, N, 9) feature tensor
            feat = np.stack([pp_s, nn_s, x_s, pp_m, nn_m, x_m, pp_l, nn_l, x_l], axis=-1)
            # Element-wise dot: sum over 9 components
            R_pred = self.W_bar * self.R_bar + np.einsum("ijk,ijk->ij", self._W, feat)

            R_pred = np.clip(R_pred, -0.9999, 0.9999)
            R_pred = self._project_to_valid_corr(R_pred)

            std_devs = np.maximum(np.std(ret, axis=0, ddof=1), 1e-8)
            D = np.diag(std_devs)
            preds.append(D @ R_pred @ D)

        return torch.from_numpy(np.array(preds, dtype=np.float32))
