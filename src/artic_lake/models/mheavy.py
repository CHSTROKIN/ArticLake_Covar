"""Simplified Multivariate HEAVY baseline (Noureldin, Shephard & Sheppard 2012).

The full MHEAVY model uses a BEKK-type recursion driven by both realized
high-frequency covariance measures and daily returns.  We implement a
simplified version that is tractable without the arch/statsmodels packages:

    Variance component: per-asset HAR on realized variance (sum of squared
    intra-day returns), fitted via NNLS.  This captures the HEAVY spirit of
    using high-frequency realized measures to drive conditional variances.

    Correlation component: element-wise VHAR on realized correlations (same
    approach as VHARBaseline), providing the off-diagonal structure.

The two components are then combined as  Σ = D @ R @ D  where D contains the
HEAVY-predicted standard deviations.

Reference:
    Noureldin, Shephard, Sheppard (2012).
    "Multivariate High-Frequency-Based Volatility (HEAVY) Models."
    Journal of Applied Econometrics.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import torch
from scipy.optimize import nnls

from .vhar import VHARBaseline

logger = logging.getLogger(__name__)


class MHEAVYBaseline(VHARBaseline):
    """Simplified MHEAVY: HEAVY-type variance + VHAR correlation.

    Inherits the element-wise VHAR correlation fitting/prediction from
    VHARBaseline and overrides only the variance (D) component with a
    HAR-on-realized-variance equation per asset.
    """

    def __init__(self, short_win: int = 128, med_win: int = 512, long_win: int = 1024):
        super().__init__(short_win=short_win, med_win=med_win, long_win=long_win)
        # Per-asset HAR-RV weights; each shape (N,)
        self.v_s: Optional[np.ndarray] = None   # weight on short RV
        self.v_m: Optional[np.ndarray] = None   # weight on med RV
        self.v_l: Optional[np.ndarray] = None   # weight on long RV
        self.v_bar: Optional[np.ndarray] = None # intercept (unconditional variance)

    # ------------------------------------------------------------------
    # Fitting (extends parent)
    # ------------------------------------------------------------------

    def fit(self, returns: np.ndarray) -> "MHEAVYBaseline":
        T, N = returns.shape
        logger.info(f"Fitting MHEAVY on {T} obs, {N} assets.")

        # Step 1: fit VHAR correlation weights (parent logic)
        super().fit(returns)

        # Step 2: fit per-asset HAR on realized variance
        H = self.short_win
        if T < self.long_win + H + 10:
            # Fallback: use unconditional variance
            self.v_bar = np.var(returns, axis=0, ddof=1)
            self.v_s = np.zeros(N); self.v_m = np.zeros(N); self.v_l = np.zeros(N)
            return self

        step = H // 2
        # Build rolling RV time series for each asset
        rv_s_all, rv_m_all, rv_l_all, rv_target_all = [], [], [], []

        for t in range(self.long_win, T - H, step):
            rv_target = np.var(returns[t: t + H], axis=0, ddof=1)
            rv_s = np.var(returns[t - self.short_win: t], axis=0, ddof=1)
            rv_m = np.var(returns[t - self.med_win: t], axis=0, ddof=1)
            rv_l = np.var(returns[t - self.long_win: t], axis=0, ddof=1)

            rv_target_all.append(rv_target)
            rv_s_all.append(rv_s); rv_m_all.append(rv_m); rv_l_all.append(rv_l)

        rv_target_arr = np.array(rv_target_all)  # (S, N)
        rv_s_arr = np.array(rv_s_all)
        rv_m_arr = np.array(rv_m_all)
        rv_l_arr = np.array(rv_l_all)

        v_s = np.zeros(N); v_m = np.zeros(N); v_l = np.zeros(N); v_bar = np.zeros(N)

        for j in range(N):
            X_rv = np.column_stack([rv_s_arr[:, j], rv_m_arr[:, j], rv_l_arr[:, j]])
            y_rv = rv_target_arr[:, j]
            try:
                res, _ = nnls(X_rv, y_rv)
                v_s[j], v_m[j], v_l[j] = res
                v_bar[j] = max(0.0, float(np.mean(y_rv)) - float(np.sum(res * np.mean(X_rv, axis=0))))
            except Exception:
                v_bar[j] = float(np.var(returns[:, j], ddof=1))

        self.v_s = v_s; self.v_m = v_m; self.v_l = v_l; self.v_bar = v_bar
        logger.info("MHEAVY per-asset HAR-RV fitting complete.")
        return self

    # ------------------------------------------------------------------
    # Prediction (overrides parent variance step)
    # ------------------------------------------------------------------

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        x_np = x.cpu().numpy() if x.is_cuda else x.numpy()
        if x_np.ndim == 4:
            x_np = x_np[..., 0]
        batch_size, window, n_assets = x_np.shape

        if not self._fitted or self.vol_weights is None:
            self.vol_weights = np.tile([0.0, 0.6, 0.3, 0.1], (n_assets, 1))
            self.corr_weights = np.tile([0.0, 0.6, 0.3, 0.1], (n_assets, n_assets, 1))

        use_heavy_var = (
            self.v_s is not None
            and self.v_s.shape[0] == n_assets
        )

        preds = []
        for i in range(batch_size):
            ret = x_np[i]

            s_idx = max(0, window - self.short_win)
            v_s_obs, r_s = self._get_vol_and_corr(ret[s_idx:])
            m_idx = max(0, window - self.med_win)
            v_m_obs, r_m = self._get_vol_and_corr(ret[m_idx:])
            l_idx = max(0, window - self.long_win)
            v_l_obs, r_l = self._get_vol_and_corr(ret[l_idx:])

            # --- Correlation: same as VHARBaseline ---
            log_v_s = np.log(v_s_obs); log_v_m = np.log(v_m_obs); log_v_l = np.log(v_l_obs)
            z_s = self._fisher_z_transform(r_s)
            z_m = self._fisher_z_transform(r_m)
            z_l = self._fisher_z_transform(r_l)

            pred_z_corr = np.zeros((n_assets, n_assets))
            for j in range(n_assets):
                for k in range(j + 1, n_assets):
                    feat = np.array([1.0, z_s[j, k], z_m[j, k], z_l[j, k]])
                    val = np.dot(self.corr_weights[j, k], feat)
                    pred_z_corr[j, k] = val
                    pred_z_corr[k, j] = val

            pred_R = self._inverse_fisher_z(pred_z_corr)
            np.fill_diagonal(pred_R, 1.0)
            R_pred_psd = self._project_to_valid_corr(pred_R)

            # --- Variance: HEAVY-type HAR-RV or parent log-var ---
            if use_heavy_var:
                rv_s_obs = v_s_obs   # variance = var() from _get_vol_and_corr
                rv_m_obs = v_m_obs
                rv_l_obs = v_l_obs
                pred_var = (
                    self.v_bar
                    + self.v_s * rv_s_obs
                    + self.v_m * rv_m_obs
                    + self.v_l * rv_l_obs
                )
                pred_std = np.sqrt(np.maximum(pred_var, 1e-12))
            else:
                pred_log_v = np.zeros(n_assets)
                for j in range(n_assets):
                    feat = np.array([1.0, log_v_s[j], log_v_m[j], log_v_l[j]])
                    pred_log_v[j] = np.dot(self.vol_weights[j], feat)
                pred_std = np.sqrt(np.exp(pred_log_v))

            D = np.diag(pred_std)
            preds.append(D @ R_pred_psd @ D)

        return torch.from_numpy(np.array(preds, dtype=np.float32))
