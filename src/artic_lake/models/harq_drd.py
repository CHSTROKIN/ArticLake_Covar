"""HARQ-DRD baseline — HAR-DRD with quarticity adjustment (Bollerslev et al. 2018).

Extends HARDRDBaseline by adding a global quarticity-scaled short-term
feature.  In the original HARQ model, the daily regression coefficient is
modified by the square-root of integrated quarticity so that noisy short-term
estimates receive less weight.

The additional global scalar w_q is estimated by OLS (lstsq) alongside the
three standard weights w_s, w_m, w_l.  Negative w_q is allowed and expected:
it means that when short-window measurement noise is high the short-term
component is attenuated.
"""

import numpy as np
import torch
from typing import Optional
import warnings
import logging

from .har_drd import HARDRDBaseline
from .vhar import _realized_quarticity

logger = logging.getLogger(__name__)


class HARQDRDBaseline(HARDRDBaseline):
    """HAR-DRD with global quarticity adjustment on the short-term component.

    Extra feature per rolling window:
        Q_adj = R_s[i,j] / sqrt( mean(diag(RQ_s)) )

    where RQ_s is the N×N cross-quarticity matrix of the short window and
    mean(diag(RQ_s)) is the mean per-asset quarticity (a scalar per window).
    """

    def __init__(self, short_win: int = 128, med_win: int = 512, long_win: int = 1024):
        super().__init__(short_win=short_win, med_win=med_win, long_win=long_win)
        self.w_q: float = 0.0

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def fit(self, returns: np.ndarray) -> "HARQDRDBaseline":
        T, n_assets = returns.shape
        # logger.info(f"Fitting HARQ-DRD on {T} observations, {n_assets} assets.")

        self.R_bar = self._compute_realized_corr(returns)

        H = self.short_win
        if T < self.long_win + H + 10:
            logger.warning("Data too short for HARQ-DRD. Using default weights.")
            self._fitted = True
            return self

        Y, X_s, X_m, X_l, X_q = [], [], [], [], []
        step = H // 2

        for t in range(self.long_win, T - H, step):
            R_target = self._compute_realized_corr(returns[t: t + H])
            R_short = self._compute_realized_corr(returns[t - self.short_win: t])
            R_med = self._compute_realized_corr(returns[t - self.med_win: t])
            R_long = self._compute_realized_corr(returns[t - self.long_win: t])

            # Mean per-asset quarticity of the short window (scalar)
            rq_s = _realized_quarticity(returns[t - self.short_win: t])
            mean_q = float(np.mean(np.diag(rq_s)))
            q_scale = 1.0 / np.sqrt(max(mean_q, 1e-12))

            idx = np.triu_indices(n_assets, k=1)
            if len(idx[0]) == 0:
                continue

            Y.extend(R_target[idx])
            X_s.extend(R_short[idx])
            X_m.extend(R_med[idx])
            X_l.extend(R_long[idx])
            X_q.extend(R_short[idx] * q_scale)

        if len(Y) == 0:
            self._fitted = True
            return self

        Y_arr = np.array(Y)
        X_arr = np.column_stack((X_s, X_m, X_l, X_q))

        try:
            w, _, _, _ = np.linalg.lstsq(X_arr, Y_arr, rcond=None)
            w_s, w_m, w_l, w_q = float(w[0]), float(w[1]), float(w[2]), float(w[3])

            # Normalise the three non-quarticity weights
            total = w_s + w_m + w_l
            if total > 0.999:
                scale = 0.999 / total
                w_s *= scale; w_m *= scale; w_l *= scale

            self.w_s = w_s
            self.w_m = w_m
            self.w_l = w_l
            self.w_q = w_q
            self.w_bar = float(max(0.0, 1.0 - (w_s + w_m + w_l)))

            logger.info(
                f"HARQ-DRD fitted: w_s={self.w_s:.3f}, w_m={self.w_m:.3f}, "
                f"w_l={self.w_l:.3f}, w_q={self.w_q:.3f}, w_bar={self.w_bar:.3f}"
            )
        except Exception as e:
            logger.warning(f"HARQ-DRD OLS failed ({e}). Using parent defaults.")

        self._fitted = True
        return self

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        x_np = x.cpu().numpy() if x.is_cuda else x.numpy()
        if x_np.ndim == 4:
            x_np = x_np[..., 0]
        batch_size, window, n_assets = x_np.shape

        if not self._fitted or self.R_bar is None or self.R_bar.shape[0] != n_assets:
            self.R_bar = np.eye(n_assets)

        preds = []
        for i in range(batch_size):
            ret = x_np[i]

            s_idx = max(0, window - self.short_win)
            R_s = self._compute_realized_corr(ret[s_idx:])
            m_idx = max(0, window - self.med_win)
            R_m = self._compute_realized_corr(ret[m_idx:])
            l_idx = max(0, window - self.long_win)
            R_l = self._compute_realized_corr(ret[l_idx:])

            rq_s = _realized_quarticity(ret[s_idx:])
            mean_q = float(np.mean(np.diag(rq_s)))
            q_scale = 1.0 / np.sqrt(max(mean_q, 1e-12))

            R_pred = (
                self.w_bar * self.R_bar
                + self.w_s * R_s
                + self.w_m * R_m
                + self.w_l * R_l
                + self.w_q * R_s * q_scale
            )

            R_pred = np.clip(R_pred, -0.9999, 0.9999)
            R_pred = (R_pred + R_pred.T) / 2.0
            np.fill_diagonal(R_pred, 1.0)

            std_devs = np.std(ret, axis=0, ddof=1)
            std_devs = np.maximum(std_devs, 1e-8)
            D = np.diag(std_devs)
            preds.append(D @ R_pred @ D)

        return torch.from_numpy(np.array(preds, dtype=np.float32))
