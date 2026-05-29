
"""Realized-Kernel (HY-style) covariance estimators for high-frequency baselines.

Sample covariance (np.corrcoef / np.cov) is biased for bar-level HFT data:
bid-ask bounce creates a negative MA(1) in returns that inflates variance and
distorts cross-correlations.

The repo's HayashiYoshidaEstimator (processor.py) operates on asynchronous tick
data and cannot be used at prediction time.  The bar-level equivalent is the
Realized Kernel (Barndorff-Nielsen, Shephard & Winkel 2008): a Parzen-kernel-
weighted sum of lagged realized cross-covariances.  The Parzen kernel guarantees
a PSD result so no eigenvalue clipping is needed in the core estimator.

Exposed classes (all inherit from the corresponding non-HY parent and override
only the internal covariance estimation step):

    HARDRDHYBaseline   — HAR-DRD   : fit + predict use realized_kernel_corr
    VHARHYBaseline     — VHAR      : _get_corr overridden
    DCCGARCHHYBaseline — DCC-GARCH : Q_bar estimated via realized_kernel_cov
    EWMAHYBaseline     — EWMA      : EWMA-weighted returns fed into RK
    MLEHYBaseline      — MLE       : corrcoef replaced by realized_kernel_corr
    LSHYBaseline       — LS        : LW shrinkage applied to RK covariance
    QISHYBaseline      — QIS       : RMT eigenvalue clipping on RK covariance
"""

from __future__ import annotations

import logging
import warnings
from typing import Optional

import numpy as np
import torch
from scipy.optimize import nnls
from sklearn.covariance import ledoit_wolf, OAS

from .har_drd import HARDRDBaseline
from .vhar import VHARBaseline
from .dcc_garch import DCCGARCHBaseline
from .base import EWMABaseline
from .naive_baseline import MLEBaseline, LSBaseline, QISBaseline

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Core Realized Kernel estimator
# ---------------------------------------------------------------------------

def _parzen(x: float) -> float:
    """Parzen (de la Vallée Poussin) kernel — guarantees PSD when used in RK."""
    ax = abs(x)
    if ax <= 0.5:
        return 1.0 - 6.0 * ax ** 2 + 6.0 * ax ** 3
    if ax <= 1.0:
        return 2.0 * (1.0 - ax) ** 3
    return 0.0


def realized_kernel_cov(
    returns: np.ndarray,
    bandwidth: Optional[int] = None,
) -> np.ndarray:
    """Realized Kernel covariance matrix (Barndorff-Nielsen et al., 2008).

    Computes:
        RK = Γ(0) + Σ_{h=1}^{H-1} k(h/H) · [Γ(h) + Γ(h)ᵀ]

    where Γ(h) = (1/T) Σ_t rₜ rₜ₋ₕᵀ is the lag-h realized cross-covariance
    and k(·) is the Parzen kernel.  The Parzen kernel tapers smoothly to zero at
    lag H, guaranteeing a positive semi-definite estimate.

    Args:
        returns:   (T, n_assets) array of bar returns (demeaned internally).
        bandwidth: Number of lags H. If None uses H = ceil(0.4 · T^{2/3}),
                   the MSE-optimal bandwidth under IID microstructure noise.

    Returns:
        (n_assets, n_assets) PSD covariance matrix.
    """
    T, n = returns.shape
    if T < 2:
        var = np.var(returns, axis=0) if T == 1 else np.ones(n) * 1e-8
        return np.diag(np.maximum(var, 1e-8))

    r = returns - returns.mean(axis=0)

    H = bandwidth if bandwidth is not None else max(1, int(np.ceil(0.4 * T ** (2.0 / 3.0))))
    H = min(H, T - 1)

    # Lag-0 realized cross-covariance
    cov = (r.T @ r) / T

    # Kernel-weighted lagged cross-covariances
    for h in range(1, H):
        k = _parzen(h / H)
        if k == 0.0:
            break
        Gamma_h = (r[h:].T @ r[:-h]) / T
        cov += k * (Gamma_h + Gamma_h.T)

    cov = (cov + cov.T) * 0.5

    # PSD projection: shift spectrum if numerical errors produced negative eigenvalues
    lam_min = np.linalg.eigvalsh(cov).min()
    if lam_min < 0:
        cov += (-lam_min + 1e-10) * np.eye(n)

    return cov


def realized_kernel_corr(
    returns: np.ndarray,
    bandwidth: Optional[int] = None,
) -> np.ndarray:
    """Realized Kernel correlation matrix (RK covariance normalised to unit diagonal).

    Args:
        returns:   (T, n_assets) array of bar returns.
        bandwidth: Passed through to realized_kernel_cov.

    Returns:
        (n_assets, n_assets) symmetric correlation matrix with unit diagonal,
        entries clipped to ±0.9999.
    """
    cov = realized_kernel_cov(returns, bandwidth=bandwidth)
    n = cov.shape[0]
    d = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    D_inv = np.diag(1.0 / d)
    corr = D_inv @ cov @ D_inv
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    corr = (corr + corr.T) * 0.5
    corr = np.clip(corr, -0.9999, 0.9999)
    np.fill_diagonal(corr, 1.0)
    return corr


# ---------------------------------------------------------------------------
# HAR-DRD with Realized Kernel
# ---------------------------------------------------------------------------

class HARDRDHYBaseline(HARDRDBaseline):
    """HAR-DRD using Realized Kernel correlation instead of np.corrcoef.

    The parent's rolling NNLS fitting structure is preserved; only the internal
    correlation estimator is replaced with the noise-robust RK version.
    HARDRDBaseline._compute_realized_corr is a @staticmethod, so we reimplement
    fit and predict rather than monkey-patch the static method.

    Args:
        short_win, med_win, long_win: Same as HARDRDBaseline.
        bandwidth: RK bandwidth H (lags). None → auto per window.
    """

    def __init__(
        self,
        short_win: int = 128,
        med_win: int = 512,
        long_win: int = 1024,
        bandwidth: Optional[int] = None,
    ):
        super().__init__(short_win=short_win, med_win=med_win, long_win=long_win)
        self.bandwidth = bandwidth
        self.output_type = "covariance"

    def _rk_corr(self, returns: np.ndarray) -> np.ndarray:
        if returns.shape[0] < 2:
            n = returns.shape[1] if returns.ndim == 2 else 1
            return np.eye(n)
        return realized_kernel_corr(returns, bandwidth=self.bandwidth)

    def fit(self, returns: np.ndarray) -> "HARDRDHYBaseline":
        T, n_assets = returns.shape
        logger.info(f"Fitting HAR-DRD-HY on {T} observations, {n_assets} assets.")

        self.R_bar = self._rk_corr(returns)

        H = self.short_win
        if T < self.long_win + H + 10:
            logger.info(f"Data too short (T={T}) — using fallback weights.")
            self._fitted = True
            return self

        try:
            Y, X_s, X_m, X_l = [], [], [], []
            step = H // 2
            for t in range(self.long_win, T - H, step):
                R_target = self._rk_corr(returns[t : t + H])
                R_short  = self._rk_corr(returns[t - self.short_win : t])
                R_med    = self._rk_corr(returns[t - self.med_win   : t])
                R_long   = self._rk_corr(returns[t - self.long_win  : t])
                idx = np.triu_indices(n_assets, k=1)
                if len(idx[0]) == 0:
                    continue
                Y.extend(R_target[idx])
                X_s.extend(R_short[idx])
                X_m.extend(R_med[idx])
                X_l.extend(R_long[idx])

            if len(Y) > 0:
                Y_arr = np.array(Y)
                X_arr = np.column_stack((X_s, X_m, X_l))
                res, _ = nnls(X_arr, Y_arr)
                total = float(res.sum())
                if total > 0.999:
                    res = res / total * 0.999
                self.w_s, self.w_m, self.w_l = float(res[0]), float(res[1]), float(res[2])
                self.w_bar = float(max(0.0, 1.0 - res.sum()))
                logger.info(
                    f"HAR-DRD-HY fitted: w_s={self.w_s:.3f}, w_m={self.w_m:.3f}, "
                    f"w_l={self.w_l:.3f}, w_bar={self.w_bar:.3f}"
                )
        except Exception as e:
            logger.warning(f"HAR-DRD-HY OLS failed ({e}) — using fallback weights.")
            self.w_s, self.w_m, self.w_l, self.w_bar = 0.6, 0.3, 0.1, 0.0

        self._fitted = True
        return self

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
            R_s = self._rk_corr(ret[max(0, window - self.short_win):])
            R_m = self._rk_corr(ret[max(0, window - self.med_win):])
            R_l = self._rk_corr(ret[max(0, window - self.long_win):])
            R_pred = (self.w_bar * self.R_bar
                      + self.w_s * R_s
                      + self.w_m * R_m
                      + self.w_l * R_l)
            R_pred = np.clip(R_pred, -0.9999, 0.9999)
            R_pred = (R_pred + R_pred.T) * 0.5
            np.fill_diagonal(R_pred, 1.0)

            rk_cov = realized_kernel_cov(ret, bandwidth=self.bandwidth)
            var = np.maximum(np.diag(rk_cov), 1e-16)
            D = np.diag(np.sqrt(var))
            preds.append(D @ R_pred @ D)

        return torch.from_numpy(np.array(preds, dtype=np.float32))

    def __repr__(self) -> str:
        status = "fitted" if self._fitted else "not fitted"
        return (
            f"HARDRDHYBaseline(w_s={self.w_s:.2f}, w_m={self.w_m:.2f}, "
            f"w_l={self.w_l:.2f}, bw={self.bandwidth}, {status})"
        )


# ---------------------------------------------------------------------------
# VHAR with Realized Kernel
# ---------------------------------------------------------------------------

class VHARHYBaseline(VHARBaseline):
    """VHAR baseline using Realized Kernel correlation instead of np.corrcoef.

    Overrides only _get_corr; all element-wise NNLS fitting logic is inherited.

    Args:
        short_win, med_win, long_win: Same as VHARBaseline.
        bandwidth: RK bandwidth H. None → auto per window.
    """

    def __init__(
        self,
        short_win: int = 128,
        med_win: int = 512,
        long_win: int = 1024,
        bandwidth: Optional[int] = None,
    ):
        super().__init__(short_win=short_win, med_win=med_win, long_win=long_win)
        self.bandwidth = bandwidth
        self.output_type = "covariance"

    def _get_corr(self, returns: np.ndarray) -> np.ndarray:  # type: ignore[override]
        if returns.shape[0] < 2:
            n = returns.shape[1] if returns.ndim == 2 else 1
            return np.eye(n)
        return realized_kernel_corr(returns, bandwidth=self.bandwidth)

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

            R_pred = (self.W_bar * self.R_bar
                      + self.W_s * R_s
                      + self.W_m * R_m
                      + self.W_l * R_l)
            R_pred = np.clip(R_pred, -0.9999, 0.9999)
            R_pred = self._project_to_valid_corr(R_pred)

            rk_cov = realized_kernel_cov(ret, bandwidth=self.bandwidth)
            var = np.maximum(np.diag(rk_cov), 1e-16)
            D = np.diag(np.sqrt(var))
            preds.append(D @ R_pred @ D)

        return torch.from_numpy(np.array(preds, dtype=np.float32))

    def __repr__(self) -> str:
        status = "fitted" if self._fitted else "not fitted"
        return (
            f"VHARHYBaseline(bw={self.bandwidth}, short={self.short_win}, "
            f"med={self.med_win}, long={self.long_win}, {status})"
        )


# ---------------------------------------------------------------------------
# DCC-GARCH with Realized Kernel Q_bar
# ---------------------------------------------------------------------------

class DCCGARCHHYBaseline(DCCGARCHBaseline):
    """DCC-GARCH baseline using Realized Kernel to estimate Q_bar.

    The univariate GARCH filter is inherited unchanged.  Only the unconditional
    correlation matrix Q_bar — which seeds and anchors the DCC recursion — is
    replaced with an RK estimate computed from the matrix of standardised
    residuals.  This corrects the microstructure-noise bias that np.corrcoef
    propagates into every future Q_t step.

    Args:
        bandwidth: RK bandwidth H for the Q_bar estimate. None → auto.
    """

    def __init__(self, bandwidth: Optional[int] = None):
        super().__init__()
        self.bandwidth = bandwidth

    def fit(self, returns: np.ndarray) -> "DCCGARCHHYBaseline":
        T, n_assets = returns.shape
        logger.info(f"Fitting DCC-GARCH-HY on {T} observations, {n_assets} assets.")

        # Stage 1: univariate GARCH per asset (inherited)
        self.garch_params = []
        all_std_res = np.empty_like(returns)
        for j in range(n_assets):
            omega, alpha, beta = self._fit_garch_arch(returns[:, j])
            self.garch_params.append((omega, alpha, beta))
            _, sr = self._garch_filter(omega, alpha, beta, returns[:, j])
            all_std_res[:, j] = sr
        logger.info("Stage 1 (GARCH) complete.")

        # Stage 2a: Q_bar via Realized Kernel (replaces np.corrcoef)
        rk_cov = realized_kernel_cov(all_std_res, bandwidth=self.bandwidth)
        d = np.sqrt(np.maximum(np.diag(rk_cov), 1e-12))
        D_inv = np.diag(1.0 / d)
        self.Q_bar = D_inv @ rk_cov @ D_inv
        self.Q_bar = np.nan_to_num(self.Q_bar, nan=0.0, posinf=0.0, neginf=0.0)
        self.Q_bar = (self.Q_bar + self.Q_bar.T) * 0.5
        np.fill_diagonal(self.Q_bar, 1.0)

        # Stage 2b: DCC parameters via method-of-moments (inherited)
        self.dcc_a, self.dcc_b = self._estimate_dcc_params_mom(all_std_res)
        logger.info(
            f"Stage 2 (DCC-HY) complete: a={self.dcc_a:.4f}, b={self.dcc_b:.4f}"
        )
        self._fitted = True
        return self

    def __repr__(self) -> str:
        status = "fitted" if self._fitted else "not fitted"
        return (
            f"DCCGARCHHYBaseline(a={self.dcc_a:.4f}, b={self.dcc_b:.4f}, "
            f"bw={self.bandwidth}, {len(self.garch_params)} assets, {status})"
        )


# ---------------------------------------------------------------------------
# EWMA with Realized Kernel
# ---------------------------------------------------------------------------

class EWMAHYBaseline(EWMABaseline):
    """EWMA baseline using exponentially-weighted Realized Kernel covariance.

    Combines exponential recency weighting (recent observations matter more)
    with the RK noise correction.  Each return rₜ is scaled by √(wₜ) where
    wₜ is the EWMA weight; the Realized Kernel is then applied to the scaled
    series.  This makes all lag products inherit the exponential decay while
    still correcting for microstructure noise.

    Args:
        alpha:     EWMA decay factor (0 < alpha < 1).
        bandwidth: RK bandwidth H. None → auto per window.
    """

    def __init__(self, alpha: float = 0.94, bandwidth: Optional[int] = None):
        super().__init__(alpha=alpha)
        self.bandwidth = bandwidth
        self.output_type = "covariance"

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        x_np = x.cpu().numpy() if x.is_cuda else x.numpy()
        if x_np.ndim == 4:
            x_np = x_np[..., 0]

        preds = []
        for i in range(x_np.shape[0]):
            ret = x_np[i]   # (T, n_assets)
            T = ret.shape[0]

            # Compute EWMA weights (sum to 1), then scale returns by √wₜ.
            # This preserves covariance units: Var(√w · r) = w · Var(r).
            weights = np.array([self.alpha ** (T - 1 - tau) for tau in range(T)])
            weights /= weights.sum()
            scaled = ret * np.sqrt(weights[:, None])

            cov = realized_kernel_cov(scaled, bandwidth=self.bandwidth)
            preds.append(cov)

        return torch.from_numpy(np.array(preds, dtype=np.float32))

    def __repr__(self) -> str:
        return f"EWMAHYBaseline(alpha={self.alpha}, bw={self.bandwidth})"


# ---------------------------------------------------------------------------
# MLE with Realized Kernel
# ---------------------------------------------------------------------------

class MLEHYBaseline(MLEBaseline):
    """Sample correlation replaced by Realized Kernel correlation.

    Corrects the microstructure-noise bias in the MLE (np.corrcoef) estimator
    without adding shrinkage.

    Args:
        bandwidth: RK bandwidth H. None → auto per window.
    """

    def __init__(self, bandwidth: Optional[int] = None):
        super().__init__()
        self.bandwidth = bandwidth

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        x_np = x.cpu().numpy() if x.is_cuda else x.numpy()
        if x_np.ndim == 4:
            x_np = x_np[..., 0]
        batch_size, window, n_assets = x_np.shape
        preds = []
        for i in range(batch_size):
            ret = x_np[i]
            if ret.shape[0] < 2:
                preds.append(np.eye(n_assets))
                continue
            preds.append(realized_kernel_cov(ret, bandwidth=self.bandwidth))
        return torch.from_numpy(np.array(preds, dtype=np.float32))

    def __repr__(self) -> str:
        return f"MLEHYBaseline(bw={self.bandwidth})"


# ---------------------------------------------------------------------------
# Ledoit-Wolf on Realized Kernel covariance
# ---------------------------------------------------------------------------

class LSHYBaseline(LSBaseline):
    """Ledoit-Wolf shrinkage applied to the Realized Kernel covariance.

    The two corrections are orthogonal:
      - RK corrects microstructure noise bias (MA structure in returns).
      - LW corrects finite-sample eigenvalue dispersion in large matrices.

    Shrinkage intensity α is estimated from raw returns via sklearn's
    ledoit_wolf(); the RK covariance is then shrunk as:
        Σ_shrunk = (1 - α) · RK + α · (tr(RK)/n) · I

    Args:
        bandwidth: RK bandwidth H. None → auto per window.
    """

    def __init__(self, bandwidth: Optional[int] = None):
        super().__init__()
        self.bandwidth = bandwidth
        self.output_type = "covariance"

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        x_np = x.cpu().numpy() if x.is_cuda else x.numpy()
        if x_np.ndim == 4:
            x_np = x_np[..., 0]
        batch_size, window, n_assets = x_np.shape
        preds = []

        for i in range(batch_size):
            ret = x_np[i]
            if np.all(np.var(ret, axis=0) < 1e-12) or ret.shape[0] < 2:
                preds.append(np.eye(n_assets))
                continue
            try:
                rk_cov = realized_kernel_cov(ret, bandwidth=self.bandwidth)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    _, alpha = ledoit_wolf(ret, assume_centered=False)
                mu = np.trace(rk_cov) / n_assets
                cov_shrunk = (1.0 - alpha) * rk_cov + alpha * mu * np.eye(n_assets)
                preds.append(cov_shrunk)
            except Exception:
                preds.append(np.eye(n_assets))

        return torch.from_numpy(np.array(preds, dtype=np.float32))

    def __repr__(self) -> str:
        return f"LSHYBaseline(bw={self.bandwidth})"


# ---------------------------------------------------------------------------
# QIS / RMT eigenvalue clipping on Realized Kernel covariance
# ---------------------------------------------------------------------------

class QISHYBaseline(QISBaseline):
    """OAS nonlinear shrinkage applied to the Realized Kernel covariance.

    Combines Realized Kernel noise correction (microstructure bias removal) with
    Oracle Approximating Shrinkage (OAS, Chen et al. 2010) for finite-sample
    eigenvalue regularisation.  OAS shrinkage intensity is estimated from raw
    returns; the shrinkage target (scaled identity) is applied to the RK covariance.

    Args:
        bandwidth: RK bandwidth H. None → auto per window.
    """

    def __init__(self, bandwidth: Optional[int] = None):
        super().__init__()
        self.bandwidth = bandwidth
        self.output_type = "covariance"

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        x_np = x.cpu().numpy() if x.is_cuda else x.numpy()
        if x_np.ndim == 4:
            x_np = x_np[..., 0]
        batch_size, T, N = x_np.shape
        preds = []

        for i in range(batch_size):
            ret = x_np[i]
            if np.all(np.var(ret, axis=0) < 1e-12) or ret.shape[0] < 2:
                preds.append(np.eye(N))
                continue
            try:
                rk_cov = realized_kernel_cov(ret, bandwidth=self.bandwidth)
                # Estimate OAS shrinkage intensity from raw returns, apply to RK cov
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    oas = OAS().fit(ret)
                alpha = float(oas.shrinkage_)
                mu = np.trace(rk_cov) / N
                cov_shrunk = (1.0 - alpha) * rk_cov + alpha * mu * np.eye(N)
                preds.append(cov_shrunk)
            except Exception:
                preds.append(np.eye(N))

        return torch.from_numpy(np.array(preds, dtype=np.float32))

    def __repr__(self) -> str:
        return f"QISHYBaseline(bw={self.bandwidth})"
