"""DCC-GARCH(1,1) baseline model for dynamic correlation prediction.

Implements the Engle (2002) Dynamic Conditional Correlation model:
    Stage 1: Univariate GARCH(1,1) per asset to extract standardized residuals.
    Stage 2: DCC recursion on standardized residuals for time-varying correlations.

This is a classical econometric baseline (not a neural network).

Performance note: DCC parameters are estimated via a variance-targeting /
method-of-moments approach rather than full composite MLE, making the model
practical for interactive use on login nodes.
"""

import numpy as np
import torch
from arch import arch_model
from typing import Optional, Tuple
import logging
import warnings

logger = logging.getLogger(__name__)


class DCCGARCHBaseline:
    """Dynamic Conditional Correlation GARCH(1,1) baseline.

    Two-stage estimation:
        1. Fit univariate GARCH(1,1) per asset via quasi-MLE.
        2. Estimate DCC parameters (a, b) via variance targeting.

    After fitting, ``predict()`` runs the GARCH filter + DCC recursion
    on new return windows and returns the final correlation matrix,
    matching the ``EWMABaseline.predict()`` signature.
    """

    def __init__(self):
        """Initialize DCC-GARCH with empty parameter storage."""
        # Per-asset GARCH(1,1) parameters: list of (omega, alpha, beta)
        self.garch_params: list = []
        # DCC parameters
        self.dcc_a: float = 0.05
        self.dcc_b: float = 0.93
        # Unconditional correlation matrix of standardized residuals
        self.Q_bar: Optional[np.ndarray] = None
        self._fitted: bool = False
        self.output_type = "covariance"

    # ------------------------------------------------------------------
    # Stage 1 – Univariate GARCH(1,1)
    # ------------------------------------------------------------------

    @staticmethod
    def _fit_garch_arch(returns: np.ndarray) -> Tuple[float, float, float]:
        """Fit GARCH(1,1) to a single asset's return series via arch quasi-MLE.

        Args:
            returns: 1-D array of asset returns.

        Returns:
            Tuple (omega, alpha, beta).
        """
        var0 = float(np.var(returns))
        if var0 < 1e-14:
            return (1e-8, 0.05, 0.90)

        zero_frac = float(np.mean(returns == 0))
        if zero_frac > 0.5:
            return (var0 * 0.05, 0.05, 0.90)

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                am = arch_model(returns * 1e4, vol="Garch", p=1, q=1, mean="Zero", dist="Normal")
                res = am.fit(disp="off", show_warning=False, options={"maxiter": 300})

            omega_scaled = float(res.params["omega"])
            alpha = float(res.params["alpha[1]"])
            beta = float(res.params["beta[1]"])
            # arch fits on returns*1e4; undo the variance scaling (scale² = 1e8)
            omega = omega_scaled / 1e8
            # Enforce stationarity
            if alpha + beta >= 0.9999:
                total = alpha + beta
                alpha = alpha / total * 0.998
                beta = beta / total * 0.998
            return float(omega), float(alpha), float(beta)
        except Exception:
            logger.warning("arch GARCH(1,1) fit failed; using fallback params.")
            return (var0 * 0.05, 0.05, 0.90)

    @staticmethod
    def _garch_filter(
        omega: float, alpha: float, beta: float, returns: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Run GARCH(1,1) filter forward.

        Args:
            omega, alpha, beta: GARCH parameters.
            returns: 1-D return series.

        Returns:
            (sigma2, std_residuals) — conditional variances and
            standardised residuals ε_t = r_t / σ_t.
        """
        T = len(returns)
        r2 = returns**2
        sigma2 = np.empty(T)
        sigma2[0] = np.var(returns) if T > 1 else 1e-6

        for t in range(1, T):
            sigma2[t] = omega + alpha * r2[t - 1] + beta * sigma2[t - 1]

        sigma2 = np.maximum(sigma2, 1e-12)
        std_residuals = returns / np.sqrt(sigma2)
        return sigma2, std_residuals

    def _fit_garch_single(self, returns: np.ndarray) -> Tuple[float, float, float]:
        """Fit GARCH(1,1) to a single asset's return series.

        Args:
            returns: 1-D return series.

        Returns:
            Tuple (omega, alpha, beta).
        """
        var0 = np.var(returns)
        if var0 < 1e-14:
            return (1e-8, 0.05, 0.90)

        # Skip optimization for sparse assets — flat likelihood surface causes SLSQP to fail.
        zero_frac = np.mean(returns == 0)
        if zero_frac > 0.5:
            return (float(var0 * 0.05), 0.05, 0.90)

        # Data-driven alpha initialisation from lag-1 ACF of squared returns.
        r2 = returns ** 2
        if len(r2) > 2 and np.std(r2) > 1e-20:
            raw_acf = float(np.corrcoef(r2[1:], r2[:-1])[0, 1])
            alpha_init = float(np.clip(raw_acf, 0.01, 0.20))
        else:
            alpha_init = 0.05
        beta_init = min(0.90, 0.9998 - alpha_init)

        x0 = np.array([var0 * 0.05, alpha_init, beta_init])
        bounds = [(1e-8, var0 * 10), (1e-6, 0.5), (0.5, 0.9998 - alpha_init)]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = minimize(
                self._garch_loglik,
                x0,
                args=(returns,),
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": 300, "ftol": 1e-6},
            )

        if res.success:
            omega, alpha, beta = res.x
            # Enforce stationarity after optimisation.
            if alpha + beta >= 0.9999:
                total = alpha + beta
                alpha = alpha / total * 0.998
                beta = beta / total * 0.998
        else:
            logger.warning("GARCH(1,1) optimisation did not converge; using fallback params.")
            omega = var0 * 0.05
            alpha = alpha_init
            beta = beta_init

        return float(omega), float(alpha), float(beta)

    # ------------------------------------------------------------------
    # Stage 2 – DCC estimation (variance-targeting / method-of-moments)
    # ------------------------------------------------------------------

    @staticmethod
    def _dcc_filter(a: float, b: float, std_residuals: np.ndarray, Q_bar: np.ndarray) -> np.ndarray:
        """Run the DCC recursion.

        Q_t = (1 − a − b) Q̄ + a (ε_{t-1} ε_{t-1}') + b Q_{t-1}
        R_t = diag(Q_t)^{-1/2} Q_t diag(Q_t)^{-1/2}

        Args:
            a, b: DCC parameters.
            std_residuals: (T, n_assets) standardised residuals matrix.
            Q_bar: (n_assets, n_assets) unconditional correlation.

        Returns:
            Final R_T correlation matrix (n_assets, n_assets).
        """
        T, n = std_residuals.shape
        Q = Q_bar.copy()
        scale = 1.0 - a - b

        for t in range(1, T):
            eps = std_residuals[t - 1 : t, :]  # (1, n)
            Q = scale * Q_bar + a * (eps.T @ eps) + b * Q

        # Normalise Q_T → R_T
        d = np.sqrt(np.diag(Q))
        d[d < 1e-12] = 1e-12
        D_inv = np.diag(1.0 / d)
        R = D_inv @ Q @ D_inv

        # Ensure exact symmetry and unit diagonal
        R = (R + R.T) / 2.0
        np.fill_diagonal(R, 1.0)
        return R

    @staticmethod
    def _estimate_dcc_params_mom(std_residuals: np.ndarray) -> Tuple[float, float]:
        """Estimate DCC parameters via method-of-moments / variance targeting.

        This avoids the expensive per-timestep composite MLE that requires
        repeated slogdet + solve calls. Instead, we match the first-order
        autocorrelation of the outer-product process.

        Args:
            std_residuals: (T, n_assets).

        Returns:
            Tuple (a, b).
        """
        T, n = std_residuals.shape

        # Compute the outer-product series: z_t = vech(ε_t ε_t')
        # We only need the off-diagonal (lower-triangular) elements
        idx_i, idx_j = np.tril_indices(n, k=-1)
        if len(idx_i) == 0:
            # Single asset — DCC is meaningless
            return 0.01, 0.95

        z = np.empty((T, len(idx_i)))
        for t in range(T):
            outer = np.outer(std_residuals[t], std_residuals[t])
            z[t] = outer[idx_i, idx_j]

        # Mean and demeaned series
        z_bar = z.mean(axis=0)
        z_dm = z - z_bar

        # Estimate first-order autocorrelation of z (averaged across pairs)
        if T < 3:
            return 0.05, 0.93

        numerator = np.sum(z_dm[1:] * z_dm[:-1])
        denominator = np.sum(z_dm**2)

        if abs(denominator) < 1e-15:
            return 0.05, 0.93

        rho1 = numerator / denominator  # average lag-1 autocorrelation

        # In DCC: the persistence ≈ a + b drives the autocorrelation
        # With a + b = persistence, typical split is a ≈ 0.05 * (1 - b_share)
        persistence = np.clip(rho1, 0.5, 0.999)
        # Heuristic split: b gets most of the persistence, a gets the rest
        a = np.clip((1 - persistence) * 0.5, 0.001, 0.15)
        b = np.clip(persistence - a, 0.5, 0.998)

        # Ensure a + b < 1
        if a + b >= 0.999:
            total = a + b
            a = a / total * 0.998
            b = b / total * 0.998

        return float(a), float(b)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, returns: np.ndarray) -> "DCCGARCHBaseline":
        """Fit the DCC-GARCH(1,1) model.

        Args:
            returns: (T, n_assets) array of log returns.

        Returns:
            self (for chaining).
        """
        T, n_assets = returns.shape
        logger.info(f"Fitting DCC-GARCH(1,1) on {T} observations, {n_assets} assets.")

        # Stage 1: univariate GARCH per asset
        self.garch_params = []
        all_std_res = np.empty_like(returns)

        for j in range(n_assets):
            omega, alpha, beta = self._fit_garch_arch(returns[:, j])
            self.garch_params.append((omega, alpha, beta))
            _, std_res = self._garch_filter(omega, alpha, beta, returns[:, j])
            all_std_res[:, j] = std_res

        logger.info("Stage 1 (GARCH) complete.")

        # ---------------- Replacement Q_bar computation ----------------

        # Suppress np.corrcoef divide-by-zero warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            self.Q_bar = np.corrcoef(all_std_res, rowvar=False)

        # Handle the single-asset edge case
        if self.Q_bar.ndim == 0:
            self.Q_bar = np.array([[1.0]])

        # Critical fix: replace NaN/Inf produced by divide-by-zero with 0.0 (i.e. no correlation)
        self.Q_bar = np.nan_to_num(self.Q_bar, nan=0.0, posinf=0.0, neginf=0.0)

        # Enforce symmetry and unit diagonal
        self.Q_bar = (self.Q_bar + self.Q_bar.T) / 2.0
        np.fill_diagonal(self.Q_bar, 1.0)
        

        # Stage 2: DCC parameters via method-of-moments
        self.dcc_a, self.dcc_b = self._estimate_dcc_params_mom(all_std_res)
        logger.info(f"Stage 2 (DCC) complete: a={self.dcc_a:.4f}, b={self.dcc_b:.4f}")

        self._fitted = True
        return self

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Predict correlation matrices from input return windows.

        Args:
            x: Input tensor (batch, window, n_assets) of log returns.

        Returns:
            Predicted correlation matrices as torch.Tensor (batch, n_assets, n_assets).
            Call .numpy() only when numpy is explicitly required.
        """
        x_np = x.cpu().numpy() if x.is_cuda else x.numpy()
        if x_np.ndim == 4:
            x_np = x_np[..., 0]
        batch_size, window, n_assets = x_np.shape

        preds = []
        for i in range(batch_size):
            returns = x_np[i]  # (window, n_assets)

            if self._fitted and len(self.garch_params) == n_assets:
                # Run GARCH filter on this window using fitted params
                std_res = np.empty_like(returns)
                sigma_last = np.empty(n_assets)
                for j in range(n_assets):
                    omega, alpha, beta = self.garch_params[j]
                    sigma2_j, sr = self._garch_filter(omega, alpha, beta, returns[:, j])
                    std_res[:, j] = sr
                    sigma_last[j] = np.sqrt(max(float(sigma2_j[-1]), 1e-12))

                # Run DCC recursion to get conditional correlation
                R = self._dcc_filter(self.dcc_a, self.dcc_b, std_res, self.Q_bar)
                # Build conditional covariance: D @ R @ D
                D = np.diag(sigma_last)
                preds.append(D @ R @ D)
            else:
                # Fallback: sample covariance when not fitted / dimension mismatch
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=RuntimeWarning)
                    cov = np.cov(returns, rowvar=False)

                if cov.ndim == 0:
                    cov = np.array([[1.0]])

                cov = np.nan_to_num(cov, nan=0.0, posinf=0.0, neginf=0.0)
                cov = (cov + cov.T) / 2.0
                # Ensure PSD
                lam_min = np.linalg.eigvalsh(cov).min()
                if lam_min < 0:
                    cov += (-lam_min + 1e-10) * np.eye(n_assets)
                preds.append(cov)

        return torch.from_numpy(np.array(preds, dtype=np.float32))

    def __repr__(self) -> str:
        status = "fitted" if self._fitted else "not fitted"
        return (
            f"DCCGARCHBaseline(a={self.dcc_a:.4f}, b={self.dcc_b:.4f}, "
            f"{len(self.garch_params)} assets, {status})"
        )
