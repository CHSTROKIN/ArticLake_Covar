"""Library-backed benchmark utilities for covariance-forecast backtests.

Everything that used to be hand-rolled inside ``scripts/backtest_portfolio.py``
is delegated to maintained, peer-reviewed implementations:

=============================  ==================================================
Concern                        Library
=============================  ==================================================
GMV portfolio optimisation     PyPortfolioOpt ``EfficientFrontier.min_volatility``
Nearest-PSD repair             PyPortfolioOpt ``risk_models.fix_nonpositive_semidefinite``
Element-wise forecast errors   scikit-learn ``mean_squared_error`` / ``mean_absolute_error``
Portfolio risk / drawdown      skfolio ``measures``
Model Confidence Set           arch ``bootstrap.MCS`` (Hansen, Lunde & Nason 2011)
Superior Predictive Ability    arch ``bootstrap.SPA`` (Hansen 2005)
Diebold-Mariano test           statsmodels OLS with Newey-West HAC errors
=============================  ==================================================

The only formula still written here is the multivariate QLIKE / Stein loss,
because no mainstream library exposes it; it is three lines of SciPy linear
algebra (Cholesky solve + log-determinants) and is cross-checked against the
Gaussian KL identity in the unit tests.

R runs MCS and Diebold-Mariano by default. Use backend="python" for
arch and statsmodels instead.
"""

from __future__ import annotations

import logging
import subprocess
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import scipy.linalg as sla
import statsmodels.api as sm
from arch.bootstrap import MCS, SPA
from pypfopt import EfficientFrontier, risk_models
from skfolio import measures as skm
from sklearn.metrics import mean_absolute_error, mean_squared_error

logger = logging.getLogger(__name__)

WEIGHT_MODES = ("long_only", "short_only", "long_short", "unlimited")

# Losses on which predictive accuracy is compared. "lower is better" for all.
COV_LOSSES = ("cov_qlike", "cov_frob_err", "cov_rmse_err", "cov_mae_err")
CORR_LOSSES = ("frob_err", "rmse_err", "mae_err")
PORTFOLIO_LOSSES = ("port_var", "port_sq_ret")


# ---------------------------------------------------------------------------
# Portfolio optimisation (PyPortfolioOpt)
# ---------------------------------------------------------------------------
def _psd(cov: np.ndarray) -> np.ndarray:
    """Symmetrise and project onto the PSD cone with PyPortfolioOpt."""
    sym = 0.5 * (cov + cov.T)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # pypfopt warns every time it repairs
        fixed = risk_models.fix_nonpositive_semidefinite(
            pd.DataFrame(sym), fix_method="spectral"
        )
    return np.asarray(fixed, dtype=float)


def min_variance_weights(
    cov_matrix: np.ndarray,
    mode: str = "long_only",
    max_leverage: float = 10.0,
    vol_threshold: float = 1e-5,
) -> np.ndarray:
    """Global-minimum-variance weights via PyPortfolioOpt.

    Assets whose forecast variance is below ``vol_threshold`` ("dead water",
    no tradable risk) are excluded and receive zero weight, matching the
    previous behaviour of ``scripts/utils.get_min_variance_weights``.

    Modes
    -----
    long_only   0 <= w <= 1,                 sum(w) = 1
    short_only  -1 <= w <= 0,                sum(w) = -1  (= -long_only, exact)
    long_short  -L <= w <= L, ||w||_1 <= L,  sum(w) = 1
    unlimited   no bounds,                   sum(w) = 1   (closed-form GMV)
    """
    if mode not in WEIGHT_MODES:
        raise ValueError(f"Unknown weight mode {mode!r}; expected one of {WEIGHT_MODES}")

    cov_matrix = np.asarray(cov_matrix, dtype=float)
    n = cov_matrix.shape[0]
    if not np.all(np.isfinite(cov_matrix)):
        return np.ones(n) / n if mode != "short_only" else -np.ones(n) / n

    live = np.diag(cov_matrix) > vol_threshold
    if not live.any():
        return np.ones(n) / n if mode != "short_only" else -np.ones(n) / n

    if mode == "short_only":
        # min w'Σw s.t. -1<=w<=0, 1'w=-1 is the exact mirror of long_only
        # (the objective is even in w), so no separate solve is needed.
        return -min_variance_weights(cov_matrix, "long_only", max_leverage, vol_threshold)

    sub = _psd(cov_matrix[np.ix_(live, live)])
    m = sub.shape[0]
    weights = np.zeros(n)
    if m == 1:
        weights[live] = 1.0
        return weights

    bounds = {
        "long_only": (0.0, 1.0),
        "long_short": (-max_leverage, max_leverage),
        "unlimited": (None, None),
    }[mode]

    ef = EfficientFrontier(None, sub, weight_bounds=bounds, solver="CLARABEL")
    if mode == "long_short":
        import cvxpy as cp

        ef.add_constraint(lambda w: cp.norm1(w) <= max_leverage)
    try:
        ef.min_volatility()
        sub_w = np.array([ef.weights[i] for i in range(m)], dtype=float)
        if not np.all(np.isfinite(sub_w)):
            raise ValueError("non-finite weights")
    except Exception as exc:  # solver failure → documented fallback
        logger.debug("PyPortfolioOpt GMV failed (%s); using equal weights", exc)
        sub_w = np.ones(m) / m

    weights[live] = sub_w
    return weights


def portfolio_variance(weights: np.ndarray, cov_matrix: np.ndarray) -> float:
    """Ex-post portfolio variance ``w' Σ w`` under the realised covariance."""
    w = np.asarray(weights, dtype=float)
    return float(w @ np.asarray(cov_matrix, dtype=float) @ w)


# ---------------------------------------------------------------------------
# Forecast losses
# ---------------------------------------------------------------------------
def _offdiag(a: np.ndarray) -> np.ndarray:
    return a[~np.eye(a.shape[0], dtype=bool)]


def frobenius_loss(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.linalg.norm(pred - true, ord="fro"))


def offdiag_rmse(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(_offdiag(true), _offdiag(pred))))


def offdiag_mae(pred: np.ndarray, true: np.ndarray) -> float:
    return float(mean_absolute_error(_offdiag(true), _offdiag(pred)))


def qlike_loss(pred: np.ndarray, true: np.ndarray, jitter: float = 1e-10) -> float:
    """Multivariate QLIKE / Stein loss  tr(H⁻¹Σ) − log|H⁻¹Σ| − N  (Patton 2011).

    Robust to noise in the realised proxy Σ (Laurent, Rombouts & Violante
    2013), i.e. it ranks forecasts consistently even though Σ is measured with
    error. H (forecast) must be PD; Σ is jittered so a rank-deficient realised
    matrix does not produce -inf in log|Σ|.
    """
    n = pred.shape[0]
    H = 0.5 * (pred + pred.T)
    S = 0.5 * (true + true.T)
    H = H + jitter * max(np.trace(H) / n, 1e-16) * np.eye(n)
    S = S + jitter * max(np.trace(S) / n, 1e-16) * np.eye(n)
    try:
        c = sla.cho_factor(H, lower=True)
    except (np.linalg.LinAlgError, ValueError):
        return np.nan
    trace_term = np.trace(sla.cho_solve(c, S))
    logdet_h = 2.0 * np.sum(np.log(np.diag(c[0])))
    sign_s, logdet_s = np.linalg.slogdet(S)
    if sign_s <= 0:
        return np.nan
    return float(trace_term - (logdet_s - logdet_h) - n)


def covariance_losses(pred_cov: np.ndarray, true_cov: np.ndarray) -> dict:
    return {
        "cov_frob_err": frobenius_loss(pred_cov, true_cov),
        "cov_rmse_err": offdiag_rmse(pred_cov, true_cov),
        "cov_mae_err": offdiag_mae(pred_cov, true_cov),
        "cov_qlike": qlike_loss(pred_cov, true_cov),
    }


def correlation_losses(pred_corr: np.ndarray, true_corr: np.ndarray) -> dict:
    return {
        "frob_err": frobenius_loss(pred_corr, true_corr),
        "rmse_err": offdiag_rmse(pred_corr, true_corr),
        "mae_err": offdiag_mae(pred_corr, true_corr),
    }


# ---------------------------------------------------------------------------
# Portfolio performance (skfolio)
# ---------------------------------------------------------------------------
def aligned_records(records: pd.DataFrame) -> pd.DataFrame:
    """Compare every strategy on the same successful forecast dates."""
    panel = records.pivot(index="sample_idx", columns="strategy", values="port_var")
    failed = panel.isna().sum()
    if failed.any():
        logging.getLogger(__name__).warning(
            "Failed forecasts by strategy: %s", failed[failed > 0].to_dict()
        )
    common = panel.dropna().index
    if common.empty:
        raise ValueError("No common successful backtest samples")
    return records[records["sample_idx"].isin(common)]


def performance_summary(returns_bps: pd.DataFrame) -> pd.DataFrame:
    """Per-strategy out-of-sample performance using ``skfolio.measures``.

    ``returns_bps`` is a (T × strategies) frame of per-step portfolio returns
    in bps. Drawdowns are additive (non-compounded) because returns are
    per-step bps on a notional, not a reinvested NAV.
    """
    rows = {}
    for col in returns_bps.columns:
        r = returns_bps[col].dropna().to_numpy(dtype=float)
        if r.size < 2:
            continue
        sd = skm.standard_deviation(r)
        dd = skm.get_drawdowns(r, compounded=False)
        rows[col] = {
            "n": r.size,
            "mean_ret_bps": skm.mean(r),
            "std_ret_bps": sd,
            "realized_var_bps2": skm.variance(r),
            "semi_dev_bps": skm.semi_deviation(r),
            "sharpe_per_step": skm.mean(r) / sd if sd > 0 else np.nan,
            "cvar95_bps": skm.cvar(r, beta=0.95),
            "max_drawdown_bps": skm.max_drawdown(dd),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


# ---------------------------------------------------------------------------
# Statistical comparison (arch / statsmodels)
# ---------------------------------------------------------------------------
def newey_west_lag(t: int) -> int:
    """Newey & West (1994) automatic bandwidth floor(4 (T/100)^(2/9))."""
    return int(np.floor(4.0 * (t / 100.0) ** (2.0 / 9.0)))


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, lags: int | None = None) -> tuple:
    """DM test of equal predictive accuracy, H0: E[L_a - L_b] = 0.

    Implemented as the regression of the loss differential on a constant with
    Newey-West HAC standard errors (statsmodels). Negative statistic ⇒ model A
    has lower loss. Returns ``(mean_diff, dm_stat, p_value_two_sided)``.
    """
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    d = d[np.isfinite(d)]
    if d.size < 3 or np.isclose(np.std(d), 0.0):
        return float(np.mean(d)) if d.size else np.nan, np.nan, np.nan
    lags = newey_west_lag(d.size) if lags is None else lags
    res = sm.OLS(d, np.ones_like(d)).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(res.params[0]), float(res.tvalues[0]), float(res.pvalues[0])


@dataclass
class StatConfig:
    mcs_size: float = 0.10
    reps: int = 1000
    block_size: int | None = None
    bootstrap: str = "stationary"
    seed: int = 0


def _complete_panel(df: pd.DataFrame, name: str) -> pd.DataFrame:
    before = len(df)
    df = df.replace([np.inf, -np.inf], np.nan).dropna(axis=0, how="any")
    if len(df) < before:
        logger.warning(
            "[%s] dropped %d/%d samples with a missing/non-finite loss for at least "
            "one model so that every model is compared on the same samples.",
            name, before - len(df), before,
        )
    return df


def model_confidence_set(losses: pd.DataFrame, cfg: StatConfig) -> pd.DataFrame:
    """Hansen-Lunde-Nason MCS (arch). Returns per-model p-value & inclusion."""
    mcs = MCS(
        losses, size=cfg.mcs_size, reps=cfg.reps, block_size=cfg.block_size,
        method="R", bootstrap=cfg.bootstrap, seed=cfg.seed,
    )
    mcs.compute()
    out = mcs.pvalues.rename(columns={"Pvalue": "mcs_pvalue"})
    out["in_mcs"] = out.index.isin(mcs.included)
    out["mean_loss"] = losses.mean()
    return out.sort_values("mean_loss")


def superior_predictive_ability(
    losses: pd.DataFrame, benchmark: str, cfg: StatConfig
) -> dict:
    """Hansen SPA test, H0: no model beats ``benchmark`` (arch)."""
    others = losses.drop(columns=[benchmark])
    spa = SPA(
        losses[benchmark], others, reps=cfg.reps, block_size=cfg.block_size,
        bootstrap=cfg.bootstrap, seed=cfg.seed,
    )
    spa.compute()
    pv = spa.pvalues
    return {"benchmark": benchmark, "spa_lower": pv["lower"],
            "spa_consistent": pv["consistent"], "spa_upper": pv["upper"]}


def dm_table(losses: pd.DataFrame, reference: str) -> pd.DataFrame:
    rows = []
    for col in losses.columns:
        if col == reference:
            continue
        mean_diff, stat, p = diebold_mariano(losses[col].values, losses[reference].values)
        rows.append({"model": col, "reference": reference, "mean_loss_diff": mean_diff,
                     "dm_stat": stat, "p_value": p})
    return pd.DataFrame(rows).set_index("model").sort_values("dm_stat")


def pivot_losses(records: pd.DataFrame, loss: str, strategies: Iterable[str]) -> pd.DataFrame:
    """(sample × strategy) panel of a single loss from long-format records."""
    wide = records.pivot(index="sample_idx", columns="strategy", values=loss)
    cols = [s for s in strategies if s in wide.columns]
    return wide[cols]


def run_statistical_evaluation(
    records: pd.DataFrame,
    model_names: Sequence[str],
    out_dir: Path,
    cfg: StatConfig | None = None,
    dm_reference: str | None = None,
    backend: str = "r",
) -> dict:
    """Run MCS / SPA / DM on every loss and write CSVs to ``out_dir``.

    ``records`` is long-format with columns ``sample_idx, strategy`` plus one
    column per loss in COV_LOSSES / CORR_LOSSES / PORTFOLIO_LOSSES and
    ``port_ret``. ``ground_truth`` (infeasible oracle) is excluded from all
    tests; ``equal_weight`` is included in the portfolio-loss tests only.
    """
    if backend not in ("r", "python"):
        raise ValueError("backend must be 'r' or 'python'")
    cfg = cfg or StatConfig()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records.to_csv(out_dir / "per_sample_records.csv", index=False)

    model_names = [m for m in model_names if m in set(records["strategy"])]
    results: dict = {"backend": backend, "mcs": {}, "dm": {}, "spa": {}}
    panels = []

    loss_groups = [(l, model_names) for l in COV_LOSSES + CORR_LOSSES]
    loss_groups += [(l, list(model_names) + ["equal_weight"]) for l in PORTFOLIO_LOSSES]

    for loss, strategies in loss_groups:
        if loss not in records.columns:
            continue
        panel = _complete_panel(pivot_losses(records, loss, strategies), loss)
        if panel.shape[1] < 2 or panel.shape[0] < 10:
            logger.info("[%s] skipped: need >=2 models and >=10 complete samples", loss)
            continue
        panel.to_csv(out_dir / f"losses_{loss}.csv")

        panels.append(loss)
        ref = dm_reference if dm_reference in panel.columns else panel.mean().idxmin()
        if backend == "python":
            try:
                mcs = model_confidence_set(panel, cfg)
                mcs.to_csv(out_dir / f"mcs_{loss}.csv")
                results["mcs"][loss] = mcs
            except Exception as exc:
                logger.error("[%s] MCS failed: %s", loss, exc)

            dm = dm_table(panel, ref)
            dm.to_csv(out_dir / f"dm_{loss}.csv")
            results["dm"][loss] = dm

        try:
            results["spa"][loss] = superior_predictive_ability(panel, ref, cfg)
        except Exception as exc:
            logger.error("[%s] SPA failed: %s", loss, exc)

    if backend == "r" and panels:
        script = Path(__file__).with_name("benchmark_eval.R")
        cmd = ["Rscript", str(script), str(out_dir), dm_reference or "", "1",
               str(cfg.mcs_size), str(cfg.reps), str(cfg.block_size or ""), str(cfg.seed), *panels]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        except (FileNotFoundError, subprocess.CalledProcessError) as exc:
            raise RuntimeError(
                "R evaluation failed. Check Rscript and the R packages in README.md "
                "or use --stat_backend python."
            ) from exc
        for loss in panels:
            for test, column in (("mcs", "mean_loss"), ("dm", "dm_stat")):
                table = pd.read_csv(out_dir / f"{test}_{loss}.csv", index_col="model")
                results[test][loss] = table.sort_values(column)

    if results["spa"]:
        pd.DataFrame.from_dict(results["spa"], orient="index").to_csv(out_dir / "spa.csv")

    port = _complete_panel(
        pivot_losses(records, "port_ret", ["ground_truth", *model_names, "equal_weight"]),
        "port_ret",
    )
    perf = performance_summary(port)
    perf.to_csv(out_dir / "performance_summary.csv")
    results["performance"] = perf
    return results


def format_report(results: dict, mcs_size: float) -> str:
    """Human-readable console report of :func:`run_statistical_evaluation`."""
    lines = []
    bar = "=" * 100
    if "performance" in results and not results["performance"].empty:
        lines += [bar, "OUT-OF-SAMPLE PORTFOLIO PERFORMANCE (skfolio.measures, bps per step)", bar,
                  results["performance"].to_string(float_format=lambda x: f"{x:.4g}")]
    method = "R MCS, Tmax" if results.get("backend") == "r" else "arch.bootstrap.MCS, method=R"
    for loss, mcs in results.get("mcs", {}).items():
        lines += ["", bar,
                  f"MODEL CONFIDENCE SET — loss={loss}, alpha={mcs_size:.2f} "
                  f"({method})", bar,
                  mcs.to_string(float_format=lambda x: f"{x:.4g}")]
        if loss in results.get("dm", {}):
            dm = results["dm"][loss]
            ref = dm["reference"].iloc[0] if len(dm) else "-"
            lines += [f"-- Diebold-Mariano vs {ref} (Newey-West HAC; dm_stat<0 ⇒ better than ref)",
                      dm.drop(columns="reference").to_string(float_format=lambda x: f"{x:.4g}")]
        if loss in results.get("spa", {}):
            s = results["spa"][loss]
            lines.append(f"-- Hansen SPA vs {s['benchmark']}: p(consistent)={s['spa_consistent']:.4f}")
    return "\n".join(lines)
