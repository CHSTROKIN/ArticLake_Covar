"""Original NumPy losses for reproducing earlier backtests."""

import numpy as np


def get_frob_err(pred_c, true_c):
    # Frobenius norm of the prediction error vs. the target matrix.
    return np.linalg.norm(pred_c - true_c, ord="fro")


def get_rmse_err(pred_c, true_c):
    mask = ~np.eye(pred_c.shape[0], dtype=bool)
    return np.sqrt(np.mean((pred_c[mask] - true_c[mask]) ** 2))


def get_mae_err(pred_c, true_c):
    # Mean Absolute Error over off-diagonal entries vs. the target.
    # Uses the same off-diagonal mask as get_rmse_err so the two are
    # directly comparable (guaranteeing RMSE >= MAE on the same elements).
    mask = ~np.eye(pred_c.shape[0], dtype=bool)
    return np.mean(np.abs(pred_c[mask] - true_c[mask]))


def get_qlike(pred_c, true_c):
    """Multivariate QLIKE (Quasi-Likelihood) loss.

    L(H, Sigma) = tr(H^-1 Sigma) - log|H^-1 Sigma| - N, where H is the
    forecast (pred_c) and Sigma the realized target (true_c). It is >= 0 and
    equals 0 iff H == Sigma. Both matrices are symmetrized and regularized
    with a trace-scaled jitter so near-singular realized covariances do not
    blow the loss up to +/-inf.
    """
    n = pred_c.shape[0]
    H = 0.5 * (pred_c + pred_c.T)
    S = 0.5 * (true_c + true_c.T)
    jitter_h = 1e-10 * (np.trace(H) / n + 1e-16)
    jitter_s = 1e-10 * (np.trace(S) / n + 1e-16)
    H = H + jitter_h * np.eye(n)
    S = S + jitter_s * np.eye(n)
    try:
        X = np.linalg.solve(H, S)              # H^-1 Sigma
        trace_term = np.trace(X)
        _, logdet_h = np.linalg.slogdet(H)
        _, logdet_s = np.linalg.slogdet(S)
        return float(trace_term - (logdet_s - logdet_h) - n)
    except np.linalg.LinAlgError:
        return np.nan


def correlation_losses(pred, true):
    return {"frob_err": get_frob_err(pred, true), "rmse_err": get_rmse_err(pred, true),
            "mae_err": get_mae_err(pred, true)}


def covariance_losses(pred, true):
    losses = {"cov_" + k: v for k, v in correlation_losses(pred, true).items()}
    losses["cov_qlike"] = get_qlike(pred, true)
    return losses
