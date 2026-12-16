"""Per-bar volatility forecasts in outright basis points."""

import numpy as np
import torch

from artic_lake.data.constants import CH0_INPUT_SCALE


def outright_returns(x: torch.Tensor, reconstruction: np.ndarray) -> np.ndarray:
    """Decode one mixed window, with or without an explicit feature axis."""
    channel = x[0, ..., 0] if x.ndim == 4 else x[0]
    return (channel.cpu().numpy() * CH0_INPUT_SCALE) @ reconstruction.T


@torch.no_grad()
def forecast_volatility(mode, x, returns, realized, predictor=None, joint=None):
    """Use realized volatility exclusively in the explicit oracle mode."""
    if mode == "oracle":
        return realized.copy()
    if mode == "joint_variance_predictor":
        joint.predict(x)
        return joint.last_pred_var.cpu().numpy()[0].clip(min=1e-8)

    if len(returns) < 2:
        raise ValueError("Historical volatility requires at least two bars")
    historical = returns.std(axis=0, ddof=1)
    if mode == "historical":
        # Do not turn an unobserved contract into a risk-free investment.
        live = np.isfinite(historical) & (historical > 1e-8)
        if not live.any():
            raise ValueError("No active assets in the historical window")
        return np.where(live, historical, historical[live].max())
    if mode == "variance_predictor":
        forecast = predictor.predict(x).cpu().numpy()[0]
        return np.where(historical < 1e-4, historical, forecast).clip(min=1e-8)
    raise ValueError(f"Unknown volatility mode: {mode}")
