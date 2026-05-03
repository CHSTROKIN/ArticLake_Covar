import torch
import numpy as np
import logging

logger = logging.getLogger(__name__)

# ==========================================
# 5. Average Oracle Baseline (Theoretical Bound)
# ==========================================
class AverageOracleBaseline:
    """Average Oracle (Theoretical Upper Bound for Static Models).
    
    This model peeks into the FUTURE (the test set) to compute the global average 
    of all true target correlation matrices. Its MSE represents the variance of the 
    test set. Any dynamic model MUST beat this to prove it's learning useful signals.
    """
    def __init__(self):
        self.oracle_R = None

    def fit_oracle(self, dataloader) -> "AverageOracleBaseline":
        """Fit directly on the targets (Y) of the evaluation dataloader."""
        logger.info("Computing Average Oracle from target dataloader...")
        sum_Y = None
        count = 0
        
        for _, Y, *_ in dataloader:
            Y_np = Y.cpu().numpy() if Y.is_cuda else Y.numpy()
            if sum_Y is None:
                sum_Y = np.sum(Y_np, axis=0)
            else:
                sum_Y += np.sum(Y_np, axis=0)
            count += Y_np.shape[0]
            
        if count > 0:
            self.oracle_R = sum_Y / count
            # Ensure it remains a valid correlation matrix physically
            self.oracle_R = (self.oracle_R + self.oracle_R.T) / 2.0
            np.fill_diagonal(self.oracle_R, 1.0)
            self.oracle_R = np.clip(self.oracle_R, -0.9999, 0.9999)
            logger.info(f"Fitted on {count} samples; mean off-diagonal magnitude: {np.abs(self.oracle_R - np.eye(self.oracle_R.shape[0])).mean():.4f}")
        else:
            logger.warning(
                "fit_oracle: dataloader yielded 0 batches — oracle_R not fitted. "
                "predict() will fall back to identity matrix. "
                "Check that the dataloader date range has sufficient data."
            )

        return self

    def fit(self, returns: np.ndarray) -> "AverageOracleBaseline":
        # Ignored to maintain interface compatibility with other baselines
        return self

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        if isinstance(x, torch.Tensor):
            n_assets = x.shape[-1] if x.dim() == 4 else x.shape[2]
        else:
            n_assets = x.shape[2]

        if self.oracle_R is None:
            self.oracle_R = np.eye(n_assets)

        arr = np.tile(self.oracle_R, (batch_size, 1, 1)).astype(np.float32)
        return torch.from_numpy(arr)


# ==========================================
# 6. Historical Average Baseline (Legal Static Baseline)
# ==========================================
class HistoricalAverageBaseline(AverageOracleBaseline):
    """Historical average using HY correlation targets from the train dataloader (Y).

    Computes the mean of all HY correlation matrices in the training set.
    This is the 'legal' static baseline that averages pre-computed HY estimates.
    """
    def fit(self, train_dataloader) -> "HistoricalAverageBaseline":
        logger.info("Computing HistAvgHY from train dataloader (HY targets)...")
        return super().fit_oracle(train_dataloader)

    # Keep legacy name for backward compatibility
    def fit_historical(self, train_dataloader) -> "HistoricalAverageBaseline":
        return self.fit(train_dataloader)


class HistoricalBasicBaseline(AverageOracleBaseline):
    """Historical average using sample covariance estimated from raw bar log-returns.

    Computes np.cov() over the full training return series and normalises to a
    correlation matrix. Does not use HY tick-level estimates.
    """
    def fit(self, returns: np.ndarray) -> "HistoricalBasicBaseline":
        logger.info(f"Computing HistAvgBasic from training returns, shape={returns.shape}...")
        active = np.where(returns.std(axis=0) > 0)[0]
        n = returns.shape[1]
        corr = np.eye(n)
        if len(active) >= 2:
            sub = returns[:, active]
            cov = np.cov(sub.T)
            std = np.sqrt(np.diag(cov))
            std = np.where(std == 0, 1.0, std)
            sub_corr = cov / np.outer(std, std)
            np.fill_diagonal(sub_corr, 1.0)
            sub_corr = np.clip(sub_corr, -0.9999, 0.9999)
            for ii, i in enumerate(active):
                for jj, j in enumerate(active):
                    corr[i, j] = sub_corr[ii, jj]
        self.oracle_R = corr
        logger.info(f"HistAvgBasic fitted; mean off-diagonal magnitude: {np.abs(corr - np.eye(n)).mean():.4f}")
        return self

    # Keep legacy name for backward compatibility
    def fit_from_returns(self, returns: np.ndarray) -> "HistoricalBasicBaseline":
        return self.fit(returns)


# ==========================================
# 7. Previous-Day HY Baseline (Lag-1 Rolling)
# ==========================================
class PreviousDayHYBaseline:
    """Predicts next period's correlation as the most recently observed HY estimate.

    On the first sample (no history yet) falls back to the identity matrix.
    Call update(corr) after each sample to advance the internal state.
    """

    def __init__(self):
        self._last_corr = None

    def predict(self, x) -> torch.Tensor:
        batch = x.shape[0]
        n = x.shape[-1] if (isinstance(x, torch.Tensor) and x.dim() == 3) else x.shape[-1]
        if self._last_corr is None:
            mat = torch.eye(n, dtype=torch.float32)
        else:
            mat = torch.as_tensor(self._last_corr, dtype=torch.float32)
        return mat.unsqueeze(0).expand(batch, -1, -1)

    def update(self, corr: np.ndarray) -> None:
        self._last_corr = corr.copy()


# ==========================================
# 8. Identity Baseline (Inverse Risk / Equal Vol)
# ==========================================
class IdentityBaseline:
    """Always predicts the identity correlation matrix.

    Equivalent to assuming all assets have equal and uncorrelated volatility.
    Serves as the simplest possible covariance model (inverse-risk weighting).
    """

    def predict(self, x) -> torch.Tensor:
        batch = x.shape[0]
        n = x.shape[-1] if (isinstance(x, torch.Tensor) and x.dim() == 3) else x.shape[-1]
        return torch.eye(n, dtype=torch.float32).unsqueeze(0).expand(batch, -1, -1)