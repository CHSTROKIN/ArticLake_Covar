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
        
        for _, Y in dataloader:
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
            
        return self

    def fit(self, returns: np.ndarray) -> "AverageOracleBaseline":
        # Ignored to maintain interface compatibility with other baselines
        return self

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        original_device = x.device
        batch_size, _, n_assets = x.shape
        
        if self.oracle_R is None:
            self.oracle_R = np.eye(n_assets)
            
        # Repeat the static oracle matrix for every sample in the batch
        preds = np.tile(self.oracle_R, (batch_size, 1, 1))
        return torch.tensor(preds, dtype=torch.float32, device=original_device)


# ==========================================
# 6. Historical Average Baseline (Legal Static Baseline)
# ==========================================
class HistoricalAverageBaseline(AverageOracleBaseline):
    """Unconditional Mean of the Training Set.
    
    Like the Oracle, but perfectly legal. It computes the average target matrix 
    from the TRAIN set, and uses it as a constant prediction for the test set.
    """
    def fit_historical(self, train_dataloader) -> "HistoricalAverageBaseline":
        """Fit on the train dataloader targets."""
        logger.info("Computing Historical Average from train dataloader...")
        # Reuses the oracle fit logic but applied to training data
        return super().fit_oracle(train_dataloader)