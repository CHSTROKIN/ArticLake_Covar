"""Loss functions for Neural Covariance Cleaning training.

Implements the portfolio variance loss described in Bongiorno et al. (2026):
    L = n * w^T Sigma_out w

where:
    - n is the number of assets (dimensional scaling factor)
    - w is the GMV portfolio weight vector
    - Sigma_out is the out-of-sample realized covariance matrix
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple
import logging

logger = logging.getLogger(__name__)


class PortfolioVarianceLoss(nn.Module):
    """Portfolio variance loss for end-to-end covariance estimation.

    Directly optimizes the out-of-sample realized portfolio variance,
    which is the true objective for Global Minimum Variance portfolios.

    L = n * w^T Sigma_out w

    where Sigma_out is the realized covariance matrix from the forward period,
    w is the GMV weight vector computed from the predicted inverse covariance.
    """

    def __init__(self, scale_by_n: bool = True):
        """Initialize portfolio variance loss.

        Args:
            scale_by_n: Whether to scale the loss by number of assets.
                       When True, loss is dimensionally normalized.
        """
        super().__init__()
        self.scale_by_n = scale_by_n

    def forward(
        self,
        weights: torch.Tensor,
        realized_cov: torch.Tensor,
    ) -> torch.Tensor:
        """Compute portfolio variance loss.

        Args:
            weights: GMV portfolio weights of shape (batch, n_assets)
            realized_cov: Out-of-sample realized covariance matrix of shape (batch, n, n)

        Returns:
            Scalar loss value
        """
        batch_size, n = weights.shape

        # w^T Sigma_out w for each sample in batch
        # weights: (batch, n), realized_cov: (batch, n, n)
        # (batch, 1, n) @ (batch, n, n) @ (batch, n, 1) -> (batch, 1, 1)
        w = weights.unsqueeze(1)  # (batch, 1, n)
        port_var = torch.bmm(w, torch.bmm(realized_cov, w.transpose(1, 2)))  # (batch, 1, 1)
        port_var = port_var.squeeze()  # (batch,)

        # Scale by number of assets (dimensional normalization)
        if self.scale_by_n:
            port_var = n * port_var

        # Mean over batch
        loss = port_var.mean()
        return loss


class CombinedCovarianceLoss(nn.Module):
    """Combined loss: portfolio variance + auxiliary regularization terms.

    Optionally adds:
        - MSE on off-diagonal correlation elements (for stability)
        - Eigenvalue spread regularization
        - Weight L2 regularization (to reduce turnover)
    """

    def __init__(
        self,
        port_var_weight: float = 1.0,
        corr_mse_weight: float = 0.1,
        eigenvalue_reg_weight: float = 0.0,
        weight_reg_weight: float = 0.0,
        scale_by_n: bool = True,
    ):
        """Initialize combined loss.

        Args:
            port_var_weight: Weight for portfolio variance loss.
            corr_mse_weight: Weight for correlation MSE auxiliary loss.
            eigenvalue_reg_weight: Weight for eigenvalue spread regularization.
            weight_reg_weight: Weight for weight L2 regularization.
            scale_by_n: Whether to scale portfolio variance by n.
        """
        super().__init__()
        self.port_var_weight = port_var_weight
        self.corr_mse_weight = corr_mse_weight
        self.eigenvalue_reg_weight = eigenvalue_reg_weight
        self.weight_reg_weight = weight_reg_weight

        self.port_var_loss = PortfolioVarianceLoss(scale_by_n=scale_by_n)

    def forward(
        self,
        weights: torch.Tensor,
        realized_cov: torch.Tensor,
        pred_corr: torch.Tensor,
        target_corr: torch.Tensor,
        eigenvalues: torch.Tensor,
    ) -> Tuple[torch.Tensor, dict]:
        """Compute combined loss.

        Args:
            weights: GMV portfolio weights (batch, n)
            realized_cov: Out-of-sample realized covariance (batch, n, n)
            pred_corr: Predicted correlation matrix (batch, n, n)
            target_corr: Target correlation matrix (batch, n, n)
            eigenvalues: Cleaned inverse eigenvalues (batch, n)

        Returns:
            Tuple of (total_loss, loss_components_dict)
        """
        # Portfolio variance loss (primary)
        port_var = self.port_var_loss(weights, realized_cov)

        # Correlation MSE (auxiliary, helps stabilize training)
        n_assets = pred_corr.shape[-1]
        off_diag_mask = ~torch.eye(n_assets, dtype=torch.bool, device=pred_corr.device)
        corr_mse = F.mse_loss(
            pred_corr[:, off_diag_mask], target_corr[:, off_diag_mask]
        )

        # Eigenvalue spread regularization (encourages well-conditioned spectrum)
        # Penalize extreme eigenvalue ratios
        eigen_max = eigenvalues.max(dim=-1)[0]  # (batch,)
        eigen_min = eigenvalues.min(dim=-1)[0]  # (batch,)
        eigen_ratio = (eigen_max / eigen_min.clamp(min=1e-8)).mean()
        eigenvalue_reg = eigen_ratio

        # Weight L2 regularization (turnover penalty)
        weight_reg = (weights ** 2).mean()

        # Total loss
        total = (
            self.port_var_weight * port_var
            + self.corr_mse_weight * corr_mse
            + self.eigenvalue_reg_weight * eigenvalue_reg
            + self.weight_reg_weight * weight_reg
        )

        loss_components = {
            "total": total.item(),
            "portfolio_variance": port_var.item(),
            "correlation_mse": corr_mse.item(),
            "eigenvalue_reg": eigenvalue_reg.item(),
            "weight_reg": weight_reg.item(),
        }

        return total, loss_components


class FrobeniusCovarianceLoss(nn.Module):
    """Frobenius norm loss for covariance matrix prediction.

    This is a traditional loss for comparison purposes only - not recommended
    as the primary loss for portfolio optimization.

    L = ||Sigma_pred - Sigma_true||_F^2
    """

    def __init__(self):
        super().__init__()

    def forward(
        self,
        pred_cov: torch.Tensor,
        true_cov: torch.Tensor,
    ) -> torch.Tensor:
        """Compute Frobenius covariance loss.

        Args:
            pred_cov: Predicted covariance (batch, n, n)
            true_cov: True covariance (batch, n, n)

        Returns:
            Scalar loss value
        """
        return F.mse_loss(pred_cov, true_cov)