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

class LogHuberLoss(nn.Module):
    """Huber loss on log-volatility — robust to outlier samples.

    L = mean( huber( log v_pred - log v_true, delta ) )

    More robust than LogMSE when the dataset contains semi-quiet samples
    whose log-error is large but not informative (噪声主导的样本).
    """

    def __init__(self, delta: float = 1.0, eps: float = 1e-8):
        super().__init__()
        self.delta = delta
        self.eps = eps

    def forward(self, pred_vol: torch.Tensor, target_vol: torch.Tensor) -> torch.Tensor:
        log_pred = torch.log(pred_vol.clamp(min=self.eps))
        log_true = torch.log(target_vol.clamp(min=self.eps))
        return F.huber_loss(log_pred, log_true, delta=self.delta)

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



class OffDiagonalLoss(torch.nn.Module):
    def __init__(self, penalty_weight=10.0):
        super().__init__()
        self.penalty_weight = penalty_weight

    def forward(self, pred, target):
        n_assets = pred.shape[-1]
        off_diag_mask = ~torch.eye(n_assets, dtype=torch.bool, device=pred.device)
        
        pred_off_diag = pred[:, off_diag_mask]
        target_off_diag = target[:, off_diag_mask]
        
        loss = self.penalty_weight * F.mse_loss(pred_off_diag, target_off_diag)
        
        return loss


class FisherZHuberLoss(nn.Module):
    def __init__(self, delta=1.0, penalty_weight=10.0):
        super().__init__()
        self.delta = delta
        self.penalty_weight = penalty_weight

    def forward(self, pred, target):
        n_assets = pred.shape[-1]
        off_diag_mask = ~torch.eye(n_assets, dtype=torch.bool, device=pred.device)
        
        pred_off_diag = pred[:, off_diag_mask]
        target_off_diag = target[:, off_diag_mask]
        
        # Clamp to prevent inf/nan from arctanh (e.g. at -1.0 or 1.0)
        pred_clamped = torch.clamp(pred_off_diag, min=-0.99, max=0.99)
        target_clamped = torch.clamp(target_off_diag, min=-0.99, max=0.99)
        
        # Fisher Z transformation
        pred_z = torch.arctanh(pred_clamped)
        target_z = torch.arctanh(target_clamped)
        
        loss = self.penalty_weight * F.huber_loss(pred_z, target_z, delta=self.delta)
        
        return loss


class SteinLoss(nn.Module):
    def __init__(self, eps=1e-4):
        super().__init__()
        self.eps = eps

    def forward(self, pred, target):
        """
        Stein's loss (Log-Det Divergence):
        L = tr(Sigma^{-1} \hat{Sigma}) - logdet(\hat{Sigma}) + logdet(Sigma) - N
        """
        batch_size, n_assets, _ = pred.shape
        device = pred.device
        
        # Add epsilon to diagonal for numerical stability
        eye = torch.eye(n_assets, dtype=pred.dtype, device=device).expand(batch_size, -1, -1)
        pred_reg = pred + self.eps * eye
        target_reg = target + self.eps * eye
        
        # Inverse of target
        target_inv = torch.inverse(target_reg)
        
        # Matrix multiplication target^{-1} \hat{Sigma}
        # tr(A @ B) = sum(A * B.T) in an element-wise fashion
        trace_term = torch.sum(target_inv * pred_reg.transpose(-1, -2), dim=(-1, -2))
        
        # Log Determinant
        _, logdet_pred = torch.linalg.slogdet(pred_reg)
        _, logdet_target = torch.linalg.slogdet(target_reg)
        
        loss_batch = trace_term - logdet_pred + logdet_target - n_assets
        loss = torch.mean(loss_batch)
        
        return loss
        
class GMVPortfolioLoss(nn.Module):
    """GMV portfolio loss.

    Computes GMV weights from the predicted correlation matrix, then evaluates
    realized portfolio variance against the target correlation matrix.

    L = mean( n * w^T @ C_target @ w )
    where w = C_pred^{-1} @ 1 / (1^T @ C_pred^{-1} @ 1)
    """

    def __init__(self, eps: float = 1e-4, scale_by_n: bool = True):
        super().__init__()
        self.eps = eps
        self.scale_by_n = scale_by_n

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute GMV portfolio variance loss.

        Args:
            pred:   (batch, n, n) predicted correlation matrix
            target: (batch, n, n) realized correlation matrix

        Returns:
            Scalar loss value
        """
        batch_size, n, _ = pred.shape
        device = pred.device
        eye = torch.eye(n, dtype=pred.dtype, device=device).unsqueeze(0)
        diag_idx = torch.arange(n, device=device)

        # Symmetrise and fix diagonal, then regularise
        pred_c = pred.clone()
        pred_c = (pred_c + pred_c.transpose(-1, -2)) * 0.5
        pred_c[:, diag_idx, diag_idx] = 1.0
        pred_reg = pred_c + self.eps * eye

        target_c = target.clone()
        target_c = (target_c + target_c.transpose(-1, -2)) * 0.5
        target_c[:, diag_idx, diag_idx] = 1.0
        target_reg = target_c + self.eps * eye

        # GMV weights: solve pred_reg @ sol = ones, then normalise
        ones = torch.ones(batch_size, n, 1, dtype=pred.dtype, device=device)
        sol = torch.linalg.solve(pred_reg, ones)                              # (batch, n, 1)
        denom = torch.bmm(ones.transpose(1, 2), sol).view(batch_size).clamp(min=self.eps)
        w = sol.squeeze(-1) / denom.unsqueeze(-1)  
        w = torch.clamp(w, min=-5.0, max=5.0)# (batch, n)

        # Realized portfolio variance: w^T @ target_reg @ w
        port_var = torch.bmm(
            w.unsqueeze(1),
            torch.bmm(target_reg, w.unsqueeze(2)),
        ).view(-1)                                                             # (batch,)

        if self.scale_by_n:
            port_var = n * port_var
        return port_var.mean()


class WeightedSumLoss(nn.Module):
    """Weighted sum of N loss functions sharing the (pred, target) -> scalar interface."""

    def __init__(self, components: list):
        """
        Args:
            components: list of (name, module, weight) tuples
        """
        super().__init__()
        names = [n for n, _, _ in components]
        if len(names) != len(set(names)):
            raise ValueError(f"Duplicate loss names in WeightedSumLoss: {names}")
        self._names = names
        self._weights = [w for _, _, w in components]
        self._loss_modules = nn.ModuleDict({n: m for n, m, _ in components})
        self._last_components: dict = {}

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        total = torch.tensor(0.0, device=pred.device, dtype=pred.dtype)
        self._last_components = {}
        for name, weight in zip(self._names, self._weights):
            raw = self._loss_modules[name](pred, target)
            self._last_components[f"loss/{name}"] = raw.item()
            self._last_components[f"loss/{name}_weighted"] = (weight * raw).item()
            total = total + weight * raw
        self._last_components["loss/total"] = total.item()
        return total

    def set_model(self, model: nn.Module) -> None:
        for sub in self._loss_modules.values():
            if hasattr(sub, "set_model"):
                sub.set_model(model)

    def set_vol_target(self, v: torch.Tensor) -> None:
        for sub in self._loss_modules.values():
            if hasattr(sub, "set_vol_target"):
                sub.set_vol_target(v)

    def get_loss_components(self) -> dict:
        return dict(self._last_components)


class PrecisionL1Loss(nn.Module):
    """L1 sparsity penalty on the off-diagonal precision matrix elements.

    Reads model.last_precision_off_diag cached during GraphFactorTransformer.forward().
    Acts as a model regularizer (forward takes the model, not pred/target) — pass it
    to Trainer as model_regularizer, not as the main criterion.
    """

    def __init__(self, lambda_l1: float = 0.01):
        super().__init__()
        self.lambda_l1 = lambda_l1

    def forward(self, model: nn.Module) -> torch.Tensor:
        if not hasattr(model, "last_precision_off_diag"):
            return torch.tensor(0.0, device=next(model.parameters()).device)
        return self.lambda_l1 * torch.mean(torch.abs(model.last_precision_off_diag))


class WeightedOffDiagonalLoss(torch.nn.Module):
    """
    Weighted off-diagonal loss.
    Designed for extremely sparse correlation matrices: when the true off-diagonal
    correlation is large (active regime), assigns a much higher penalty weight,
    forcing the model to learn dynamic transitions rather than collapsing to identity.
    """
    def __init__(self, threshold=0.15, active_weight=20.0, base_weight=1.0):
        super().__init__()
        self.threshold = threshold          # Threshold for the "active" regime
        self.active_weight = active_weight  # Penalty multiplier for mispredicting "active" correlations
        self.base_weight = base_weight      # Penalty multiplier for mispredicting "dead-water (0)" correlations

    def forward(self, pred, target):
        n_assets = pred.shape[-1]
        # Off-diagonal only
        off_diag_mask = ~torch.eye(n_assets, dtype=torch.bool, device=pred.device)

        pred_off_diag = pred[:, off_diag_mask]
        target_off_diag = target[:, off_diag_mask]

        # Element-wise base MSE
        element_mse = (pred_off_diag - target_off_diag) ** 2

        # Core logic: dynamically build the weight matrix.
        # If |true correlation| > 0.15, apply 20x loss weight.
        weights = torch.where(
            torch.abs(target_off_diag) > self.threshold,
            torch.tensor(self.active_weight, dtype=pred.dtype, device=pred.device),
            torch.tensor(self.base_weight, dtype=pred.dtype, device=pred.device)
        )

        # Apply weights to MSE
        weighted_loss = (element_mse * weights).mean()

        return weighted_loss


class EigenvalueBarrierLoss(nn.Module):
    """Hinge barrier on minimum eigenvalue of predicted correlation matrix.

    Penalises samples where the minimum eigenvalue of the predicted matrix
    falls below `tau`, encouraging a well-conditioned positive-definite output.

    L = mean(relu(tau - lambda_min(pred)))
    """

    def __init__(self, tau: float = 0.05):
        super().__init__()
        self.tau = tau

    def forward(self, pred: torch.Tensor, _target: torch.Tensor) -> torch.Tensor:
        eigvals = torch.linalg.eigvalsh(pred)  # (batch, n), ascending order
        min_eigvals = eigvals[:, 0]             # (batch,)
        return torch.mean(F.relu(self.tau - min_eigvals))


class QLikeLoss(nn.Module):
    """Quasi-Likelihood (QLIKE) loss for per-asset variance prediction.

    L = mean( v_true² / v_pred² - log(v_true² / v_pred²) - 1 )

    Inputs are volatilities (std-dev units, not variance); squaring is done
    internally. Strictly proper scoring rule for variance forecasts (Patton 2011).
    Scale-invariant across assets with different vol levels.
    """

    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, pred_vol: torch.Tensor, target_vol: torch.Tensor) -> torch.Tensor:
        pred_var = pred_vol.pow(2).clamp(min=self.eps)
        target_var = target_vol.pow(2).clamp(min=self.eps)
        ratio = target_var / pred_var
        return (ratio - torch.log(ratio) - 1.0).mean()


class DualMatrixLoss(nn.Module):
    """Joint loss for GraphTransformerDual combining three terms:

    1. Task loss     — MSE between predicted and target correlation matrix.
    2. Consistency   — forces C @ P ≈ I (correlation × precision = identity).
    3. Sparsity      — L1 penalty on off-diagonal precision entries to encourage
                       a sparse conditional independence structure.

    Usage: build the loss first, then bind the model before training starts:
        criterion = DualMatrixLoss(...)
        criterion.set_model(model)

    During forward(), GraphTransformerDual caches last_pred_prec so this loss
    can read it without modifying the Trainer or changing any signature.
    If no model is bound (or the model has no cached precision), the loss falls
    back to the task MSE only.
    """

    def __init__(self, lambda_sparse: float = 1e-3, beta_consist: float = 1.0):
        """
        Args:
            lambda_sparse: Weight for the off-diagonal L1 sparsity penalty.
            beta_consist:  Weight for the C @ P ≈ I consistency penalty.
        """
        super().__init__()
        self.lambda_sparse = lambda_sparse
        self.beta_consist = beta_consist
        self._model_ref = None
        self._last_components: dict = {}

    def set_model(self, model: nn.Module) -> None:
        """Bind the model so this loss can read model.last_pred_prec."""
        self._model_ref = model

    def forward(self, pred_corr: torch.Tensor, target_corr: torch.Tensor) -> torch.Tensor:
        b, n, _ = pred_corr.shape
        device = pred_corr.device

        # Task loss: MSE on the full correlation matrix
        loss_task = F.mse_loss(pred_corr, target_corr)
        self._last_components = {"loss/task_mse": loss_task.item()}

        # Fetch cached precision from the dual model; degrade gracefully if absent
        pred_prec = None
        if self._model_ref is not None and hasattr(self._model_ref, "last_pred_prec"):
            pred_prec = self._model_ref.last_pred_prec

        if pred_prec is None:
            self._last_components["loss/total"] = loss_task.item()
            return loss_task

        # Consistency loss: C @ P should approximate the identity matrix
        I = torch.eye(n, device=device).unsqueeze(0).expand(b, -1, -1)
        identity_approx = torch.bmm(pred_corr, pred_prec)
        loss_consist = F.mse_loss(identity_approx, I)

        # Sparsity loss: L1 on off-diagonal precision elements
        off_diag_mask = (1.0 - torch.eye(n, device=device)).unsqueeze(0)
        loss_sparse = torch.sum(torch.abs(pred_prec * off_diag_mask)) / b

        total = loss_task + self.beta_consist * loss_consist + self.lambda_sparse * loss_sparse

        self._last_components.update({
            "loss/consist":        loss_consist.item(),
            "loss/sparse":         loss_sparse.item(),
            "loss/total":          total.item(),
        })
        return total

    def get_loss_components(self) -> dict:
        return dict(self._last_components)


class LogMSELoss(nn.Module):
    """MSE loss on log-volatility.

    L = mean( (log v_pred - log v_true)² )

    Symmetric and easy to interpret as percent error in log-vol.
    Use as a simpler alternative to QLikeLoss during debugging.
    """

    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, pred_vol: torch.Tensor, target_vol: torch.Tensor) -> torch.Tensor:
        log_pred = torch.log(pred_vol.clamp(min=self.eps))
        log_true = torch.log(target_vol.clamp(min=self.eps))
        return F.mse_loss(log_pred, log_true)


class VolRMSELoss(nn.Module):
    """RMSE loss on volatility values.

    L = sqrt( mean( (v_pred - v_true)^2 ) )

    Squares errors before averaging, strongly penalising large deviations.
    Useful for detecting catastrophic tail mispredictions ("black swan" sensitivity).
    """

    def forward(self, pred_vol: torch.Tensor, target_vol: torch.Tensor) -> torch.Tensor:
        return torch.sqrt(F.mse_loss(pred_vol, target_vol))


class VolMAELoss(nn.Module):
    """MAE loss on volatility values.

    L = mean( |v_pred - v_true| )

    Linear penalty: robust to outliers, reflects day-to-day forecast stability.
    """

    def forward(self, pred_vol: torch.Tensor, target_vol: torch.Tensor) -> torch.Tensor:
        return F.l1_loss(pred_vol, target_vol)


class FullCovGMVLoss(nn.Module):
    """True GMV portfolio loss using the full predicted covariance matrix.

    Requires a joint model (e.g. GraphTransformerJoint) that caches
    last_pred_var after each forward pass.  The Trainer must call
    set_vol_target(V) with the realized volatility batch before computing
    the loss each step.

    Σ_pred   = diag(σ_pred) @ R_pred   @ diag(σ_pred)
    Σ_target = diag(σ_true) @ R_target @ diag(σ_true)

    w = Σ_pred⁻¹ 1 / (1ᵀ Σ_pred⁻¹ 1)      (GMV weights)
    L = mean( n · wᵀ Σ_target w )           (realized portfolio variance)

    Falls back to GMV on correlation only when vol targets are unavailable.

    Usage:
        loss = FullCovGMVLoss()
        loss.set_model(model)                # bind once before training
        # inside each train step:
        loss.set_vol_target(V)               # called by Trainer automatically
        l = loss(pred_corr, target_corr)
    """

    def __init__(self, eps: float = 1e-4, scale_by_n: bool = True):
        super().__init__()
        self.eps = eps
        self.scale_by_n = scale_by_n
        self._model_ref = None
        self._v_target = None
        self._last_components: dict = {}

    def set_model(self, model: nn.Module) -> None:
        self._model_ref = model

    def set_vol_target(self, v: torch.Tensor) -> None:
        """Called by Trainer with the realized volatility batch (b, n)."""
        self._v_target = v

    def forward(self, pred_corr: torch.Tensor, target_corr: torch.Tensor) -> torch.Tensor:
        b, n, _ = pred_corr.shape
        device = pred_corr.device
        eye = torch.eye(n, dtype=pred_corr.dtype, device=device).unsqueeze(0)
        diag_idx = torch.arange(n, device=device)

        # Determine whether full covariance mode is available
        sigma_pred = None
        sigma_true = None
        if (
            self._model_ref is not None
            and hasattr(self._model_ref, "last_pred_var")
            and self._v_target is not None
        ):
            sigma_pred = self._model_ref.last_pred_var          # (b, n)
            sigma_true = self._v_target.to(dtype=pred_corr.dtype)  # (b, n)

        if sigma_pred is not None:
            # Full covariance: Σ = diag(σ) @ R @ diag(σ)
            Sigma_pred = sigma_pred.unsqueeze(2) * pred_corr * sigma_pred.unsqueeze(1)
            Sigma_target = sigma_true.unsqueeze(2) * target_corr * sigma_true.unsqueeze(1)

            # Symmetrize and regularize
            Sigma_pred = (Sigma_pred + Sigma_pred.transpose(-1, -2)) * 0.5
            Sigma_pred[:, diag_idx, diag_idx] = sigma_pred ** 2
            Sigma_pred_reg = Sigma_pred + self.eps * eye

            Sigma_target = (Sigma_target + Sigma_target.transpose(-1, -2)) * 0.5
            Sigma_target[:, diag_idx, diag_idx] = sigma_true ** 2
            Sigma_target_reg = Sigma_target + self.eps * eye
        else:
            # Fallback: GMV on correlation only (same as GMVPortfolioLoss)
            pred_c = (pred_corr + pred_corr.transpose(-1, -2)) * 0.5
            pred_c[:, diag_idx, diag_idx] = 1.0
            Sigma_pred_reg = pred_c + self.eps * eye

            target_c = (target_corr + target_corr.transpose(-1, -2)) * 0.5
            target_c[:, diag_idx, diag_idx] = 1.0
            Sigma_target_reg = target_c + self.eps * eye

        # GMV weights from predicted covariance
        ones = torch.ones(b, n, 1, dtype=pred_corr.dtype, device=device)
        sol = torch.linalg.solve(Sigma_pred_reg, ones)                    # (b, n, 1)
        denom = torch.bmm(ones.transpose(1, 2), sol).view(b).clamp(min=self.eps)
        w = sol.squeeze(-1) / denom.unsqueeze(-1)                         # (b, n)
        w = torch.clamp(w, min=-10.0, max=10.0)

        # Realized portfolio variance
        port_var = torch.bmm(
            w.unsqueeze(1),
            torch.bmm(Sigma_target_reg, w.unsqueeze(2)),
        ).view(-1)  # (b,)

        if self.scale_by_n:
            port_var = n * port_var

        # Normalize by mean per-asset target variance so loss stays O(1) regardless
        # of vol scale (intraday σ² ≈ 1e-6 would otherwise dwarf other O(1) losses).
        # After normalization: loss ≈ n·w^T Σ_target w / avg_var, which is O(1) for
        # equal weights and dimensionless (ratio of portfolio var to average asset var).
        avg_var = torch.diagonal(Sigma_target_reg, dim1=-2, dim2=-1).mean().clamp(min=self.eps)
        loss = port_var.mean() / avg_var

        self._last_components = {"loss/FullCovGMV": loss.item()}
        return loss

    def get_loss_components(self) -> dict:
        return dict(self._last_components)


class VolAuxLoss(nn.Module):
    """Auxiliary per-asset volatility loss for joint models (e.g. GraphTransformerJoint).

    Reads model.last_pred_var (b, n) cached during model.forward(), and compares
    it against realized per-asset volatility set via set_vol_target(V).

    Follows the same out-of-band setter pattern as FullCovGMVLoss so it composes
    cleanly inside WeightedSumLoss without changing any training loop signatures.

    If the model has not cached last_pred_var or vol target is not set, returns 0
    gracefully (safe for non-joint models).

    Args:
        inner_loss: Any loss with forward(pred_vol, target_vol) -> scalar,
                    e.g. QLikeLoss(), LogMSELoss(), VolRMSELoss(), VolMAELoss()
    """

    def __init__(self, inner_loss: nn.Module):
        super().__init__()
        self.inner_loss = inner_loss
        self._model_ref = None
        self._v_target = None
        self._last_components: dict = {}

    def set_model(self, model: nn.Module) -> None:
        self._model_ref = model

    def set_vol_target(self, v: torch.Tensor) -> None:
        self._v_target = v

    def forward(self, pred_corr: torch.Tensor, target_corr: torch.Tensor) -> torch.Tensor:
        if (
            self._model_ref is None
            or not hasattr(self._model_ref, "last_pred_var")
            or self._v_target is None
        ):
            return torch.tensor(0.0, device=pred_corr.device, dtype=pred_corr.dtype)

        pred_vol = self._model_ref.last_pred_var                       # (b, n)
        target_vol = self._v_target.to(dtype=pred_corr.dtype)         # (b, n)
        loss = self.inner_loss(pred_vol, target_vol)
        self._last_components = {"loss/vol_aux": loss.item()}
        return loss

    def get_loss_components(self) -> dict:
        return dict(self._last_components)