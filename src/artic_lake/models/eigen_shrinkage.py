"""Learned eigenvalue shrinkage for predicted covariance matrices.

A small network that maps the *predicted* covariance spectrum to a *cleaned*
spectrum, keeping the predicted matrix's eigenvectors fixed (a rotationally
invariant estimator). It is trained offline on (predicted, oracle) eigenvalue
pairs exported by ``scripts/export_cov_pairs.py``.

Design notes
------------
- Each output eigenvalue is produced as a *multiplicative log-correction* of the
  corresponding input eigenvalue: ``λ_clean = λ_pred · exp(δ)`` with
  ``δ = max_log_scale · tanh(head(...))``. At initialisation δ ≈ 0, so the net
  starts as the identity map and learns a correction — exactly the spirit of
  "enhanced shrinkage". This also guarantees positivity. The same log-space
  trick is used by VariancePredictor.
- Each eigenvalue is featurised with global context (its log value, its rank,
  its ratio to the mean eigenvalue, and the log-trace) so the correction for one
  eigenvalue can depend on the whole spectrum — essential for shrinkage, where
  the bulk edge governs how much each eigenvalue should move.
- The companion module ``EigenvalueCleanerBiLSTM`` in neural_cov_cleaner.py is a
  related in-model RIE block; this class is a standalone, separately-trainable
  shrinkage estimator that consumes a fixed predicted spectrum.
"""

from typing import Tuple

import torch
import torch.nn as nn


def _featurise(lam: torch.Tensor) -> torch.Tensor:
    """Build per-eigenvalue context features from a spectrum.

    Args:
        lam: (B, n) positive eigenvalues, sorted descending.
    Returns:
        (B, n, 4) features: [log λ, rank/n, λ/mean(λ), log(trace)].
    """
    b, n = lam.shape
    lam_c = lam.clamp_min(1e-12)
    log_lam = torch.log(lam_c)
    rank = torch.arange(n, device=lam.device, dtype=lam.dtype).expand(b, n) / max(n - 1, 1)
    mean = lam_c.mean(dim=1, keepdim=True)
    ratio = lam_c / mean
    log_trace = torch.log(lam_c.sum(dim=1, keepdim=True)).expand(b, n)
    return torch.stack([log_lam, rank, ratio, log_trace], dim=-1)


class EigenShrinkageNet(nn.Module):
    """Maps a predicted covariance spectrum to a cleaned spectrum.

    Input/output: (B, n_eig) eigenvalues, sorted DESCENDING.
    """

    N_FEAT = 4

    def __init__(
        self,
        n_eig: int = 20,
        hidden: int = 64,
        mode: str = "mlp",
        preserve_trace: bool = False,
        max_log_scale: float = 3.0,
    ):
        super().__init__()
        assert mode in ("mlp", "lstm"), f"mode must be mlp|lstm, got {mode}"
        self.n_eig = n_eig
        self.hidden = hidden
        self.mode = mode
        self.preserve_trace = preserve_trace
        self.max_log_scale = max_log_scale

        if mode == "mlp":
            self.net = nn.Sequential(
                nn.Linear(n_eig * self.N_FEAT, hidden),
                nn.GELU(),
                nn.Linear(hidden, hidden),
                nn.GELU(),
                nn.Linear(hidden, n_eig),
            )
        else:  # lstm
            self.lstm = nn.LSTM(
                input_size=self.N_FEAT,
                hidden_size=hidden,
                batch_first=True,
                bidirectional=True,
            )
            self.head = nn.Linear(2 * hidden, 1)

        # Zero-init the final layer so δ ≈ 0 → identity map at start.
        last = self.net[-1] if mode == "mlp" else self.head
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def forward(self, lam: torch.Tensor) -> torch.Tensor:
        """lam: (B, n_eig) descending eigenvalues → cleaned (B, n_eig)."""
        feats = _featurise(lam)  # (B, n, 4)
        if self.mode == "mlp":
            raw = self.net(feats.reshape(feats.shape[0], -1))  # (B, n)
        else:
            h, _ = self.lstm(feats)        # (B, n, 2H)
            raw = self.head(h).squeeze(-1)  # (B, n)

        delta = self.max_log_scale * torch.tanh(raw)
        lam_clean = lam.clamp_min(1e-12) * torch.exp(delta)

        if self.preserve_trace:
            scale = lam.sum(dim=1, keepdim=True) / lam_clean.sum(dim=1, keepdim=True).clamp_min(1e-12)
            lam_clean = lam_clean * scale
        return lam_clean

    def get_config(self) -> dict:
        return {
            "name": "EigenShrinkageNet",
            "n_eig": self.n_eig,
            "hidden": self.hidden,
            "mode": self.mode,
            "preserve_trace": self.preserve_trace,
            "max_log_scale": self.max_log_scale,
        }


def apply_eigen_shrinkage(
    Sigma_pred: torch.Tensor, model: EigenShrinkageNet
) -> torch.Tensor:
    """Clean a predicted covariance by replacing its eigenvalues.

    Keeps the eigenvectors of Σ_pred and substitutes model-cleaned eigenvalues.

    Args:
        Sigma_pred: (B, n, n) symmetric PSD predicted covariance(s).
        model: a trained EigenShrinkageNet.
    Returns:
        (B, n, n) symmetric cleaned covariance.
    """
    single = Sigma_pred.dim() == 2
    if single:
        Sigma_pred = Sigma_pred.unsqueeze(0)

    lam_asc, Q = torch.linalg.eigh(Sigma_pred)        # ascending
    lam_desc = lam_asc.flip(-1)                       # model expects descending
    lam_clean_desc = model(lam_desc)
    lam_clean_asc = lam_clean_desc.flip(-1)           # back to eigh order

    Sigma_clean = Q @ torch.diag_embed(lam_clean_asc) @ Q.transpose(-1, -2)
    Sigma_clean = 0.5 * (Sigma_clean + Sigma_clean.transpose(-1, -2))
    return Sigma_clean.squeeze(0) if single else Sigma_clean
