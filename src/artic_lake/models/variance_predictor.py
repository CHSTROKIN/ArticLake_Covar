"""Variance predictor model for per-asset volatility forecasting."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from artic_lake.models.base import BaseModel


class VariancePredictor(nn.Module):
    """Predicts per-asset realized volatility from a lookback window.

    Mirrors GraphTransformer's per-asset LSTM encoder but replaces the
    pairwise attention grid and Cholesky decoder with a lightweight
    per-asset MLP head. Output is strictly positive via softplus.

    Input:  (batch, window, n_assets, n_features)  [4-D multi-feature]
            or (batch, window, n_assets)             [3-D returns-only]
    Output: (batch, n_assets) — predicted volatility in log-return units,
            matching the V_data targets produced by DataProcessor.
    """

    def __init__(
        self,
        n_metals: int,
        n_tenors: int,
        window_size: int,
        d_model: int = 64,
        n_features: int = 4,
        device: str = "cuda",
    ):
        super().__init__()
        self.n_metals = n_metals
        self.n_tenors = n_tenors
        self.n_assets = n_metals * n_tenors
        self.window_size = window_size
        self.d_model = d_model
        self.n_features = n_features  # required: checked by Trainer._prepare_input
        self.device = device

        self.time_encoder = nn.LSTM(
            input_size=n_features,
            hidden_size=d_model,
            num_layers=1,
            batch_first=True,
        )
        self.metal_emb = nn.Embedding(n_metals, d_model)
        self.tenor_emb = nn.Embedding(n_tenors, d_model)

        self.vol_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2), 
            nn.GELU(),
            nn.Dropout(p=0.3),
            nn.Linear(d_model // 2, 1),
        )
        self.dropout = nn.Dropout(p=0.3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Accept 3-D input (returns-only) by unsqueezing feature dim
        if x.dim() == 3:
            x = x.unsqueeze(-1)

        x = BaseModel._normalize_features(x)  # same scaling as GraphTransformer

        b, t_win, n, f = x.shape

        # Per-asset LSTM encoding
        x_r = x.permute(0, 2, 1, 3).reshape(b * n, t_win, f)
        _, (h_n, _) = self.time_encoder(x_r)  # h_n: (num_layers, b*n, d_model)
        h = h_n[-1].reshape(b, n, self.d_model)  # top layer: (b, n, d_model)

        # Node embeddings (metal identity + tenor position)
        node_ids = torch.arange(n, device=x.device)
        metal_ids = (node_ids // self.n_tenors).long()
        tenor_ids = (node_ids % self.n_tenors).long()
        h = h + self.metal_emb(metal_ids) + self.tenor_emb(tenor_ids)

        # Per-asset volatility head
        raw = self.vol_head(h).squeeze(-1)  # (b, n)
        return F.softplus(raw) + 1e-6

    def predict(self, x) -> torch.Tensor:
        """Predict volatility from numpy array or tensor input.

        Returns:
            (batch, n_assets) cpu tensor of predicted volatilities.
        """
        self.eval()
        with torch.no_grad():
            if isinstance(x, torch.Tensor):
                x = x.to(dtype=torch.float32, device=self.device)
            else:
                x = torch.as_tensor(x, dtype=torch.float32, device=self.device)
            return self.forward(x).cpu()

    def get_config(self) -> dict:
        return {
            "name": "VariancePredictor",
            "n_metals": self.n_metals,
            "n_tenors": self.n_tenors,
            "n_assets": self.n_assets,
            "window_size": self.window_size,
            "d_model": self.d_model,
            "n_features": self.n_features,
        }
