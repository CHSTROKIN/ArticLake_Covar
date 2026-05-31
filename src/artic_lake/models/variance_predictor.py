"""Variance predictor model for per-asset volatility forecasting."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from artic_lake.data import (
    ArrowDataFetcher,
    DataProcessor,
    create_time_split_dataloaders,
    resolve_asset_map,
    OUTRIGHT_ASSETS,
    MIXED_ASSETS,
)
from artic_lake.data.reconstruction import build_reconstruction_matrix
outright_assets = list(OUTRIGHT_ASSETS)
mixed_assets = list(MIXED_ASSETS)
M = build_reconstruction_matrix(mixed_assets, outright_assets)  

from artic_lake.models.base import BaseModel
# 【修复 1】：引入 FEATURE_RETURN_SCALE 以还原数据真实尺度
from artic_lake.data.constants import FEATURE_RETURN_SCALE


class VariancePredictor(nn.Module):
    """Predicts per-asset realized volatility from a lookback window.

    Architecture:
      - Two-path normalization: hist_std is computed on TRUE native returns 
        (divided by FEATURE_RETURN_SCALE) and scaled by sqrt(target_size).
      - Lead-Lag Cross-Asset Attention captures volatility spillovers.
      - Log-space affine head: pred_var = hist_var · exp(log_scale) + shift.
    """

    # Physical bounds for 5-min bar volatility (in NATIVE scale).
    HIST_STD_MIN = 1e-8
    HIST_STD_MAX = 1e8   # ~10% std per 5min bar — extreme but plausible upper bound

    def __init__(
        self,
        n_metals: int,
        n_tenors: int,
        window_size: int,
        target_size: int = 1,  # 【修复 2】：新增 target_size，对齐目标预测窗口
        d_model: int = 4,
        n_features: int = 4,
        device: str = "cuda",
    ):
        super().__init__()
        self.n_metals = n_metals
        self.n_tenors = n_tenors
        self.n_assets = n_metals * n_tenors
        self.window_size = window_size
        self.target_size = target_size
        self.d_model = d_model
        self.n_features = n_features
        self.device = device

        # Internally derived parameters
        self.n_head = 4
        self.l_max = min(64, window_size)

        # 1. Temporal Feature Extractor (Per-Asset)
        self.time_encoder = nn.LSTM(
            input_size=n_features,
            hidden_size=d_model,
            num_layers=1,
            batch_first=True,
        )

        # 2. Static Node Embeddings
        self.metal_emb = nn.Embedding(n_metals, d_model)
        self.tenor_emb = nn.Embedding(n_tenors, d_model)

        # 3. Positional Encoding for Lead-Lag
        pe = torch.zeros(self.l_max, self.d_model)
        position = torch.arange(0, self.l_max, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, self.d_model, 2).float() * (-math.log(100.0) / self.d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("lag_pe", pe.unsqueeze(0).unsqueeze(0)) 

        # 4. Spatial Feature Extractor (Cross-Asset Attention)
        self.q_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU()
        )
        self.cross_asset_attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=self.n_head,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(d_model)

        # 5. Log-space Volatility Head
        self.vol_head = nn.Sequential(
            nn.Linear(d_model * 2 + 1, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 2),
        )

        self.dropout = nn.Dropout(p=0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(-1)

        # ---------------------------------------------------------------
        # TWO-PATH NORMALIZATION
        # ---------------------------------------------------------------
        
        # 【核心修复 3】：还原到真实尺度并计算 Baseline Volatility
        true_returns = x[..., 0] * (FEATURE_RETURN_SCALE * 100)
        b, t_win, n = true_returns.shape
        
        # 2. Compute batched covariance natively in PyTorch (keeps computation on GPU)
        # Center the returns along the time dimension (dim=1)
        returns_centered = true_returns - true_returns.mean(dim=1, keepdim=True)
        # Batched matrix multiplication: (b, n, t) @ (b, t, n) -> (b, n, n)
        cov_mixed = torch.bmm(returns_centered.transpose(1, 2), returns_centered) / (t_win - 1)

        # 3. Cast the global static mapping matrix M to a tensor on the same device
        M_tensor = torch.as_tensor(M, dtype=true_returns.dtype, device=true_returns.device)

        # 4. Lift to outright space via batched matrix projection: (n_out, n_mix) @ (b, n_mix, n_mix) @ (n_mix, n_out)
        cov_out = M_tensor @ cov_mixed @ M_tensor.T 

        # 5. Extract Baseline Volatility (Square root of the variance diagonal)
        # Note: Extracted the diagonal to get historical variance per asset, rather than std of the matrix rows
        hist_var_raw = torch.diagonal(cov_out, dim1=-2, dim2=-1)
        
        hist_std = torch.sqrt(
            hist_var_raw.clamp(min=self.HIST_STD_MIN**2, max=self.HIST_STD_MAX**2)
        )
        hist_var = hist_std ** 2

        # LSTM 依然接收归一化后的友好特征
        x_scaled = BaseModel._normalize_features(x)
        b, t_win, n, f = x_scaled.shape

        # ---------------------------------------------------------------
        # A. Temporal Encoding
        # ---------------------------------------------------------------
        x_r = x_scaled.permute(0, 2, 1, 3).reshape(b * n, t_win, f)
        H_all, _ = self.time_encoder(x_r)
        H = H_all.reshape(b, n, t_win, self.d_model)

        # ---------------------------------------------------------------
        # B. Node Embeddings
        # ---------------------------------------------------------------
        node_ids = torch.arange(n, device=x.device)
        metal_ids = (node_ids // self.n_tenors).long()
        tenor_ids = (node_ids % self.n_tenors).long()
        node_emb = self.metal_emb(metal_ids) + self.tenor_emb(tenor_ids)

        # ---------------------------------------------------------------
        # C. Lead-Lag Cross-Asset Attention
        # ---------------------------------------------------------------
        actual_l_max = min(self.l_max, t_win)

        K_seq = (
            H[:, :, -actual_l_max:, :]
            + self.lag_pe[:, :, -actual_l_max:, :]
            + node_emb.unsqueeze(0).unsqueeze(2)
        )
        K_seq_flat = K_seq.reshape(b, n * actual_l_max, self.d_model)

        H_last = H[:, :, -1, :]
        H_max, _ = torch.max(H[:, :, -actual_l_max:, :], dim=2)
        Q = H_last + 0.5 * H_max + node_emb.unsqueeze(0)
        Q_proj = self.q_proj(Q)

        h_attn, _ = self.cross_asset_attention(Q_proj, K_seq_flat, K_seq_flat)
        h_spatial = self.norm(Q_proj + h_attn)

        # ---------------------------------------------------------------
        # D. Log-space Affine Head
        # ---------------------------------------------------------------
        h_combined = torch.cat(
            [H_last, h_spatial, hist_std.unsqueeze(-1)], dim=-1
        )

        out = self.vol_head(h_combined)

        log_scale = torch.clamp(out[..., 0], min=-3.0, max=3.0)
        shift = F.softplus(out[..., 1]) * 1e-4

        # 因为 hist_var 已经对齐了目标量纲，log_scale 只需要负责预测相对偏移
        pred_var = hist_var * torch.exp(log_scale) + shift + 1e-8
        return torch.sqrt(pred_var)

    def predict(self, x) -> torch.Tensor:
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
            "target_size": self.target_size, # 更新 config
            "d_model": self.d_model,
            "n_features": self.n_features,
        }