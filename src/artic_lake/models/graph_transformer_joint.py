import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseModel

# 引入真实尺度和重构矩阵相关的依赖
from artic_lake.data import (
    OUTRIGHT_ASSETS,
    MIXED_ASSETS,
)
from artic_lake.data.reconstruction import build_reconstruction_matrix
from artic_lake.data.constants import FEATURE_RETURN_SCALE

outright_assets = list(OUTRIGHT_ASSETS)
mixed_assets = list(MIXED_ASSETS)
M = build_reconstruction_matrix(mixed_assets, outright_assets)


class GraphTransformerJoint(BaseModel):
    """Joint correlation + variance predictor with shared encoder."""

    # 对齐 VariancePredictor 的物理边界 (Native Scale)
    HIST_STD_MIN = 1e-8
    HIST_STD_MAX = 1e8   

    def __init__(
        self,
        n_metals: int,
        n_tenors: int,
        window_size: int,
        target_size: int = 1,  # 对齐 VP 新增目标窗口
        d_model: int = 8,
        n_head: int = 4,
        l_max: int = 32,
        n_features: int = 4,
        device: str = "cuda",
    ):
        self.n_metals = n_metals
        self.n_tenors = n_tenors
        self.n_assets = n_metals * n_tenors
        self.target_size = target_size
        self.d_model = d_model
        self.n_head = n_head
        self.l_max = l_max
        self.n_features = n_features

        super().__init__(self.n_assets, window_size, device)
        self.save_full_attention: bool = False

    def _init_decoder(self):
        # 1. Temporal encoder
        self.time_encoder = nn.LSTM(
            input_size=self.n_features,
            hidden_size=self.d_model,
            batch_first=True,
            num_layers=2,
            dropout=0.2,
        )

        # 2. Query projection MLP
        self.node_mlp = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
        )

        # 3. Value projection
        self.v_proj = nn.Linear(self.d_model, self.d_model)

        ffn_dim = self.d_model * 2
        # 4. Axial transformers
        row_encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model, 
            nhead=self.n_head, 
            dim_feedforward=ffn_dim,
            batch_first=True, 
            norm_first=True
        )
        self.row_transformer = nn.TransformerEncoder(row_encoder_layer, num_layers=1)

        col_encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model, 
            nhead=self.n_head, 
            dim_feedforward=ffn_dim,
            batch_first=True, 
            norm_first=True
        )
        self.col_transformer = nn.TransformerEncoder(col_encoder_layer, num_layers=1)

        # 5. Correlation decoder
        self.decoder_mlp = nn.Sequential(
            nn.Linear(self.d_model, self.d_model // 2),
            nn.GELU(),
            nn.Linear(self.d_model // 2, 1),
        )

        # 6. Variance head 相关组件
        # 新增 var_norm 以复刻 VP 中的 h_spatial = Norm(Q_proj + h_attn) 残差逻辑
        self.var_norm = nn.LayerNorm(self.d_model)
        
        # 移除了原有的 Dropout 以完全对齐 VP
        self.var_head = nn.Sequential(
            nn.Linear(self.d_model * 2 + 1, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model // 2),
            nn.GELU(),
            nn.Linear(self.d_model // 2, 2),
        )

        # HFT positional encoding
        pe = torch.zeros(self.l_max, self.d_model)
        position = torch.arange(0, self.l_max, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, self.d_model, 2).float() * (-math.log(100.0) / self.d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).unsqueeze(0)
        self.register_buffer("lag_pe", pe)

        # Node identity embeddings
        self.metal_emb = nn.Embedding(self.n_metals, self.d_model)
        self.tenor_emb = nn.Embedding(self.n_tenors, self.d_model)

        # PSD masks
        self.register_buffer("tril_mask", torch.tril(torch.ones(self.n_assets, self.n_assets)))
        self.register_buffer("diag_mask", torch.eye(self.n_assets))

    # ------------------------------------------------------------------
    # Encode
    # ------------------------------------------------------------------

    def _encode_joint(self, x: torch.Tensor):
        """Returns (Z, h_last, Q_proj)
        
        Q_proj 被提取出来传递给 Variance Head，以构建空间残差连接，
        从而与 Correlation Head 共享 Query 信息，避免重复计算。
        """
        b, t_win, n, f = x.shape

        if f > self.n_features:
            x = x[..., :self.n_features]
            f = self.n_features

        # Phase 1: LSTM temporal encoding
        x_r = x.permute(0, 2, 1, 3).reshape(b * n, t_win, f)
        H_all, _ = self.time_encoder(x_r)
        H = H_all.reshape(b, n, t_win, self.d_model)

        h_last = H[:, :, -1, :]

        actual_l_max = min(self.l_max, t_win)

        metal_ids = (torch.arange(n, device=x.device) // self.n_tenors).long()
        tenor_ids = (torch.arange(n, device=x.device) % self.n_tenors).long()
        node_emb = self.metal_emb(metal_ids) + self.tenor_emb(tenor_ids)

        # Phase 2: Multi-head cross-lag attention
        K_seq = H[:, :, -actual_l_max:, :]
        V_seq = self.v_proj(H[:, :, -actual_l_max:, :])

        pe = self.lag_pe[:, :, -actual_l_max:, :]
        K_seq = K_seq + pe

        H_max, _ = torch.max(H, dim=2)
        Q = h_last + 0.5 * H_max + node_emb
        Q_proj = self.node_mlp(Q)  # 关键特征：提取出来供 Vol Head 使用

        head_dim = self.d_model // self.n_head
        Q_h = Q_proj.view(b, n, self.n_head, head_dim)
        K_h = K_seq.view(b, n, actual_l_max, self.n_head, head_dim)
        V_h = V_seq.view(b, n, actual_l_max, self.n_head, head_dim)

        A_attn = torch.einsum("b i h d, b j l h d -> b i j h l", Q_h, K_h)
        A_attn = A_attn / math.sqrt(head_dim)
        W = torch.softmax(A_attn, dim=-1)

        if self.save_full_attention:
            self.last_attention_full = W.detach()
        self.last_attention = W.detach().mean(dim=(0, 3))

        Z = torch.einsum("b i j h l, b j l h d -> b i j h d", W, V_h)
        Z = Z.reshape(b, n, n, self.d_model)

        # Phase 3: Axial transformers
        Z_row = Z.reshape(b * n, n, self.d_model)
        Z = self.row_transformer(Z_row).reshape(b, n, n, self.d_model)

        Z_col = Z.transpose(1, 2).reshape(b * n, n, self.d_model)
        Z = self.col_transformer(Z_col).reshape(b, n, n, self.d_model).transpose(1, 2)

        return Z, h_last, Q_proj

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        return self._encode_joint(x)[0]

    def _encode_with_flags(
        self,
        x: torch.Tensor,
        ablate_hmax: bool = False,
        ablate_node_emb: bool = False,
    ) -> torch.Tensor:
        """Ablation-capable encode: zero out the 0.5*H_max or node_emb terms in Q.

        Mirrors `_encode_joint` exactly except for the ablated query terms, and
        returns only Z so it slots into the interpretability AblationRunner.

        Input is normalized internally (same as `forward`) so the ablated
        prediction differs from the baseline *only* by the removed query term.
        """
        if x.dim() == 3:
            x = x.unsqueeze(-1)
        x = self._normalize_features(x)

        b, t_win, n, f = x.shape

        if f > self.n_features:
            x = x[..., :self.n_features]
            f = self.n_features

        x_r = x.permute(0, 2, 1, 3).reshape(b * n, t_win, f)
        H_all, _ = self.time_encoder(x_r)
        H = H_all.reshape(b, n, t_win, self.d_model)

        h_last = H[:, :, -1, :]

        actual_l_max = min(self.l_max, t_win)

        metal_ids = (torch.arange(n, device=x.device) // self.n_tenors).long()
        tenor_ids = (torch.arange(n, device=x.device) % self.n_tenors).long()
        node_emb = self.metal_emb(metal_ids) + self.tenor_emb(tenor_ids)

        K_seq = H[:, :, -actual_l_max:, :]
        V_seq = self.v_proj(H[:, :, -actual_l_max:, :])

        pe = self.lag_pe[:, :, -actual_l_max:, :]
        K_seq = K_seq + pe

        H_max, _ = torch.max(H, dim=2)
        H_max_contrib = torch.zeros_like(H_max) if ablate_hmax else H_max
        node_emb_contrib = torch.zeros_like(node_emb) if ablate_node_emb else node_emb

        Q = h_last + 0.5 * H_max_contrib + node_emb_contrib
        Q_proj = self.node_mlp(Q)

        head_dim = self.d_model // self.n_head
        Q_h = Q_proj.view(b, n, self.n_head, head_dim)
        K_h = K_seq.view(b, n, actual_l_max, self.n_head, head_dim)
        V_h = V_seq.view(b, n, actual_l_max, self.n_head, head_dim)

        A_attn = torch.einsum("b i h d, b j l h d -> b i j h l", Q_h, K_h)
        A_attn = A_attn / math.sqrt(head_dim)
        W = torch.softmax(A_attn, dim=-1)

        Z = torch.einsum("b i j h l, b j l h d -> b i j h d", W, V_h)
        Z = Z.reshape(b, n, n, self.d_model)

        Z_row = Z.reshape(b * n, n, self.d_model)
        Z = self.row_transformer(Z_row).reshape(b, n, n, self.d_model)

        Z_col = Z.transpose(1, 2).reshape(b * n, n, self.d_model)
        Z = self.col_transformer(Z_col).reshape(b, n, n, self.d_model).transpose(1, 2)

        return Z

    # ------------------------------------------------------------------
    # Decode
    # ------------------------------------------------------------------

    def _decode_corr(self, Z: torch.Tensor):
        raw = self.decoder_mlp(Z).squeeze(-1)
        L = raw * self.tril_mask
        off_diag = L * (1 - self.diag_mask)
        pos_diag = self.diag_mask
        L = off_diag + pos_diag

        if torch.is_grad_enabled() and L.requires_grad:
            L.retain_grad()
        self._last_L = L

        cov = torch.bmm(L, L.transpose(1, 2))
        cov = cov + 1e-4 * self.diag_mask.unsqueeze(0)

        std = torch.sqrt(torch.diagonal(cov, dim1=1, dim2=2))
        std_mat = torch.bmm(std.unsqueeze(2), std.unsqueeze(1))

        corr = cov / std_mat.clamp(min=1e-8)
        corr = torch.clamp(corr, min=-0.999, max=0.999)
        corr = corr * (1 - self.diag_mask) + self.diag_mask

        return corr, std

    def _decode(self, Z: torch.Tensor) -> torch.Tensor:
        """Correlation-only decode wrapper (drops the std tuple element).

        Lets interpretability tooling that expects the legacy `_decode(Z) -> C`
        signature (e.g. AblationRunner) run unchanged.
        """
        return self._decode_corr(Z)[0]

    def complete_from_row_out(self, z_row_flat: torch.Tensor) -> torch.Tensor:
        """Run col_transformer + correlation decoder from row_transformer output.

        Enables SAE causal ablation: modify Z at the row_transformer boundary
        (the layout ZCollector captures), then complete the forward pass to get
        a new correlation matrix.

        Args:
            z_row_flat: [B*N, N, D] — same layout ZCollector captures
        Returns:
            C: [B, N, N] correlation matrix
        """
        n = self.n_assets
        bn, _, d = z_row_flat.shape
        b = bn // n
        Z = z_row_flat.reshape(b, n, n, d)
        Z_col = Z.transpose(1, 2).reshape(b * n, n, d)
        Z = self.col_transformer(Z_col).reshape(b, n, n, d).transpose(1, 2)
        return self._decode(Z)

    def _decode_var(
        self,
        h_last: torch.Tensor,
        Z: torch.Tensor,
        Q_proj: torch.Tensor,
        hist_std_raw: torch.Tensor,
    ) -> torch.Tensor:
        """
        完美复刻 VP 的残差连接，同时通过 Z 共享 correlation 算好的特征。
        Z 包含了丰富的跨资产多层 Transformer 交互特征。
        """
        # 取均值等价于 VP 里的注意力输出 h_attn
        h_attn = Z.mean(dim=2)  # (b, n, d)
        
        # 共享信息：不重新跑 MultiheadAttention，而是用现成的 Q_proj 和 Z 构造空间特征
        h_spatial = self.var_norm(Q_proj + h_attn)

        h_combined = torch.cat(
            [h_last, h_spatial, hist_std_raw.unsqueeze(-1)], dim=-1
        )

        out = self.var_head(h_combined)

        log_scale = torch.clamp(out[..., 0], min=-3.0, max=3.0)
        shift = F.softplus(out[..., 1]) * 1e-4

        hist_var = hist_std_raw ** 2
        pred_var = hist_var * torch.exp(log_scale) + shift + 1e-8
        return torch.sqrt(pred_var)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def _compute_hist_std_raw(self, x: torch.Tensor) -> torch.Tensor:
        """
        同步自 VariancePredictor:
        使用真实的 Native Scale Returns 计算 batched covariance，
        并投影至 M 矩阵。
        """
        if x.dim() == 3:
            raw_returns = x
        else:
            raw_returns = x[..., 0]

        # 1. 还原到真实尺度
        true_returns = raw_returns * (FEATURE_RETURN_SCALE * 100)
        b, t_win, n = true_returns.shape
        
        # 2. PyTorch 原生批次协方差计算
        returns_centered = true_returns - true_returns.mean(dim=1, keepdim=True)
        cov_mixed = torch.bmm(returns_centered.transpose(1, 2), returns_centered) / (t_win - 1)

        # 3. M 矩阵空间投影
        M_tensor = torch.as_tensor(M, dtype=true_returns.dtype, device=true_returns.device)
        cov_out = M_tensor @ cov_mixed @ M_tensor.T 

        # 4. 提取 Baseline Volatility
        hist_var_raw = torch.diagonal(cov_out, dim1=-2, dim2=-1)
        
        hist_std = torch.sqrt(
            hist_var_raw.clamp(min=self.HIST_STD_MIN**2, max=self.HIST_STD_MAX**2)
        )
        return hist_std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(-1)

        # Baseline 和 Normalize 特征分离
        hist_std_raw = self._compute_hist_std_raw(x)
        x_norm = self._normalize_features(x)

        # 拿到了三个特征：矩阵Z、最后时刻状态h_last、查询投影Q_proj
        Z, h_last, Q_proj = self._encode_joint(x_norm)

        corr, _ = self._decode_corr(Z)
        vol = self._decode_var(h_last, Z, Q_proj, hist_std_raw)

        self.last_pred_var = vol
        return corr

    def forward_joint(self, x: torch.Tensor):
        if x.dim() == 3:
            x = x.unsqueeze(-1)

        hist_std_raw = self._compute_hist_std_raw(x)
        x_norm = self._normalize_features(x)

        Z, h_last, Q_proj = self._encode_joint(x_norm)

        corr, _ = self._decode_corr(Z)
        vol = self._decode_var(h_last, Z, Q_proj, hist_std_raw)

        return corr, vol

    def get_config(self) -> dict:
        return {
            "name": "GraphTransformerJoint",
            "n_metals": self.n_metals,
            "n_tenors": self.n_tenors,
            "n_assets": self.n_assets,
            "window_size": self.window_size,
            "target_size": self.target_size, # 更新 config
            "d_model": self.d_model,
            "n_head": self.n_head,
            "l_max": self.l_max,
            "n_features": self.n_features,
        }

    def __repr__(self) -> str:
        return (
            f"GraphTransformerJoint("
            f"n_assets={self.n_assets}, "
            f"d_model={self.d_model}, "
            f"l_max={self.l_max}, "
            f"target_size={self.target_size})"
        )
# import math
# import torch
# import torch.nn as nn
# import torch.nn.functional as F

# from .base import BaseModel

# # 引入真实尺度和重构矩阵相关的依赖
# from artic_lake.data import (
#     OUTRIGHT_ASSETS,
#     MIXED_ASSETS,
# )
# from artic_lake.data.reconstruction import build_reconstruction_matrix
# from artic_lake.data.constants import FEATURE_RETURN_SCALE

# outright_assets = list(OUTRIGHT_ASSETS)
# mixed_assets = list(MIXED_ASSETS)
# M = build_reconstruction_matrix(mixed_assets, outright_assets)


# class GraphTransformerJoint(BaseModel):
#     """Joint correlation + variance predictor with shared encoder.
#     Optimized with RNN Bottleneck Architecture for VRAM efficiency, 
#     while preserving full gradient tracking for XAI (Explainable AI).
#     """

#     # 对齐 VariancePredictor 的物理边界 (Native Scale)
#     HIST_STD_MIN = 1e-8
#     HIST_STD_MAX = 1e8   

#     def __init__(
#         self,
#         n_metals: int,
#         n_tenors: int,
#         window_size: int,
#         target_size: int = 1,
#         d_rnn: int = 16,      # [架构优化] LSTM 极小隐层维度
#         d_model: int = 64,    # [架构优化] Transformer 高维度保证表达能力
#         n_head: int = 4,
#         l_max: int = 60,
#         n_features: int = 4,
#         device: str = "cuda",
#     ):
#         self.n_metals = n_metals
#         self.n_tenors = n_tenors
#         self.n_assets = n_metals * n_tenors
#         self.target_size = target_size
#         self.d_rnn = d_rnn
#         self.d_model = d_model
#         self.n_head = n_head
#         self.l_max = l_max
#         self.n_features = n_features

#         super().__init__(self.n_assets, window_size, device)
#         self.save_full_attention: bool = True # 默认开启以支持可解释性

#     def _init_decoder(self):
#         # 1. Temporal encoder (使用 d_rnn)
#         self.time_encoder = nn.LSTM(
#             input_size=self.n_features,
#             hidden_size=self.d_rnn,
#             batch_first=True,
#             num_layers=2,
#             dropout=0.2,
#         )

#         # [新增] 升维桥梁：将极低开销的 LSTM 特征映射为高维 Transformer 特征
#         self.rnn_proj = nn.Linear(self.d_rnn, self.d_model)

#         # 2. Query projection MLP (后续全部基于 d_model)
#         self.node_mlp = nn.Sequential(
#             nn.Linear(self.d_model, self.d_model),
#             nn.GELU(),
#         )

#         # 3. Value projection
#         self.v_proj = nn.Linear(self.d_model, self.d_model)

#         ffn_dim = self.d_model * 2
#         # 4. Axial transformers
#         row_encoder_layer = nn.TransformerEncoderLayer(
#             d_model=self.d_model, 
#             nhead=self.n_head, 
#             dim_feedforward=ffn_dim,
#             batch_first=True, 
#             norm_first=True
#         )
#         self.row_transformer = nn.TransformerEncoder(row_encoder_layer, num_layers=1)

#         col_encoder_layer = nn.TransformerEncoderLayer(
#             d_model=self.d_model, 
#             nhead=self.n_head, 
#             dim_feedforward=ffn_dim,
#             batch_first=True, 
#             norm_first=True
#         )
#         self.col_transformer = nn.TransformerEncoder(col_encoder_layer, num_layers=1)

#         # 5. Correlation decoder
#         self.decoder_mlp = nn.Sequential(
#             nn.Linear(self.d_model, self.d_model // 2),
#             nn.GELU(),
#             nn.Linear(self.d_model // 2, 1),
#         )

#         # 6. Variance head 相关组件
#         self.var_norm = nn.LayerNorm(self.d_model)
        
#         self.var_head = nn.Sequential(
#             nn.Linear(self.d_model * 2 + 1, self.d_model),
#             nn.LayerNorm(self.d_model),
#             nn.GELU(),
#             nn.Linear(self.d_model, self.d_model // 2),
#             nn.GELU(),
#             nn.Linear(self.d_model // 2, 2),
#         )

#         # HFT positional encoding
#         pe = torch.zeros(self.l_max, self.d_model)
#         position = torch.arange(0, self.l_max, dtype=torch.float).unsqueeze(1)
#         div_term = torch.exp(
#             torch.arange(0, self.d_model, 2).float() * (-math.log(100.0) / self.d_model)
#         )
#         pe[:, 0::2] = torch.sin(position * div_term)
#         pe[:, 1::2] = torch.cos(position * div_term)
#         pe = pe.unsqueeze(0).unsqueeze(0)
#         self.register_buffer("lag_pe", pe)

#         # Node identity embeddings
#         self.metal_emb = nn.Embedding(self.n_metals, self.d_model)
#         self.tenor_emb = nn.Embedding(self.n_tenors, self.d_model)

#         # PSD masks
#         self.register_buffer("tril_mask", torch.tril(torch.ones(self.n_assets, self.n_assets)))
#         self.register_buffer("diag_mask", torch.eye(self.n_assets))

#     # ------------------------------------------------------------------
#     # Encode
#     # ------------------------------------------------------------------

#     def _encode_joint(self, x: torch.Tensor):
#         b, t_win, n, f = x.shape

#         if f > self.n_features:
#             x = x[..., :self.n_features]
#             f = self.n_features

#         # Phase 1: LSTM temporal encoding (计算开销极小，隐层为 d_rnn)
#         x_r = x.permute(0, 2, 1, 3).reshape(b * n, t_win, f)
#         H_all, _ = self.time_encoder(x_r)
        
#         # H 的维度是 [B, N, 2048, 16]
#         H = H_all.reshape(b, n, t_win, self.d_rnn)

#         actual_l_max = min(self.l_max, t_win)

#         # ====================================================
#         # [显存魔术] 绝对不要对整体 H 升维，只对用到的切片进行升维
#         # ====================================================
        
#         # 1. 取最后时刻特征并升维: [B, N, 16] -> [B, N, 64]
#         h_last_rnn = H[:, :, -1, :]
#         h_last = self.rnn_proj(h_last_rnn)

#         # 2. 取最大池化特征并升维: [B, N, 16] -> [B, N, 64]
#         H_max_rnn, _ = torch.max(H, dim=2)
#         H_max = self.rnn_proj(H_max_rnn)

#         # 3. 取追溯窗口切片并升维: [B, N, 60, 16] -> [B, N, 60, 64]
#         H_lag_rnn = H[:, :, -actual_l_max:, :]
#         H_lag = self.rnn_proj(H_lag_rnn)
        
#         # ====================================================

#         metal_ids = (torch.arange(n, device=x.device) // self.n_tenors).long()
#         tenor_ids = (torch.arange(n, device=x.device) % self.n_tenors).long()
#         node_emb = self.metal_emb(metal_ids) + self.tenor_emb(tenor_ids)

#         # Phase 2: Multi-head cross-lag attention (完全基于 d_model=64)
#         K_seq = H_lag
#         V_seq = self.v_proj(H_lag)

#         pe = self.lag_pe[:, :, -actual_l_max:, :]
#         K_seq = K_seq + pe

#         Q = h_last + 0.5 * H_max + node_emb
#         Q_proj = self.node_mlp(Q)

#         head_dim = self.d_model // self.n_head
#         Q_h = Q_proj.view(b, n, self.n_head, head_dim)
#         K_h = K_seq.view(b, n, actual_l_max, self.n_head, head_dim)
#         V_h = V_seq.view(b, n, actual_l_max, self.n_head, head_dim)

#         A_attn = torch.einsum("b i h d, b j l h d -> b i j h l", Q_h, K_h)
#         A_attn = A_attn / math.sqrt(head_dim)
#         W = torch.softmax(A_attn, dim=-1)

#         # [保持原样] 为了可解释性，完全保留原本的挂载方式
#         if self.save_full_attention:
#             self.last_attention_full = W.detach()
#         self.last_attention = W.detach().mean(dim=(0, 3))

#         Z = torch.einsum("b i j h l, b j l h d -> b i j h d", W, V_h)
#         Z = Z.reshape(b, n, n, self.d_model)

#         # Phase 3: Axial transformers
#         Z_row = Z.reshape(b * n, n, self.d_model)
#         Z = self.row_transformer(Z_row).reshape(b, n, n, self.d_model)

#         Z_col = Z.transpose(1, 2).reshape(b * n, n, self.d_model)
#         Z = self.col_transformer(Z_col).reshape(b, n, n, self.d_model).transpose(1, 2)

#         return Z, h_last, Q_proj

#     def _encode(self, x: torch.Tensor) -> torch.Tensor:
#         return self._encode_joint(x)[0]

#     # ------------------------------------------------------------------
#     # Decode
#     # ------------------------------------------------------------------

#     def _decode_corr(self, Z: torch.Tensor):
#         raw = self.decoder_mlp(Z).squeeze(-1)
#         L = raw * self.tril_mask
#         off_diag = L * (1 - self.diag_mask)
#         pos_diag = self.diag_mask
#         L = off_diag + pos_diag

#         # [保持原样] 严格保留 XAI 梯度追踪和实例挂载
#         if torch.is_grad_enabled() and L.requires_grad:
#             L.retain_grad()
#         self._last_L = L

#         cov = torch.bmm(L, L.transpose(1, 2))
#         cov = cov + 1e-4 * self.diag_mask.unsqueeze(0)

#         std = torch.sqrt(torch.diagonal(cov, dim1=1, dim2=2))
#         std_mat = torch.bmm(std.unsqueeze(2), std.unsqueeze(1))

#         corr = cov / std_mat.clamp(min=1e-8)
#         corr = torch.clamp(corr, min=-0.999, max=0.999)
#         corr = corr * (1 - self.diag_mask) + self.diag_mask

#         return corr, std

#     def _decode_var(
#         self,
#         h_last: torch.Tensor,
#         Z: torch.Tensor,
#         Q_proj: torch.Tensor,
#         hist_std_raw: torch.Tensor,
#     ) -> torch.Tensor:
#         h_attn = Z.mean(dim=2)
#         h_spatial = self.var_norm(Q_proj + h_attn)
        
#         h_combined = torch.cat(
#             [h_last, h_spatial, hist_std_raw.unsqueeze(-1)], dim=-1
#         )

#         out = self.var_head(h_combined)

#         log_scale = torch.clamp(out[..., 0], min=-3.0, max=3.0)
#         shift = F.softplus(out[..., 1]) * 1e-4

#         hist_var = hist_std_raw ** 2
#         pred_var = hist_var * torch.exp(log_scale) + shift + 1e-8
#         return torch.sqrt(pred_var)

#     # ------------------------------------------------------------------
#     # Forward
#     # ------------------------------------------------------------------

#     @torch.no_grad() # [显存救星] 阻断历史协方差的庞大梯度追踪，省出几 GB 显存
#     def _compute_hist_std_raw(self, x: torch.Tensor) -> torch.Tensor:
#         if x.dim() == 3:
#             raw_returns = x
#         else:
#             raw_returns = x[..., 0]

#         true_returns = raw_returns * (FEATURE_RETURN_SCALE * 100)
#         b, t_win, n = true_returns.shape
        
#         returns_centered = true_returns - true_returns.mean(dim=1, keepdim=True)
#         cov_mixed = torch.bmm(returns_centered.transpose(1, 2), returns_centered) / (t_win - 1)

#         M_tensor = torch.as_tensor(M, dtype=true_returns.dtype, device=true_returns.device)
#         cov_out = M_tensor @ cov_mixed @ M_tensor.T 

#         hist_var_raw = torch.diagonal(cov_out, dim1=-2, dim2=-1)
        
#         hist_std = torch.sqrt(
#             hist_var_raw.clamp(min=self.HIST_STD_MIN**2, max=self.HIST_STD_MAX**2)
#         )
#         return hist_std

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         if x.dim() == 3:
#             x = x.unsqueeze(-1)

#         hist_std_raw = self._compute_hist_std_raw(x)
#         x_norm = self._normalize_features(x)

#         Z, h_last, Q_proj = self._encode_joint(x_norm)

#         corr, _ = self._decode_corr(Z)
#         vol = self._decode_var(h_last, Z, Q_proj, hist_std_raw)

#         self.last_pred_var = vol
#         return corr

#     def forward_joint(self, x: torch.Tensor):
#         if x.dim() == 3:
#             x = x.unsqueeze(-1)

#         hist_std_raw = self._compute_hist_std_raw(x)
#         x_norm = self._normalize_features(x)

#         Z, h_last, Q_proj = self._encode_joint(x_norm)

#         corr, _ = self._decode_corr(Z)
#         vol = self._decode_var(h_last, Z, Q_proj, hist_std_raw)

#         return corr, vol

#     def get_config(self) -> dict:
#         return {
#             "name": "GraphTransformerJoint",
#             "n_metals": self.n_metals,
#             "n_tenors": self.n_tenors,
#             "n_assets": self.n_assets,
#             "window_size": self.window_size,
#             "target_size": self.target_size,
#             "d_rnn": self.d_rnn,     # 更新 config
#             "d_model": self.d_model,
#             "n_head": self.n_head,
#             "l_max": self.l_max,
#             "n_features": self.n_features,
#         }

#     def __repr__(self) -> str:
#         return (
#             f"GraphTransformerJoint("
#             f"n_assets={self.n_assets}, "
#             f"d_rnn={self.d_rnn}, "
#             f"d_model={self.d_model}, "
#             f"l_max={self.l_max}, "
#             f"target_size={self.target_size})"
#         )
# import math
# import torch
# import torch.nn as nn
# import torch.nn.functional as F

# from .base import BaseModel

# # 引入真实尺度和重构矩阵相关的依赖
# from artic_lake.data import (
#     OUTRIGHT_ASSETS,
#     MIXED_ASSETS,
# )
# from artic_lake.data.reconstruction import build_reconstruction_matrix
# from artic_lake.data.constants import FEATURE_RETURN_SCALE

# outright_assets = list(OUTRIGHT_ASSETS)
# mixed_assets = list(MIXED_ASSETS)
# M = build_reconstruction_matrix(mixed_assets, outright_assets)


# class GraphTransformerJoint(BaseModel):
#     """Joint correlation + variance predictor with shared encoder.
#     Optimized with RNN Bottleneck Architecture for VRAM efficiency, 
#     while preserving full gradient tracking for XAI (Explainable AI).
#     """

#     # 对齐 VariancePredictor 的物理边界 (Native Scale)
#     HIST_STD_MIN = 1e-8
#     HIST_STD_MAX = 1e8   

#     def __init__(
#         self,
#         n_metals: int,
#         n_tenors: int,
#         window_size: int,
#         target_size: int = 1,
#         d_rnn: int = 16,      # [架构优化] LSTM 极小隐层维度
#         d_model: int = 64,    # [架构优化] Transformer 高维度保证表达能力
#         n_head: int = 4,
#         l_max: int = 60,
#         n_features: int = 4,
#         patch_size: int = 24,
#         device: str = "cuda",
#     ):
#         self.n_metals = n_metals
#         self.n_tenors = n_tenors
#         self.n_assets = n_metals * n_tenors
#         self.target_size = target_size
#         self.d_rnn = d_rnn
#         self.d_model = d_model
#         self.n_head = n_head
#         self.l_max = l_max
#         self.n_features = n_features
#         self.patch_size = patch_size
#         assert window_size % patch_size == 0
#         self.patched_seq_len = window_size // patch_size
#         super().__init__(self.n_assets, window_size, device)
#         self.save_full_attention: bool = True # 默认开启以支持可解释性

#     def _init_decoder(self):
#         # 1. Temporal encoder (使用 d_rnn)
#         self.time_encoder = nn.LSTM(
#             input_size=self.n_features * self.patch_size,  # [核心修改] 4维变成了 128维
#             hidden_size=self.d_rnn,
#             batch_first=True,
#             num_layers=2,
#             dropout=0.2,
#         )

#         # [新增] 升维桥梁：将极低开销的 LSTM 特征映射为高维 Transformer 特征
#         self.rnn_proj = nn.Linear(self.d_rnn, self.d_model)

#         # 2. Query projection MLP (后续全部基于 d_model)
#         self.node_mlp = nn.Sequential(
#             nn.Linear(self.d_model, self.d_model),
#             nn.GELU(),
#         )

#         # 3. Value projection
#         self.v_proj = nn.Linear(self.d_model, self.d_model)

#         ffn_dim = self.d_model * 2
#         # 4. Axial transformers
#         row_encoder_layer = nn.TransformerEncoderLayer(
#             d_model=self.d_model, 
#             nhead=self.n_head, 
#             dim_feedforward=ffn_dim,
#             batch_first=True, 
#             norm_first=True
#         )
#         self.row_transformer = nn.TransformerEncoder(row_encoder_layer, num_layers=1)

#         col_encoder_layer = nn.TransformerEncoderLayer(
#             d_model=self.d_model, 
#             nhead=self.n_head, 
#             dim_feedforward=ffn_dim,
#             batch_first=True, 
#             norm_first=True
#         )
#         self.col_transformer = nn.TransformerEncoder(col_encoder_layer, num_layers=1)

#         # 5. Correlation decoder
#         self.decoder_mlp = nn.Sequential(
#             nn.Linear(self.d_model, self.d_model // 2),
#             nn.GELU(),
#             nn.Linear(self.d_model // 2, 1),
#         )

#         # 6. Variance head 相关组件
#         self.var_norm = nn.LayerNorm(self.d_model)
        
#         self.var_head = nn.Sequential(
#             nn.Linear(self.d_model * 2 + 1, self.d_model),
#             nn.LayerNorm(self.d_model),
#             nn.GELU(),
#             nn.Linear(self.d_model, self.d_model // 2),
#             nn.GELU(),
#             nn.Linear(self.d_model // 2, 2),
#         )

#         # HFT positional encoding
#         pe = torch.zeros(self.l_max, self.d_model)
#         position = torch.arange(0, self.l_max, dtype=torch.float).unsqueeze(1)
#         div_term = torch.exp(
#             torch.arange(0, self.d_model, 2).float() * (-math.log(100.0) / self.d_model)
#         )
#         pe[:, 0::2] = torch.sin(position * div_term)
#         pe[:, 1::2] = torch.cos(position * div_term)
#         pe = pe.unsqueeze(0).unsqueeze(0)
#         self.register_buffer("lag_pe", pe)

#         # Node identity embeddings
#         self.metal_emb = nn.Embedding(self.n_metals, self.d_model)
#         self.tenor_emb = nn.Embedding(self.n_tenors, self.d_model)

#         # PSD masks
#         self.register_buffer("tril_mask", torch.tril(torch.ones(self.n_assets, self.n_assets)))
#         self.register_buffer("diag_mask", torch.eye(self.n_assets))

#     # ------------------------------------------------------------------
#     # Encode
#     # ------------------------------------------------------------------

#     def _encode_joint(self, x: torch.Tensor):
#         b, t_win, n, f = x.shape

#         if f > self.n_features:
#             x = x[..., :self.n_features]
#             f = self.n_features

#         # Phase 1: LSTM temporal encoding (计算开销极小，隐层为 d_rnn)
#         x_r = x.permute(0, 2, 1, 3).reshape(b * n, t_win, f)
#         x_patched = x_r.reshape(
#             b * n, 
#             self.patched_seq_len, 
#             f * self.patch_size
#         )
        
#         H_all, _ = self.time_encoder(x_patched)
        
#         # H 的维度是 [B, N, 2048, 16]
#         H = H_all.reshape(b, n, self.patched_seq_len, self.d_rnn)

#         actual_l_max = min(self.l_max, self.patched_seq_len)

#         # ====================================================
#         # [显存魔术] 绝对不要对整体 H 升维，只对用到的切片进行升维
#         # ====================================================
        
#         # 1. 取最后时刻特征并升维: [B, N, 16] -> [B, N, 64]
#         h_last_rnn = H[:, :, -1, :]
#         h_last = self.rnn_proj(h_last_rnn)

#         # 2. 取最大池化特征并升维: [B, N, 16] -> [B, N, 64]
#         H_max_rnn, _ = torch.max(H, dim=2)
#         H_max = self.rnn_proj(H_max_rnn)

#         # 3. 取追溯窗口切片并升维: [B, N, 60, 16] -> [B, N, 60, 64]
#         H_lag_rnn = H[:, :, -actual_l_max:, :]
#         H_lag = self.rnn_proj(H_lag_rnn)
        
#         # ====================================================

#         metal_ids = (torch.arange(n, device=x.device) // self.n_tenors).long()
#         tenor_ids = (torch.arange(n, device=x.device) % self.n_tenors).long()
#         node_emb = self.metal_emb(metal_ids) + self.tenor_emb(tenor_ids)

#         # Phase 2: Multi-head cross-lag attention (完全基于 d_model=64)
#         K_seq = H_lag
#         V_seq = self.v_proj(H_lag)

#         pe = self.lag_pe[:, :, -actual_l_max:, :]
#         K_seq = K_seq + pe

#         Q = h_last + 0.5 * H_max + node_emb
#         Q_proj = self.node_mlp(Q)

#         head_dim = self.d_model // self.n_head
#         Q_h = Q_proj.view(b, n, self.n_head, head_dim)
#         K_h = K_seq.view(b, n, actual_l_max, self.n_head, head_dim)
#         V_h = V_seq.view(b, n, actual_l_max, self.n_head, head_dim)

#         A_attn = torch.einsum("b i h d, b j l h d -> b i j h l", Q_h, K_h)
#         A_attn = A_attn / math.sqrt(head_dim)
#         W = torch.softmax(A_attn, dim=-1)

#         # [保持原样] 为了可解释性，完全保留原本的挂载方式
#         if self.save_full_attention:
#             self.last_attention_full = W.detach()
#         self.last_attention = W.detach().mean(dim=(0, 3))

#         Z = torch.einsum("b i j h l, b j l h d -> b i j h d", W, V_h)
#         Z = Z.reshape(b, n, n, self.d_model)

#         # Phase 3: Axial transformers
#         Z_row = Z.reshape(b * n, n, self.d_model)
#         Z = self.row_transformer(Z_row).reshape(b, n, n, self.d_model)

#         Z_col = Z.transpose(1, 2).reshape(b * n, n, self.d_model)
#         Z = self.col_transformer(Z_col).reshape(b, n, n, self.d_model).transpose(1, 2)

#         return Z, h_last, Q_proj

#     def _encode(self, x: torch.Tensor) -> torch.Tensor:
#         return self._encode_joint(x)[0]

#     # ------------------------------------------------------------------
#     # Decode
#     # ------------------------------------------------------------------

#     def _decode_corr(self, Z: torch.Tensor):
#         raw = self.decoder_mlp(Z).squeeze(-1)
#         L = raw * self.tril_mask
#         off_diag = L * (1 - self.diag_mask)
#         pos_diag = self.diag_mask
#         L = off_diag + pos_diag

#         # [保持原样] 严格保留 XAI 梯度追踪和实例挂载
#         if torch.is_grad_enabled() and L.requires_grad:
#             L.retain_grad()
#         self._last_L = L

#         cov = torch.bmm(L, L.transpose(1, 2))
#         cov = cov + 1e-4 * self.diag_mask.unsqueeze(0)

#         std = torch.sqrt(torch.diagonal(cov, dim1=1, dim2=2))
#         std_mat = torch.bmm(std.unsqueeze(2), std.unsqueeze(1))

#         corr = cov / std_mat.clamp(min=1e-8)
#         corr = torch.clamp(corr, min=-0.999, max=0.999)
#         corr = corr * (1 - self.diag_mask) + self.diag_mask

#         return corr, std

#     def _decode_var(
#         self,
#         h_last: torch.Tensor,
#         Z: torch.Tensor,
#         Q_proj: torch.Tensor,
#         hist_std_raw: torch.Tensor,
#     ) -> torch.Tensor:
#         h_attn = Z.mean(dim=2)
#         h_spatial = self.var_norm(Q_proj + h_attn)
        
#         h_combined = torch.cat(
#             [h_last, h_spatial, hist_std_raw.unsqueeze(-1)], dim=-1
#         )

#         out = self.var_head(h_combined)

#         log_scale = torch.clamp(out[..., 0], min=-3.0, max=3.0)
#         shift = F.softplus(out[..., 1]) * 1e-4

#         hist_var = hist_std_raw ** 2
#         pred_var = hist_var * torch.exp(log_scale) + shift + 1e-8
#         return torch.sqrt(pred_var)

#     # ------------------------------------------------------------------
#     # Forward
#     # ------------------------------------------------------------------

#     @torch.no_grad() # [显存救星] 阻断历史协方差的庞大梯度追踪，省出几 GB 显存
#     def _compute_hist_std_raw(self, x: torch.Tensor) -> torch.Tensor:
#         if x.dim() == 3:
#             raw_returns = x
#         else:
#             raw_returns = x[..., 0]

#         true_returns = raw_returns * (FEATURE_RETURN_SCALE * 100)
#         b, t_win, n = true_returns.shape
        
#         returns_centered = true_returns - true_returns.mean(dim=1, keepdim=True)
#         cov_mixed = torch.bmm(returns_centered.transpose(1, 2), returns_centered) / (t_win - 1)

#         M_tensor = torch.as_tensor(M, dtype=true_returns.dtype, device=true_returns.device)
#         cov_out = M_tensor @ cov_mixed @ M_tensor.T 

#         hist_var_raw = torch.diagonal(cov_out, dim1=-2, dim2=-1)
        
#         hist_std = torch.sqrt(
#             hist_var_raw.clamp(min=self.HIST_STD_MIN**2, max=self.HIST_STD_MAX**2)
#         )
#         return hist_std

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         if x.dim() == 3:
#             x = x.unsqueeze(-1)

#         hist_std_raw = self._compute_hist_std_raw(x)
#         x_norm = self._normalize_features(x)

#         Z, h_last, Q_proj = self._encode_joint(x_norm)

#         corr, _ = self._decode_corr(Z)
#         vol = self._decode_var(h_last, Z, Q_proj, hist_std_raw)

#         self.last_pred_var = vol
#         return corr

#     def forward_joint(self, x: torch.Tensor):
#         if x.dim() == 3:
#             x = x.unsqueeze(-1)

#         hist_std_raw = self._compute_hist_std_raw(x)
#         x_norm = self._normalize_features(x)

#         Z, h_last, Q_proj = self._encode_joint(x_norm)

#         corr, _ = self._decode_corr(Z)
#         vol = self._decode_var(h_last, Z, Q_proj, hist_std_raw)

#         return corr, vol

#     def get_config(self) -> dict:
#         return {
#             "name": "GraphTransformerJoint",
#             "n_metals": self.n_metals,
#             "n_tenors": self.n_tenors,
#             "n_assets": self.n_assets,
#             "window_size": self.window_size,
#             "target_size": self.target_size,
#             "d_rnn": self.d_rnn,     # 更新 config
#             "d_model": self.d_model,
#             "n_head": self.n_head,
#             "l_max": self.l_max,
#             "n_features": self.n_features,
#         }

#     def __repr__(self) -> str:
#         return (
#             f"GraphTransformerJoint("
#             f"n_assets={self.n_assets}, "
#             f"d_rnn={self.d_rnn}, "
#             f"d_model={self.d_model}, "
#             f"l_max={self.l_max}, "
#             f"target_size={self.target_size})"
#         )