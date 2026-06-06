import torch
import torch.nn as nn
import math
import torch.nn.functional as F

from .base import BaseModel

class GraphTransformer(BaseModel):
    """
    Pairwise Axial Transformer with Multi-Head Innovation Attention + K-MES Decoder.
    Tailored for High-Frequency Microstructure Trading on Extremely Small Datasets.
    Outputs a mathematically guaranteed PSD correlation matrix via Lie Group Exponential Map.
    """

    def __init__(
        self,
        n_metals: int,
        n_tenors: int,
        window_size: int,
        d_model: int = 8,
        n_head: int = 4,
        rank: int = 4,
        l_max: int = 60,       
        n_features: int = 4,   
        device: str = "cuda",
    ):
        self.n_metals = n_metals
        self.n_tenors = n_tenors
        self.n_assets = n_metals * n_tenors
        self.d_model = d_model
        self.n_head = n_head
        self.rank = rank
        self.l_max = l_max
        self.n_features = n_features

        super().__init__(self.n_assets, window_size, device)
        self.save_full_attention: bool = False

    def _init_decoder(self):
        """Initialize all neural network components and K-MES buffers."""
        
        # 1. Temporal Feature Extractor (LSTM)
        self.time_encoder = nn.LSTM(
            input_size=self.n_features, 
            hidden_size=self.d_model, 
            batch_first=True, 
            num_layers=2, 
            dropout=0.2
        )

        # 2. Node MLP for Query projection
        self.node_mlp = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.GELU()
        )
        
        # 3. Value Projection
        self.v_proj = nn.Linear(self.d_model, self.d_model)
        ffn_dim = 4 * self.d_model
        
        # 4. Pairwise Axial Transformers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model, nhead=self.n_head, batch_first=True, norm_first=True, dim_feedforward=ffn_dim, 
        )
        self.row_transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.col_transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)

        # --- HFT TWEAK 1: High-Frequency Positional Encoding ---
        pe = torch.zeros(self.l_max, self.d_model)
        position = torch.arange(0, self.l_max, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, self.d_model, 2).float() * (-math.log(100.0) / self.d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).unsqueeze(0)
        self.register_buffer('lag_pe', pe)

        # --- Static Node Identity Embeddings ---
        self.metal_emb = nn.Embedding(self.n_metals, self.d_model)
        self.tenor_emb = nn.Embedding(self.n_tenors, self.d_model)

        # =====================================================================
        # 5. K-MES Decoder: Kronecker Matrix-Exponential Shrinkage
        # =====================================================================
        # 极其克制参数量，专治 440 个样本的小数据过拟合
        
        # n_metals = 5 -> 下三角需要 5*4/2 = 10 个参数，加上 5 个特征值
        self.metal_proj = nn.Linear(self.d_model, 10 + self.n_metals)
        
        # n_tenors = 4 -> 下三角需要 4*3/2 = 6 个参数，加上 4 个特征值
        self.tenor_proj = nn.Linear(self.d_model, 6 + self.n_tenors)
        
        # 特异性风险与收缩比例
        self.idio_proj = nn.Linear(self.d_model, self.n_assets)
        self.alpha_proj = nn.Linear(self.d_model, 1)

        # 注册下三角索引（用于组装反对称矩阵）
        self.register_buffer('metal_tril_idx', torch.tril_indices(self.n_metals, self.n_metals, offset=-1))
        self.register_buffer('tenor_tril_idx', torch.tril_indices(self.n_tenors, self.n_tenors, offset=-1))
        
    def _vec_to_skew_symmetric(self, vec: torch.Tensor, n: int, idx: torch.Tensor) -> torch.Tensor:
        """将无约束的实数向量转换为反对称矩阵 (Skew-Symmetric Matrix)"""
        b = vec.shape[0]
        skew = torch.zeros(b, n, n, device=vec.device, dtype=vec.dtype)
        skew[:, idx[0], idx[1]] = vec
        skew = skew - skew.transpose(1, 2) 
        return skew

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        b, t_win, n, f = x.shape

        x_reshaped = x.permute(0, 2, 1, 3).reshape(b * n, t_win, f)
        H_all, _ = self.time_encoder(x_reshaped) 
        H = H_all.reshape(b, n, t_win, self.d_model)
        
        actual_l_max = min(self.l_max, t_win)
        H_history = H[:, :, -actual_l_max:, :] 
        
        metal_ids = (torch.arange(n, device=x.device) // self.n_tenors).long()
        tenor_ids = (torch.arange(n, device=x.device) % self.n_tenors).long()
        node_emb = self.metal_emb(metal_ids) + self.tenor_emb(tenor_ids)

        V_mean = H_history.mean(dim=2) 

        # Innovation Attention
        H_shifted = torch.cat([H_history[:, :, :1, :], H_history[:, :, :-1, :]], dim=2)
        Innovations = H_history - H_shifted

        Q = H_history[:, :, -1, :] + node_emb 
        Q_proj = self.node_mlp(Q) 

        K_seq = self.v_proj(Innovations) 
        V_seq = Innovations              

        head_dim = self.d_model // self.n_head
        Q_h = Q_proj.view(b, n, self.n_head, head_dim)
        K_h = K_seq.view(b, n, actual_l_max, self.n_head, head_dim)
        V_h = V_seq.view(b, n, actual_l_max, self.n_head, head_dim)
        
        A_attn = torch.einsum('b i h d, b j l h d -> b i j h l', Q_h, K_h)
        A_attn = A_attn / math.sqrt(head_dim)
        W = torch.softmax(A_attn, dim=-1)

        Z_shocks = torch.einsum('b i j h l, b j l h d -> b i j h d', W, V_h)
        Z_shocks = Z_shocks.reshape(b, n, n, self.d_model)

        Z = Q_proj.unsqueeze(2) + V_mean.unsqueeze(1) + Z_shocks 

        Z_row = Z.reshape(b * n, n, self.d_model)
        Z_row_out = self.row_transformer(Z_row)
        Z = Z_row_out.reshape(b, n, n, self.d_model)

        Z_col = Z.transpose(1, 2).reshape(b * n, n, self.d_model)
        Z_col_out = self.col_transformer(Z_col)
        Z = Z_col_out.reshape(b, n, n, self.d_model).transpose(1, 2)
        
        return Z

    def _encode_with_flags(
        self,
        x: torch.Tensor,
        ablate_hmax: bool = False,
        ablate_node_emb: bool = False,
    ) -> torch.Tensor:
        """保留完整的 ablation 接口兼容性"""
        b, t_win, n, f = x.shape

        x_reshaped = x.permute(0, 2, 1, 3).reshape(b * n, t_win, f)
        H_all, _ = self.time_encoder(x_reshaped)
        H = H_all.reshape(b, n, t_win, self.d_model)

        actual_l_max = min(self.l_max, t_win)
        H_history = H[:, :, -actual_l_max:, :] 

        metal_ids = (torch.arange(n, device=x.device) // self.n_tenors).long()
        tenor_ids = (torch.arange(n, device=x.device) % self.n_tenors).long()
        node_emb = self.metal_emb(metal_ids) + self.tenor_emb(tenor_ids)
        node_emb_contrib = torch.zeros_like(node_emb) if ablate_node_emb else node_emb

        V_mean = H_history.mean(dim=2) 
        H_shifted = torch.cat([H_history[:, :, :1, :], H_history[:, :, :-1, :]], dim=2)
        Innovations = H_history - H_shifted

        Q = H_history[:, :, -1, :] + node_emb_contrib 
        if ablate_hmax:
            Q = Q * 0.0 # Placeholder logic matching old ablate_hmax requirement
        Q_proj = self.node_mlp(Q)

        K_seq = self.v_proj(Innovations)
        V_seq = Innovations

        head_dim = self.d_model // self.n_head
        Q_h = Q_proj.view(b, n, self.n_head, head_dim)
        K_h = K_seq.view(b, n, actual_l_max, self.n_head, head_dim)
        V_h = V_seq.view(b, n, actual_l_max, self.n_head, head_dim)

        A_attn = torch.einsum('b i h d, b j l h d -> b i j h l', Q_h, K_h)
        A_attn = A_attn / math.sqrt(head_dim)
        W = torch.softmax(A_attn, dim=-1)

        Z_shocks = torch.einsum('b i j h l, b j l h d -> b i j h d', W, V_h)
        Z_shocks = Z_shocks.reshape(b, n, n, self.d_model)

        Z = Q_proj.unsqueeze(2) + V_mean.unsqueeze(1) + Z_shocks 

        Z_row = Z.reshape(b * n, n, self.d_model)
        Z_row_out = self.row_transformer(Z_row)
        Z = Z_row_out.reshape(b, n, n, self.d_model)

        Z_col = Z.transpose(1, 2).reshape(b * n, n, self.d_model)
        Z_col_out = self.col_transformer(Z_col)
        Z = Z_col_out.reshape(b, n, n, self.d_model).transpose(1, 2)

        return Z

    def _decode(self, Z: torch.Tensor) -> torch.Tensor:
        """K-MES Decode: Maps Z [B, N, N, D] → Structurally Guaranteed PSD Correlation Matrix."""
        b = Z.shape[0]
        
        # 汇聚截面与时间信息，提取一个高维度的全局宏观状态
        z_global = Z.mean(dim=(1, 2)) # Shape: [B, D]

        # -------------------------------------------------------------
        # 1. 金属间协方差 (5x5) 构建
        # -------------------------------------------------------------
        metal_out = self.metal_proj(z_global)
        metal_vec, metal_eig_raw = metal_out[:, :10], metal_out[:, 10:]
        
        # 反对称矩阵 -> 指数映射 -> 绝对正交矩阵 U
        A_metal = self._vec_to_skew_symmetric(metal_vec, self.n_metals, self.metal_tril_idx)
        U_metal = torch.matrix_exp(A_metal) 
        
        # 强制底线特征值，绝对防止白噪音崩溃
        Lambda_metal = F.softplus(metal_eig_raw) + 1e-3 
        Sigma_metal = U_metal @ torch.diag_embed(Lambda_metal) @ U_metal.transpose(1, 2)

        # -------------------------------------------------------------
        # 2. 期限间协方差 (4x4) 构建
        # -------------------------------------------------------------
        tenor_out = self.tenor_proj(z_global)
        tenor_vec, tenor_eig_raw = tenor_out[:, :6], tenor_out[:, 6:]
        
        A_tenor = self._vec_to_skew_symmetric(tenor_vec, self.n_tenors, self.tenor_tril_idx)
        U_tenor = torch.matrix_exp(A_tenor)
        
        Lambda_tenor = F.softplus(tenor_eig_raw) + 1e-3
        Sigma_tenor = U_tenor @ torch.diag_embed(Lambda_tenor) @ U_tenor.transpose(1, 2)

        # -------------------------------------------------------------
        # 3. Kronecker 扩维与神经网络 Shrinkage
        # -------------------------------------------------------------
        # Sigma_base_ij_kl = Sigma_metal_ik * Sigma_tenor_jl
        Sigma_base = torch.einsum('bij, bkl -> bikjl', Sigma_metal, Sigma_tenor)
        Sigma_base = Sigma_base.reshape(b, self.n_assets, self.n_assets)

        # 特异性对角阵 (给矩阵加上健康的脊梁)
        idio_var = F.softplus(self.idio_proj(z_global)) + 1e-4
        Sigma_idio = torch.diag_embed(idio_var)
        
        # 动态判定当前帧噪音，调整 Shrinkage 比例
        alpha = torch.sigmoid(self.alpha_proj(z_global)).unsqueeze(-1) # [B, 1, 1]
        cov = (1 - alpha) * Sigma_base + alpha * Sigma_idio

        # -------------------------------------------------------------
        # 4. Covariance -> Correlation Mapping
        # -------------------------------------------------------------
        std = torch.sqrt(torch.diagonal(cov, dim1=1, dim2=2))
        std_matrix = torch.bmm(std.unsqueeze(2), std.unsqueeze(1))
        
        final_corr = cov / std_matrix.clamp(min=1e-8)
        final_corr = torch.clamp(final_corr, min=-0.999, max=0.999)
        
        diag_mask = torch.eye(self.n_assets, device=final_corr.device)
        final_corr = final_corr * (1 - diag_mask) + diag_mask
        
        return final_corr

    def complete_from_row_out(self, z_row_flat: torch.Tensor) -> torch.Tensor:
        """Run col_transformer + decoder starting from row_transformer output."""
        n = self.n_metals * self.n_tenors
        bn, _, d = z_row_flat.shape
        b = bn // n
        Z = z_row_flat.reshape(b, n, n, d)
        Z_col = Z.transpose(1, 2).reshape(b * n, n, d)
        Z = self.col_transformer(Z_col).reshape(b, n, n, d).transpose(1, 2)
        return self._decode(Z)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Public alias for _encode(); returns Z [B, N, N, D] for SAE training."""
        return self._encode(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(self, '_normalize_features'):
            x = self._normalize_features(x)
        return self._decode(self._encode(x))
        
    def __repr__(self) -> str:
        return (
            f"GraphTransformerHFT_KMES_PSD("
            f"assets={self.n_metals}x{self.n_tenors}, "
            f"window_size={self.window_size}, "
            f"d_model={self.d_model}, "
            f"l_max={self.l_max})"
        )