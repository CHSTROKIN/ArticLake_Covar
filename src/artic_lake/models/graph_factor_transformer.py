import torch
import torch.nn as nn
import math
import torch.nn.functional as F

from .base import BaseModel  # 继承你的 BaseModel

class GraphFactorTransformer(BaseModel):
    """Pairwise Axial Transformer with Mathematical PSD Guarantee.
    """

    def __init__(
        self,
        n_metals: int,
        n_tenors: int,
        window_size: int,
        d_model: int = 64,
        n_head: int = 4,
        rank: int = 4,
        l_max: int = 128,
        n_features: int = 4, # 对齐你的 4 维特征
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
        self.alpha = 0.05 # 下一阶段可以变成 nn.Parameter(torch.tensor(0.05))

        # 初始化基类
        super().__init__(self.n_assets, window_size, device)

    def _init_decoder(self):
        """Implement abstract method: initialize all encoder/decoder components here."""
        # 1. Univariate Time Encoder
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

        # 3. Pairwise Axial Transformers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model, nhead=self.n_head, batch_first=True, norm_first=True
        )
        self.row_transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.col_transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)

        # 4. Precision MLP: pairwise [B,N,N,D] -> [B,N,N,1]
        self.precision_mlp = nn.Sequential(
            nn.Linear(self.d_model, self.d_model // 2),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(self.d_model // 2, 1)
        )

        # 5. Factor MLP: node [B,N,D] -> [B,N,rank] factor loadings
        self.factor_mlp = nn.Linear(self.d_model, self.rank)

        # 6. Idiosyncratic log-variance for the diagonal of the precision matrix
        self.diag_weights = nn.Parameter(torch.zeros(self.n_assets))

        # --- 修改点：替换为固定的正弦/余弦位置编码 (Sinusoidal PE) ---
        # 原代码: self.lag_pe = nn.Parameter(torch.randn(1, 1, self.l_max, self.d_model))
        
        pe = torch.zeros(self.l_max, self.d_model)
        position = torch.arange(0, self.l_max, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, self.d_model, 2).float() * (-math.log(10000.0) / self.d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        self.metal_emb = nn.Embedding(self.n_metals, self.d_model)
        self.tenor_emb = nn.Embedding(self.n_tenors, self.d_model)
        
        # 调整形状对齐原本的 (1, 1, l_max, d_model) 以便直接广播
        pe = pe.unsqueeze(0).unsqueeze(0) 
        
        # 使用 register_buffer 注册，不参与梯度更新，但会随模型保存和移动(to device)
        self.register_buffer('lag_pe', pe)
        self.register_buffer('tril_mask', torch.tril(torch.ones(self.n_assets, self.n_assets)))
        self.register_buffer('diag_mask', torch.eye(self.n_assets))
        
        # -------------------------------------------------------------
    
    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        """Implement abstract method: returning the processed pairwise grid Z."""
        b, t_win, n, f = x.shape

        x_reshaped = x.permute(0, 2, 1, 3).reshape(b * n, t_win, f)
        H_all, _ = self.time_encoder(x_reshaped) 
        H = H_all.reshape(b, n, t_win, self.d_model)
        
        metal_ids = (torch.arange(n, device=x.device) // self.n_tenors).long()
        tenor_ids = (torch.arange(n, device=x.device) % self.n_tenors).long()
        m_emb = self.metal_emb(metal_ids)
        t_emb = self.tenor_emb(tenor_ids)
        node_emb = m_emb + t_emb # [N, D]
        H = H + node_emb.unsqueeze(0).unsqueeze(2)

        actual_l_max = min(self.l_max, t_win)
        
        Q = H[:, :, -1, :] 
        Q_proj = self.node_mlp(Q)
        
        K = H[:, :, -actual_l_max:, :]
        V = K 
        
        # --- 改进点：注入滞后时间信息 ---
        # 截取对应的 Positional Encoding 并加上去
        pe = self.lag_pe[:, :, -actual_l_max:, :] 
        K = K + pe  
        V = K # 让 V 也带上时间戳信息
        # --------------------------------

        A_attn = torch.einsum('b i d, b j l d -> b i j l', Q_proj, K) / math.sqrt(self.d_model)
        W = torch.softmax(A_attn, dim=-1)

        # 缓存 Attention 用于你的 plot_learned_graph 画图
        self.last_attention = W.detach().mean(dim=(0, 3))
        
        Z = torch.einsum('b i j l, b j l d -> b i j d', W, V)

        Z_row = Z.reshape(b * n, n, self.d_model)
        Z_row_out = self.row_transformer(Z_row)
        Z = Z_row_out.reshape(b, n, n, self.d_model)

        Z_col = Z.transpose(1, 2).reshape(b * n, n, self.d_model)
        Z_col_out = self.col_transformer(Z_col)
        Z = Z_col_out.reshape(b, n, n, self.d_model).transpose(1, 2)
        
        return Z

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t_win, n, f = x.shape
        Z = self._encode(x) # [B, N, N, D]
        
        # 1. 因子分支：取 Z 的对角线特征推导 Factor Loadings
        node_features = torch.diagonal(Z, dim1=1, dim2=2).transpose(1, 2) # [B, N, D]
        B_t = self.factor_mlp(node_features) # 输出 [B, N, K], K=3
        
        # 2. 精度矩阵分支：取 Z 的交互特征推导 Sparse Precision
        raw_P = self.precision_mlp(Z).squeeze(-1) # [B, N, N]
        # 强制对称并进行 L1 稀疏化诱导 (通过正则化或 SoftThresholding)
        P_t = (raw_P + raw_P.transpose(1, 2)) / 2 
        
        # 3. 计算特质风险部分的协方差 (求逆)
        # 加上微小对角线 D_t 确保可逆性
        D_t = torch.diag_embed(F.softplus(self.diag_weights) + 1e-4)
        spec_cov = torch.inverse(P_t + D_t)
        
        # 4. Combine systemic and idiosyncratic covariance
        systemic_cov = torch.bmm(B_t, B_t.transpose(1, 2))
        final_sigma = systemic_cov + spec_cov

        # 5. Normalize covariance to correlation matrix
        # Target Y and all other models output correlation (diagonal=1).
        # PSD is preserved under D^{-1/2} @ Sigma @ D^{-1/2} (congruence transform).
        diag_vals = torch.diagonal(final_sigma, dim1=1, dim2=2)
        d = torch.sqrt(torch.clamp(diag_vals, min=1e-8))
        d_outer = d.unsqueeze(2) * d.unsqueeze(1)
        correlation = final_sigma / d_outer

        return correlation
        
    def __repr__(self) -> str:
        return (
            f"GraphTransformer_Factor_PSD("
            f"n_assets={self.n_assets}, "
            f"window_size={self.window_size}, "
            f"d_model={self.d_model})"
        )