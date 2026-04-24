## Technical Specification: DeltaLag with PSD Constraints

This architecture processes a time-window of length $L$ for $M$ metals, each with $K$ tenors, resulting in $N = M \times K$ total nodes. We assume a batch size $B$ and a feature dimension $F$.

### 1. Core Encoding Layer: Lag-Aware Alignment
The primary objective of this layer is to mitigate the **Epps Effect** by automatically identifying the optimal lag $\tau$ between node $i$ and node $j$ where the cross-correlation is maximized.

* **Input Tensor:** $X \in \mathbb{R}^{B \times N \times L \times F}$ (e.g., returns, volume, bid-ask spread).
* **Feature Extraction:** A shared sequence model (e.g., LSTM or Mamba) maps $X$ to a latent space.
    * **Hidden State ($H$):** $[B, N, L, D]$, where $D$ is the hidden dimension.
* **Query-Key Generation:**
    * **Query ($Q$):** Captures the current state (last time step) of each node. Shape: $[B, N, 1, D]$.
    * **Key ($K$):** Captures the historical states over a maximum lag window $l_{max}$. Shape: $[B, N, l_{max}, D]$.
* **Lead-Lag Attention Scoring:**
    * Compute the dot-product between $Q$ and $K$ across all node pairs.
    * **Score Tensor:** $[B, N, N, l_{max}]$. This represents the association strength between node $i$ and node $j$ at lag $\tau$.
* **Output Tensor (Aligned Features):** $[B, N, N, F]$.
    * **Mechanism:** For every pair $(i, j)$, features are extracted using either a **Top-k selection** or a **Softmax-weighted average** across the $l_{max}$ dimension based on the scores.

    * $k$ 个坐标组 $\{(i_m, j_m)\}$。$i_m$：对应的领先股票索引（是谁）。$j_m$：对应的滞后时间索引（滞后了多久）



### 2. Graph-Aware Aggregation Layer
After aligning the features, we aggregate information based on the graph topology (Line Graph for tenors + learned cross-metal edges).

* **Input Tensor:** `Aligned_Features` $[B, N, N, F]$ and `Adj_Matrix` $[B, N, N]$ (dynamic Top-k).
* **Message Passing:** A Graph Convolutional (GCN) or Graph Attention (GAT) process.
    * For node $i$, aggregate neighbor $j$’s aligned features:
      $$m_i = \sum_{j \in \mathcal{N}(i)} \text{Adj}_{ij} \cdot \text{MLP}(\text{Aligned\_Features}_{i,j})$$
* **Multi-head Aggregation:** Utilizes multi-head attention to capture dynamics across different frequency components.
* **Output Tensor (Node Embeddings):** $[B, N, D_{out}]$. These represent the comprehensive market state per node, accounting for both lag effects and graph topology.

### 3. Risk-Control Decoding Layer (PSD Decoder)
This layer maps deep learning embeddings to a **Positive Semi-Definite (PSD)** correlation matrix, ensuring financial validity.

* **Input Tensor:** `Node_Embeddings` $[B, N, D_{out}]$.
* **Low-Rank Factorization:**
    * To ensure stability for large $N$, we predict a **Factor Loading Matrix** $W$.
    * $W = \text{Linear}(\text{Node\_Embeddings})$. Shape: $[B, N, r]$, where $r \ll N$.
* **Covariance Construction:**
    * $\hat{\Sigma} = WW^\top + \text{diag}(\sigma^2)$.
    * *Mathematical Property:* Since any $AA^\top$ is inherently positive semi-definite, $\hat{\Sigma}$ is guaranteed to be PSD.
* **Correlation Matrix Derivation ($\hat{R}$):**
    * Let $D = \text{diag}(\hat{\Sigma})^{-1/2}$ be the normalization matrix.
    * $\hat{R} = D \hat{\Sigma} D$.
* **Output Tensor:** `Correlation_Matrix` $[B, N, N]$. The result is a matrix with unit diagonals ($1$s) that is mathematically valid for portfolio optimization.



---

### Summary of Algorithm Pipeline

1.  **Input ($B, N, L, F$):** 5-minute bar data for $M$ metals and $K$ tenors.
2.  **Encoder:** Learns optimal alignment lags $\tau_{ij}$ and outputs aligned feature tensors.
3.  **Graph Layer:** Aggregates information across the Line Graph (intra-metal) and dynamic edges (inter-metal).
4.  **PSD Decoder:** Generates factor loadings to construct a valid correlation matrix $\hat{R}$.
5.  **Optimization:** Minimize the **Frobenius Norm Loss** between $\hat{R}$ and the Ground Truth (e.g., the **Hayashi–Yoshida Estimator**).

> **Outcome:** This design solves **inaccuracy** caused by the Epps effect through the Lag-Aware Encoder, and solves **non-usability** (invalid matrices) through the PSD Decoder.
import torch

import torch.nn as nn

import math



from .base import BaseModel # 继承你的 BaseModel



class GraphTransformer(BaseModel):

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



# 4. Decoder MLP to produce the unconstrained matrix A

self.decoder_mlp = nn.Sequential(

nn.Linear(self.d_model, self.d_model // 2),

nn.GELU(),

# 强烈建议顺手在这里加一个 Dropout 缓解过拟合

nn.Dropout(0.2),

nn.Linear(self.d_model // 2, 1)

)



# --- 修改点：替换为固定的正弦/余弦位置编码 (Sinusoidal PE) ---

# 原代码: self.lag_pe = nn.Parameter(torch.randn(1, 1, self.l_max, self.d_model))


pe = torch.zeros(self.l_max, self.d_model)

position = torch.arange(0, self.l_max, dtype=torch.float).unsqueeze(1)

div_term = torch.exp(torch.arange(0, self.d_model, 2).float() * (-math.log(10000.0) / self.d_model))


pe[:, 0::2] = torch.sin(position * div_term)

pe[:, 1::2] = torch.cos(position * div_term)


# 调整形状对齐原本的 (1, 1, l_max, d_model) 以便直接广播

pe = pe.unsqueeze(0).unsqueeze(0)


# 使用 register_buffer 注册，不参与梯度更新，但会随模型保存和移动(to device)

self.register_buffer('lag_pe', pe)

# -------------------------------------------------------------


def _encode(self, x: torch.Tensor) -> torch.Tensor:

"""Implement abstract method: returning the processed pairwise grid Z."""

b, t_win, n, f = x.shape



x_reshaped = x.permute(0, 2, 1, 3).reshape(b * n, t_win, f)

H_all, _ = self.time_encoder(x_reshaped)

H = H_all.reshape(b, n, t_win, self.d_model)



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

"""Override forward to include the mathematical PSD conversion."""

# 1. Z-score 归一化 (继承自 BaseModel)

x = self._zscore_normalize(x)

b, t_win, n, f = x.shape


# 2. 拿到 Axial Transformer 输出的网格特征 Z

Z = self._encode(x)


# 3. 映射得到一个任意的 [B, N, N] 基础矩阵 A

A = self.decoder_mlp(Z).squeeze(-1)



# ----------------------------------------------------------------

# 4. 数学强制保证：格拉姆矩阵法 (Gramian Matrix) -> PSD Guarantee

# ----------------------------------------------------------------

# cov = A @ A^T (保证半正定)

cov = torch.bmm(A, A.transpose(1, 2))


# 加上对角 Shrinkage，保证严格正定 (Positive Definite) 且数值稳定

I = torch.eye(n, device=x.device).unsqueeze(0).expand(b, n, n)

cov = (1 - self.alpha) * cov + self.alpha * I


# 5. 协方差转相关性 (自动保证对角线为1，非对角线在 [-1, 1])

# Clamp diagonal to prevent NaN from numerical negative values

diag = torch.diagonal(cov, dim1=1, dim2=2).clamp(min=1e-8)

std = diag.sqrt().unsqueeze(2) # [B, N, 1]

final_corr = cov / torch.bmm(std, std.transpose(1, 2))


# Final safety clamp to prevent any NaN from division issues

final_corr = torch.clamp(final_corr, min=-1.0, max=1.0)

# Ensure diagonal is exactly 1.0

I = torch.eye(n, device=x.device).unsqueeze(0).expand(b, n, n)

final_corr = final_corr * (1 - I) + I


return final_corr


def __repr__(self) -> str:

return (

f"GraphTransformer_Axial_PSD("

f"n_assets={self.n_assets}, "

f"window_size={self.window_size}, "

f"d_model={self.d_model})"

)