import torch
import torch.nn as nn
import math
import torch.nn.functional as F

from .base import BaseModel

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
        n_features: int = 4, # Aligned with the 4-dim feature input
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
        self.alpha = 0.05 

        # Initialize base class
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
            # # Dropout to mitigate overfitting
            # nn.Dropout(0.2),
            nn.Linear(self.d_model // 2, 1)
        )

        # --- Fixed sinusoidal positional encoding (Sinusoidal PE) ---
        pe = torch.zeros(self.l_max, self.d_model)
        position = torch.arange(0, self.l_max, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, self.d_model, 2).float() * (-math.log(10000.0) / self.d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        self.metal_emb = nn.Embedding(self.n_metals, self.d_model)
        self.tenor_emb = nn.Embedding(self.n_tenors, self.d_model)
        
        # Reshape to (1, 1, l_max, d_model) so it can broadcast directly
        pe = pe.unsqueeze(0).unsqueeze(0)

        # Register as a buffer (not a trainable parameter)
        self.register_buffer('lag_pe', pe)
        self.register_buffer('tril_mask', torch.tril(torch.ones(self.n_assets, self.n_assets)))
        self.register_buffer('diag_mask', torch.eye(self.n_assets))
        
    
    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        """Implement abstract method: returning the processed pairwise grid Z."""
        b, t_win, n, f = x.shape

        x_reshaped = x.permute(0, 2, 1, 3).reshape(b * n, t_win, f)
        H_all, _ = self.time_encoder(x_reshaped) 
        H = H_all.reshape(b, n, t_win, self.d_model) # B, N, T, D
        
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
        
        # Inject lag/time information
        pe = self.lag_pe[:, :, -actual_l_max:, :]
        V = K # Carry timestamp information into V as well
        K = K + pe 

        A_attn = torch.einsum('b i d, b j l d -> b i j l', Q_proj, K) / math.sqrt(self.d_model)
        W = torch.softmax(A_attn, dim=-1)

        # Cache attention for plotting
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
        """Map inputs to a mathematically guaranteed PSD correlation matrix."""
        x = self._normalize_features(x)
        b, t_win, n, f = x.shape
        
        Z = self._encode(x)
        
        # 1. Map to unbounded raw scores
        raw_scores = self.decoder_mlp(Z).squeeze(-1) # Shape: [B, N, N]

        # 2. Enforce lower-triangular structure (L)
        L = raw_scores * self.tril_mask

        # 3. Enforce strictly positive diagonal (using 1e-2 to avoid underflow)
        off_diag = L * (1 - self.diag_mask)
        positive_diag = (F.softplus(L) + 1e-2) * self.diag_mask
        L = off_diag + positive_diag

        # 4. Compute positive-definite covariance: C = L @ L^T.
        # Since L has a strictly positive diagonal, L @ L^T is strictly PD.
        cov = torch.bmm(L, L.transpose(1, 2))

        # 5. Tikhonov regularization safety net.
        # Adds a tiny diagonal perturbation to guard against rare floating-point
        # rounding errors that could yield a singular matrix.
        cov = cov + 1e-4 * self.diag_mask.unsqueeze(0)

        # 6. Convert covariance to correlation.
        # R_ij = C_ij / sqrt(C_ii * C_jj)
        std = torch.sqrt(torch.diagonal(cov, dim1=1, dim2=2)) # Shape: [B, N]
        std_matrix = torch.bmm(std.unsqueeze(2), std.unsqueeze(1)) # Shape: [B, N, N]

        final_corr = cov / std_matrix.clamp(min=1e-8) # Clamp denominator to avoid div-by-zero

        # 7. Clamp to [-0.999, 0.999] to absorb float truncation errors and
        # leave headroom for downstream loss matrix inversion.
        final_corr = torch.clamp(final_corr, min=-0.999, max=0.999)

        # 8. Force the diagonal back to exactly 1.0
        final_corr = final_corr * (1 - self.diag_mask) + self.diag_mask
        
        return final_corr
        
    def __repr__(self) -> str:
        return (
            f"GraphTransformer_Axial_PSD("
            f"n_assets={self.n_assets}, "
            f"window_size={self.window_size}, "
            f"d_model={self.d_model})"
        )