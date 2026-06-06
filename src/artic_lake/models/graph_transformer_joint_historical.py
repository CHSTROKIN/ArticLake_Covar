import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseModel


class GraphTransformerJoint(BaseModel):
    """Joint correlation + variance predictor with shared encoder."""

    def __init__(
        self,
        n_metals: int,
        n_tenors: int,
        window_size: int,
        d_model: int = 64,
        n_head: int = 4,
        l_max: int = 60,
        n_features: int = 4,
        device: str = "cuda",
    ):
        self.n_metals = n_metals
        self.n_tenors = n_tenors
        self.n_assets = n_metals * n_tenors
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

        # 4. Axial transformers (Explicitly separate to prevent accidental weight sharing)
        row_encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model, nhead=self.n_head, batch_first=True, norm_first=True
        )
        self.row_transformer = nn.TransformerEncoder(row_encoder_layer, num_layers=1)

        col_encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model, nhead=self.n_head, batch_first=True, norm_first=True
        )
        self.col_transformer = nn.TransformerEncoder(col_encoder_layer, num_layers=1)

        # 5. Correlation decoder (Cholesky path)
        self.decoder_mlp = nn.Sequential(
            nn.Linear(self.d_model, self.d_model // 2),
            nn.GELU(),
            nn.Linear(self.d_model // 2, 1),
        )

        # 6. Variance head (reads from LSTM h_last + Graph Z_pooled + explicit historical std)
        # Input dimension: d_model (h_last) + d_model (Z_pooled) + 1 (hist_std)
        # Output dimension: 2 (Scale, Shift)
        self.var_head = nn.Sequential(
            nn.Linear(self.d_model * 2 + 1, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.GELU(),
            nn.Dropout(p=0.3),  # <--- [CHANGE 1] Added Dropout to match VariancePredictor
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
        pe = pe.unsqueeze(0).unsqueeze(0)  # (1, 1, l_max, d_model)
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
        """Returns (Z, h_last) where Z: (b,n,n,d) and h_last: (b,n,d)."""
        b, t_win, n, f = x.shape
        # Clip to the n_features this model was trained on (backtest may pass more)
        if f > self.n_features:
            x = x[..., :self.n_features]

        # Phase 1: LSTM temporal encoding
        x_r = x.permute(0, 2, 1, 3).reshape(b * n, t_win, f)
        H_all, _ = self.time_encoder(x_r)
        H = H_all.reshape(b, n, t_win, self.d_model)  # (b, n, t, d)

        # Per-asset LSTM last-step state — used by the variance head
        h_last = H[:, :, -1, :]  # (b, n, d)

        actual_l_max = min(self.l_max, t_win)

        # Node embeddings
        metal_ids = (torch.arange(n, device=x.device) // self.n_tenors).long()
        tenor_ids = (torch.arange(n, device=x.device) % self.n_tenors).long()
        node_emb = self.metal_emb(metal_ids) + self.tenor_emb(tenor_ids)  # (n, d)

        # Phase 2: Multi-head cross-lag attention
        K_seq = H[:, :, -actual_l_max:, :]               # (b, n, L, d)
        V_seq = self.v_proj(H[:, :, -actual_l_max:, :])  # (b, n, L, d)

        pe = self.lag_pe[:, :, -actual_l_max:, :]
        K_seq = K_seq + pe

        H_last = H[:, :, -1, :]
        H_max, _ = torch.max(H, dim=2)
        Q = H_last + 0.5 * H_max + node_emb
        Q_proj = self.node_mlp(Q)  # (b, n, d)

        head_dim = self.d_model // self.n_head
        Q_h = Q_proj.view(b, n, self.n_head, head_dim)
        K_h = K_seq.view(b, n, actual_l_max, self.n_head, head_dim)
        V_h = V_seq.view(b, n, actual_l_max, self.n_head, head_dim)

        A_attn = torch.einsum("b i h d, b j l h d -> b i j h l", Q_h, K_h)
        A_attn = A_attn / math.sqrt(head_dim)
        W = torch.softmax(A_attn, dim=-1)

        if self.save_full_attention:
            self.last_attention_full = W.detach()
        self.last_attention = W.detach().mean(dim=(0, 3))  # (n, n, L)

        Z = torch.einsum("b i j h l, b j l h d -> b i j h d", W, V_h)
        Z = Z.reshape(b, n, n, self.d_model)

        # Phase 3: Axial transformers
        Z_row = Z.reshape(b * n, n, self.d_model)
        Z = self.row_transformer(Z_row).reshape(b, n, n, self.d_model)

        Z_col = Z.transpose(1, 2).reshape(b * n, n, self.d_model)
        Z = self.col_transformer(Z_col).reshape(b, n, n, self.d_model).transpose(1, 2)

        return Z, h_last

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        """BaseModel-compatible encode; returns Z only."""
        return self._encode_joint(x)[0]

    # ------------------------------------------------------------------
    # Decode
    # ------------------------------------------------------------------

    def _decode_corr(self, Z: torch.Tensor):
        """Cholesky PSD path: Z (b,n,n,d) -> correlation matrix (b,n,n) and structural std (b,n)."""
        raw = self.decoder_mlp(Z).squeeze(-1)  # (b, n, n)
        L = raw * self.tril_mask
        off_diag = L * (1 - self.diag_mask)
        pos_diag = (F.softplus(L) + 1e-2) * self.diag_mask
        L = off_diag + pos_diag
        
        if torch.is_grad_enabled() and L.requires_grad:
            L.retain_grad()
        self._last_L = L
        
        cov = torch.bmm(L, L.transpose(1, 2))
        cov = cov + 1e-4 * self.diag_mask.unsqueeze(0)
        
        # Extract structural standard deviation derived from the graph
        std = torch.sqrt(torch.diagonal(cov, dim1=1, dim2=2))
        std_mat = torch.bmm(std.unsqueeze(2), std.unsqueeze(1))
        
        corr = cov / std_mat.clamp(min=1e-8)
        corr = torch.clamp(corr, min=-0.999, max=0.999)
        corr = corr * (1 - self.diag_mask) + self.diag_mask
        
        return corr, std

    def _decode_var(self, h: torch.Tensor, Z: torch.Tensor, hist_std: torch.Tensor) -> torch.Tensor:
        """
        Per-asset variance head using an Affine (Scale + Shift) transformation.
        h: (b, n, d) single asset temporal hidden state
        Z: (b, n, n, d) global graph transformer cross-asset features
        hist_std: (b, n) explicit historical standard deviation
        """
        # 1. Extract global cross-asset volatility spillover features
        # Pool Z along the 'neighbor' dimension to get the global market state perceived by the asset
        Z_pooled = Z.mean(dim=2)  # (b, n, d)
        
        # 2. Concatenate temporal, graph spillover, and historical standard deviation features
        h_combined = torch.cat([h, Z_pooled, hist_std.unsqueeze(-1)], dim=-1)
        
        # 3. Output two dynamic parameters for affine transformation
        out = self.var_head(h_combined)  # (b, n, 2)
        
        scale_raw = out[..., 0]  # (b, n)
        shift_raw = out[..., 1]  # (b, n)
        
        # 4. GARCH-style affine transformation
        hist_var = hist_std ** 2
        
        # Scale: Relative continuation of volatility (like GARCH beta)
        # Shift: Sudden absolute increments from external information (like GARCH alpha * epsilon^2 + omega)
        scale = F.softplus(scale_raw)
        shift = F.softplus(shift_raw)
        
        # Predicted variance = Historical inertia + Sudden shock + numerical stability
        pred_var = hist_var * scale + shift + 1e-6
        
        # <--- [CHANGE 2] Return volatility (standard deviation) to perfectly match VariancePredictor
        return torch.sqrt(pred_var)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Standard forward - returns correlation matrix (b,n,n).

        Caches last_pred_var = predicted volatility (b,n) for FullCovGMVLoss.
        """
        x_norm = self._normalize_features(x)
        
        # Explicitly calculate historical standard deviation from the scaled mid-price log returns
        # x_norm shape: (b, t_win, n, f) -> hist_std shape: (b, n)
        hist_std = torch.std(x_norm[..., 0], dim=1)
        
        Z, h_last = self._encode_joint(x_norm)
        
        # Calculate correlation, discard the structural cholesky_std
        corr, _ = self._decode_corr(Z)
        
        # Calculate volatility using actual historical standard deviation and graph spillover features
        vol = self._decode_var(h_last, Z, hist_std)
        
        self.last_pred_var = vol  # consumed by FullCovGMVLoss via set_model()
        return corr

    def forward_joint(self, x: torch.Tensor):
        """Returns (corr, vol) tuple for direct dual-output use."""
        x_norm = self._normalize_features(x)
        
        # Explicitly calculate historical standard deviation
        hist_std = torch.std(x_norm[..., 0], dim=1)
        
        Z, h_last = self._encode_joint(x_norm)
        
        corr, _ = self._decode_corr(Z)
        
        # Calculate volatility using actual historical standard deviation and graph spillover features
        vol = self._decode_var(h_last, Z, hist_std)
        
        return corr, vol

    def get_config(self) -> dict:
        return {
            "name": "PAT",
            "n_metals": self.n_metals,
            "n_tenors": self.n_tenors,
            "n_assets": self.n_assets,
            "window_size": self.window_size,
            "d_model": self.d_model,
            "n_head": self.n_head,
            "l_max": self.l_max,
            "n_features": self.n_features,
        }

    def __repr__(self) -> str:
        return (
            f"PATJoint("
            f"n_assets={self.n_assets}, "
            f"d_model={self.d_model}, "
            f"l_max={self.l_max})"
        )