import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseModel


class GraphTransformerJointAblationAverage(BaseModel):
    """Joint correlation + variance predictor with shared encoder.
    Ablation: Replaces cross-lag attention with Time-Mean Pooling.
    """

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

        # 3. Axial transformers (Kept for pairwise interaction)
        row_encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model, nhead=self.n_head, batch_first=True, norm_first=True
        )
        self.row_transformer = nn.TransformerEncoder(row_encoder_layer, num_layers=1)

        col_encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model, nhead=self.n_head, batch_first=True, norm_first=True
        )
        self.col_transformer = nn.TransformerEncoder(col_encoder_layer, num_layers=1)

        # 4. Correlation decoder (Cholesky path)
        self.decoder_mlp = nn.Sequential(
            nn.Linear(self.d_model, self.d_model // 2),
            nn.GELU(),
            nn.Linear(self.d_model // 2, 1),
        )

        # 5. Variance head (reads from LSTM hidden state + Cholesky structural std)
        self.var_head = nn.Sequential(
            nn.Linear(self.d_model + 1, self.d_model // 2),
            nn.LayerNorm(self.d_model // 2),
            nn.GELU(),
            nn.Dropout(p=0.3),
            nn.Linear(self.d_model // 2, 1),
        )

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

        # Phase 2: Time-Mean Pooling Ablation (Replaces Cross-Lag Attention)
        H_max, _ = torch.max(H, dim=2)
        Q = h_last + 0.5 * H_max + node_emb
        Q_proj = self.node_mlp(Q)  # (b, n, d)
        
        # Average pooling over the historical window instead of attention
        V_history = H[:, :, -actual_l_max:, :]  # (b, n, L, d)
        V_mean = V_history.mean(dim=2)          # (b, n, d)

        # Combine projected queries with pooled history to create the 2D graph
        Z = Q_proj.unsqueeze(2) + V_mean.unsqueeze(1)  # (b, n, n, d)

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
        """Cholesky PSD path: Z (b,n,n,d) → correlation matrix (b,n,n) and structural std (b,n)."""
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

    def _decode_var(self, h: torch.Tensor, cholesky_std: torch.Tensor) -> torch.Tensor:
        """Per-asset variance head: h (b,n,d) + cholesky_std (b,n) → volatility (b,n)."""
        # Concatenate the Cholesky-derived std with the LSTM hidden state
        h_combined = torch.cat([h, cholesky_std.unsqueeze(-1)], dim=-1)
        
        raw = self.var_head(h_combined).squeeze(-1)  # (b, n)
        return F.softplus(raw) + 1e-6

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Standard forward — returns correlation matrix (b,n,n).

        Caches last_pred_var = predicted volatility (b,n) for FullCovGMVLoss.
        """
        x = self._normalize_features(x)
        Z, h_last = self._encode_joint(x)
        
        corr, cholesky_std = self._decode_corr(Z)
        var = self._decode_var(h_last, cholesky_std)
        
        self.last_pred_var = var  # consumed by FullCovGMVLoss via set_model()
        return corr

    def forward_joint(self, x: torch.Tensor):
        """Returns (corr, vol) tuple for direct dual-output use."""
        x = self._normalize_features(x)
        Z, h_last = self._encode_joint(x)
        
        corr, cholesky_std = self._decode_corr(Z)
        var = self._decode_var(h_last, cholesky_std)
        
        return corr, var

    def get_config(self) -> dict:
        return {
            "name": "GraphTransformerJointAblationAverage",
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
            f"GraphTransformerJointAblationAverage("
            f"n_assets={self.n_assets}, "
            f"d_model={self.d_model}, "
            f"l_max={self.l_max})"
        )