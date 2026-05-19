import torch
import torch.nn as nn
import math
import torch.nn.functional as F

from .base import BaseModel

class GraphTransformer(BaseModel):
    """
    Pairwise Axial Transformer with Multi-Head Lag Attention tailored for High-Frequency 
    Microstructure Trading. Outputs a mathematically guaranteed PSD correlation matrix.
    """

    def __init__(
        self,
        n_metals: int,
        n_tenors: int,
        window_size: int,
        d_model: int = 64,
        n_head: int = 4,
        rank: int = 4,
        l_max: int = 60,       # TWEAK 3: Tighter max lag window (e.g., 60 minutes/ticks)
        n_features: int = 4,   # E.g., Price, Volume, Order Book Imbalance, Spread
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

        # Initialize base class (assuming it handles self.n_assets, self.window_size, etc.)
        super().__init__(self.n_assets, window_size, device)
        self.save_full_attention: bool = False

    def _init_decoder(self):
        """Initialize all neural network components and buffers."""
        
        # 1. Temporal Feature Extractor (LSTM)
        # For pure HFT, this could also be swapped for a causal 1D-CNN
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
        
        # 3. Value Projection (Isolates Value features from Key features/Positional Encodings)
        self.v_proj = nn.Linear(self.d_model, self.d_model)

        # 4. Pairwise Axial Transformers (Captures cross-sectional matrix topology)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model, nhead=self.n_head, batch_first=True, norm_first=True
        )
        self.row_transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.col_transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)

        # 5. Decoder MLP (Produces the unconstrained correlation scores)
        self.decoder_mlp = nn.Sequential(
            nn.Linear(self.d_model, self.d_model // 2),
            nn.GELU(),
            nn.Linear(self.d_model // 2, 1)
        )

        # --- HFT TWEAK 1: High-Frequency Positional Encoding ---
        # Base reduced from 10000.0 to 100.0 to make the model highly sensitive 
        # to minute-by-minute (or tick-by-tick) phase shifts.
        pe = torch.zeros(self.l_max, self.d_model)
        position = torch.arange(0, self.l_max, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, self.d_model, 2).float() * (-math.log(100.0) / self.d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # Reshape to (1, 1, l_max, d_model) for broadcasting across Batch and Nodes
        pe = pe.unsqueeze(0).unsqueeze(0)
        self.register_buffer('lag_pe', pe)

        # --- Static Node Identity Embeddings ---
        self.metal_emb = nn.Embedding(self.n_metals, self.d_model)
        self.tenor_emb = nn.Embedding(self.n_tenors, self.d_model)
        
        # --- Masks for Mathematical PSD Mapping ---
        self.register_buffer('tril_mask', torch.tril(torch.ones(self.n_assets, self.n_assets)))
        self.register_buffer('diag_mask', torch.eye(self.n_assets))
        
    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        """Process inputs and extract pairwise cross-sectional features."""
        b, t_win, n, f = x.shape

        # =====================================================================
        # Phase 1: Temporal Feature Extraction
        # =====================================================================
        x_reshaped = x.permute(0, 2, 1, 3).reshape(b * n, t_win, f)
        H_all, _ = self.time_encoder(x_reshaped) 
        H = H_all.reshape(b, n, t_win, self.d_model) # Shape: [B, N, T, D]
        
        actual_l_max = min(self.l_max, t_win)

        # Generate static node embeddings
        metal_ids = (torch.arange(n, device=x.device) // self.n_tenors).long()
        tenor_ids = (torch.arange(n, device=x.device) % self.n_tenors).long()
        node_emb = self.metal_emb(metal_ids) + self.tenor_emb(tenor_ids) # Shape: [N, D]

        # =====================================================================
        # Phase 2: Multi-Head Cross-Lag Attention
        # =====================================================================
        # 2a. Prepare Keys (K) and Values (V) from the history window
        K_seq = H[:, :, -actual_l_max:, :]              # [B, N, L, D]
        V_seq = self.v_proj(H[:, :, -actual_l_max:, :]) # Independent Value projection
        
        # Inject fast-decaying HFT positional encoding into Keys only
        pe = self.lag_pe[:, :, -actual_l_max:, :]
        K_seq = K_seq + pe 
        
        # --- HFT TWEAK 2: Spike-Sensitive Query Extraction ---
        # Instead of global average pooling, we combine the exact latest tick state 
        # with the maximum historical spike to trigger sharp arbitrage signals.
        H_last = H[:, :, -1, :]              # [B, N, D] Latest market state
        H_max, _ = torch.max(H, dim=2)       # [B, N, D] Historical extremes/spikes
        
        # Formulate intent Query
        Q = H_last + 0.5 * H_max + node_emb 
        Q_proj = self.node_mlp(Q) # Shape: [B, N, D]

        # 2c. Reshape for Multi-Head Attention
        head_dim = self.d_model // self.n_head
        
        # Q_h: [B, N_query, n_head, head_dim]
        Q_h = Q_proj.view(b, n, self.n_head, head_dim)
        # K_h, V_h: [B, N_key, L_time, n_head, head_dim]
        K_h = K_seq.view(b, n, actual_l_max, self.n_head, head_dim)
        V_h = V_seq.view(b, n, actual_l_max, self.n_head, head_dim)
        
        # 2d. Compute Attention Scores via Einsum (i attends to j's history)
        A_attn = torch.einsum('b i h d, b j l h d -> b i j h l', Q_h, K_h)
        A_attn = A_attn / math.sqrt(head_dim)
        W = torch.softmax(A_attn, dim=-1)

        # Cache for visualization (average over heads)
        if self.save_full_attention:
            self.last_attention_full = W.detach()   # [B, N, N, H, L_max]
        self.last_attention = W.detach().mean(dim=(0, 3))  # [N, N, L_max]
        
        # 2e. Aggregate Values
        Z = torch.einsum('b i j h l, b j l h d -> b i j h d', W, V_h)
        Z = Z.reshape(b, n, n, self.d_model) # [B, N, N, D]

        # =====================================================================
        # Phase 3: Pairwise Axial Transformer
        # =====================================================================
        # Row-wise topological refinement
        Z_row = Z.reshape(b * n, n, self.d_model)
        Z_row_out = self.row_transformer(Z_row)
        Z = Z_row_out.reshape(b, n, n, self.d_model)

        # Column-wise topological refinement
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
        """Ablation-capable encode: zero out H_max or node_emb contributions to Q."""
        b, t_win, n, f = x.shape

        x_reshaped = x.permute(0, 2, 1, 3).reshape(b * n, t_win, f)
        H_all, _ = self.time_encoder(x_reshaped)
        H = H_all.reshape(b, n, t_win, self.d_model)

        actual_l_max = min(self.l_max, t_win)

        metal_ids = (torch.arange(n, device=x.device) // self.n_tenors).long()
        tenor_ids = (torch.arange(n, device=x.device) % self.n_tenors).long()
        node_emb = self.metal_emb(metal_ids) + self.tenor_emb(tenor_ids)

        K_seq = H[:, :, -actual_l_max:, :]
        V_seq = self.v_proj(H[:, :, -actual_l_max:, :])
        pe = self.lag_pe[:, :, -actual_l_max:, :]
        K_seq = K_seq + pe

        H_last = H[:, :, -1, :]
        H_max, _ = torch.max(H, dim=2)

        H_max_contrib = torch.zeros_like(H_last) if ablate_hmax else H_max
        node_emb_contrib = torch.zeros_like(node_emb) if ablate_node_emb else node_emb
        Q = H_last + 0.5 * H_max_contrib + node_emb_contrib
        Q_proj = self.node_mlp(Q)

        head_dim = self.d_model // self.n_head
        Q_h = Q_proj.view(b, n, self.n_head, head_dim)
        K_h = K_seq.view(b, n, actual_l_max, self.n_head, head_dim)
        V_h = V_seq.view(b, n, actual_l_max, self.n_head, head_dim)

        A_attn = torch.einsum('b i h d, b j l h d -> b i j h l', Q_h, K_h)
        A_attn = A_attn / math.sqrt(head_dim)
        W = torch.softmax(A_attn, dim=-1)

        Z = torch.einsum('b i j h l, b j l h d -> b i j h d', W, V_h)
        Z = Z.reshape(b, n, n, self.d_model)

        Z_row = Z.reshape(b * n, n, self.d_model)
        Z_row_out = self.row_transformer(Z_row)
        Z = Z_row_out.reshape(b, n, n, self.d_model)

        Z_col = Z.transpose(1, 2).reshape(b * n, n, self.d_model)
        Z_col_out = self.col_transformer(Z_col)
        Z = Z_col_out.reshape(b, n, n, self.d_model).transpose(1, 2)

        return Z

    def _decode(self, Z: torch.Tensor) -> torch.Tensor:
        """Cholesky decode: Z [B, N, N, D] → PSD correlation matrix [B, N, N]."""
        raw_scores = self.decoder_mlp(Z).squeeze(-1)
        L = raw_scores * self.tril_mask
        off_diag = L * (1 - self.diag_mask)
        positive_diag = (F.softplus(L) + 1e-2) * self.diag_mask
        L = off_diag + positive_diag
        if torch.is_grad_enabled() and L.requires_grad:
            L.retain_grad()
        self._last_L = L
        cov = torch.bmm(L, L.transpose(1, 2))
        cov = cov + 1e-4 * self.diag_mask.unsqueeze(0)
        std = torch.sqrt(torch.diagonal(cov, dim1=1, dim2=2))
        std_matrix = torch.bmm(std.unsqueeze(2), std.unsqueeze(1))
        final_corr = cov / std_matrix.clamp(min=1e-8)
        final_corr = torch.clamp(final_corr, min=-0.999, max=0.999)
        final_corr = final_corr * (1 - self.diag_mask) + self.diag_mask
        return final_corr

    def complete_from_row_out(self, z_row_flat: torch.Tensor) -> torch.Tensor:
        """Run col_transformer + decoder starting from row_transformer output.

        Enables SAE causal ablation: modify Z at the row_transformer boundary,
        then complete the forward pass to get a new correlation matrix.

        Args:
            z_row_flat: [B*N, N, D] — same layout ZCollector captures
        Returns:
            C: [B, N, N] correlation matrix
        """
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
        """Map extracted features to a structurally guaranteed PSD correlation matrix."""
        if hasattr(self, '_normalize_features'):
            x = self._normalize_features(x)
        return self._decode(self._encode(x))
        
    def __repr__(self) -> str:
        return (
            f"GraphTransformerHFT_Axial_PSD("
            f"n_assets={self.n_assets}, "
            f"window_size={self.window_size}, "
            f"d_model={self.d_model}, "
            f"l_max={self.l_max})"
        )